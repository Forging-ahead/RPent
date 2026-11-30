# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serve RLinf BEHAVIOR environment slices over RPent RPC."""

from __future__ import annotations

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from rpent.robots.components.env_facade_base import BaseEnvFacade
from rpent.utils.serialization import to_numpy_tree

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv


class BehaviorEnvFacade(BaseEnvFacade):
    """Expose shared RLinf environment slots through the RPent Env RPC contract."""

    def __init__(
        self, envs: list[BehaviorEnv], *, env_config: Path, stage_width: int = 1
    ) -> None:
        self._envs = envs
        self._ended = [True] * len(envs)
        self._env_config = env_config
        self._stage_width = stage_width
        super().__init__()

    def get_env_meta(self) -> dict[str, str]:
        """Return the configuration identity used by the client."""
        return {"env_config": str(self._env_config)}

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc["env.get_scene_state"] = self.get_scene_state
        self._rpc["env.reset_batch"] = self.reset_batch
        self._rpc["env.chunk_step_batch"] = self.chunk_step_batch
        if self._stage_width > 1:
            del self._rpc["env.reset"], self._rpc["env.chunk_step"]

    def get_scene_state(self, *, slot: int = 0):
        """Return a snapshot from the actor that owns this slot."""
        stage, row = divmod(slot, self._stage_width)
        obs, scene = self._get_env(stage).get_scene_state(row)
        # RLinf wraps a single queried row with the full slice's language list.
        if self._stage_width > 1:
            obs["task_descriptions"] = obs["task_descriptions"][:1]
        return to_numpy_tree((obs, scene))

    def _get_env(self, slot: int) -> BehaviorEnv:
        if not 0 <= slot < len(self._envs):
            raise ValueError(f"Unknown BEHAVIOR slot {slot}.")
        return self._envs[slot]

    def reset(
        self, *, slot: int = 0, instance_id: int | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return RLinf's batched observation and native info as NumPy data."""
        ids = None if instance_id is None else [instance_id]
        return self.reset_batch(stage=slot, instance_ids=ids)

    def reset_batch(
        self, *, stage: int, instance_ids: list[int] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset one pipeline stage in a single RLinf call, in row order."""
        env = self._get_env(stage)
        if instance_ids is not None and len(instance_ids) != self._stage_width:
            raise ValueError("Expected one instance ID per stage row.")
        self._ended[stage] = True
        kwargs = {} if instance_ids is None else {"instance_ids": instance_ids}
        obs, info = to_numpy_tree(env.reset(**kwargs))
        self._ended[stage] = False
        return obs, info

    def chunk_step(
        self, actions: list, *, return_all_frames: bool = False, slot: int = 0
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Submit the action block once and return its final observation."""
        if return_all_frames:
            raise ValueError(
                "BEHAVIOR RPC returns the final frame of each action block."
            )
        obs, rewards, terms, truncs, info = self.chunk_step_batch(
            stage=slot, actions=np.asarray(actions)[None]
        )
        terminated, truncated = bool(terms.any()), bool(truncs.any())
        self._ended[slot] = terminated or truncated
        return obs, float(rewards.sum()), terminated, truncated, info

    def chunk_step_batch(
        self, *, stage: int, actions: list
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Submit B x T x 23 actions; retain per-row rewards and terminal flags."""
        env = self._get_env(stage)
        if self._ended[stage]:
            raise RuntimeError("Reset before submitting an action block.")
        actions = np.asarray(actions)
        if (
            actions.ndim != 3
            or actions.shape[0] != self._stage_width
            or not actions.shape[1]
            or actions.shape[2] != 23
            or actions.dtype.kind not in "fiu"
            or not np.isfinite(actions).all()
        ):
            raise ValueError("BEHAVIOR requires finite B x T x 23 actions.")

        # Require reset if the simulator call or response processing fails.
        self._ended[stage] = True
        frames, rewards, terms, truncs, infos = env.chunk_step(actions)
        if not frames or frames[-1] is None:
            raise RuntimeError("RLinf returned no final observation.")
        # RLinf returns one reward per applied control, including a clipped final block.
        info = {
            **infos[-1],
            "executed_actions": np.full(self._stage_width, rewards.shape[1]),
        }
        result = to_numpy_tree((frames[-1], rewards, terms, truncs, info))
        self._ended[stage] = False
        return result

    def get_task_language(self) -> str:
        """Read the current task instruction from RLinf."""
        return self._envs[0].task_description


def build_config(path: Path) -> DictConfig:
    """Load the BEHAVIOR configuration and its shared-process slot count."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(path)
    if cfg.get("env_type") != "behavior" or cfg.get("total_num_envs", 0) < 1:
        raise ValueError("Expected env_type: behavior and a positive total_num_envs.")
    processes = cfg.get("num_env_subprocess", 1)
    if processes < 1 or cfg.total_num_envs % processes:
        raise ValueError("total_num_envs must be divisible by num_env_subprocess.")
    if (
        cfg.total_num_envs > 1
        and cfg.get("enable_offload")
        and not cfg.get("enable_init_offload", True)
    ):
        raise ValueError(
            "Shared BEHAVIOR slots must allocate the simulator at startup."
        )
    return cfg


def main() -> None:
    """Run the Env RPC service and release the simulator on shutdown."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--env-config", type=Path, required=True)
    parser.add_argument("--eval-stages", type=int, help="Number of equal batch slices.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--transport", choices=("http", "socket"), default="http")
    parser.add_argument("--parent-watch", action="store_true")
    args = parser.parse_args()
    path = args.env_config.expanduser().resolve()
    cfg = build_config(path)
    stages = cfg.total_num_envs if args.eval_stages is None else args.eval_stages
    if stages < 1 or cfg.total_num_envs % stages:
        parser.error("--eval-stages must be positive and divide total_num_envs.")
    width = cfg.total_num_envs // stages

    import ray
    from rlinf.envs import get_env_cls

    env_cls = get_env_cls(cfg.env_type, cfg)
    ray.init(
        address="local",
        num_cpus=max(2, cfg.get("num_env_subprocess", 1)),
        include_dashboard=False,
    )
    with ExitStack() as cleanup:
        cleanup.callback(ray.shutdown)
        envs = []
        for stage in range(stages):
            env = env_cls(
                cfg=cfg,
                num_envs=width,
                seed_offset=stage if args.eval_stages is not None else 0,
                total_num_processes=1,
                worker_info=SimpleNamespace(group_world_size=1),
            )
            cleanup.callback(env.close)
            envs.append(env)
        BehaviorEnvFacade(envs, env_config=path, stage_width=width).serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )


if __name__ == "__main__":
    main()
