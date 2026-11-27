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

"""Capture public BEHAVIOR observations using RPent's step store."""

from typing import Any

from robots.behavior.env_client import BehaviorEnvClient
from rpent.session import EnvState
from rpent.tools import ToolResult


def dump_state(
    env: BehaviorEnvClient,
    state: EnvState,
    *,
    command: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    elapsed_s: float | None = None,
) -> ToolResult:
    """Save one confirmed observation and return the camera images and status."""
    obs = env.last_obs
    episode = env.last_info["episode"]
    summary = {
        "task": obs["task_descriptions"][0],
        "episode_length": int(episode["episode_length"][0]),
        "success": bool(episode["success_once"][0]),
        "terminated": env.terminated,
        "truncated": env.truncated,
    }
    images = (
        ("head.png", obs["main_images"][0]),
        ("left_wrist.png", obs["wrist_images"][0, 0]),
        ("right_wrist.png", obs["wrist_images"][0, 1]),
    )
    with state.record_step(
        state=summary,
        terminated=env.terminated,
        truncated=env.truncated,
        command=command,
        result=result,
        elapsed_s=elapsed_s,
    ) as step:
        for name, image in images:
            state.save(name, image)
        state.save("robot_state.npy", obs["states"][0])

    return ToolResult(
        data={**(result or {}), **summary, "step": step},
        images=[state.load_bytes(name, step=step) for name, _ in images],
    )
