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

"""Agent-side RPC client for BEHAVIOR."""

from typing import Any

import numpy as np

from rpent.robots.components.env_client_base import BaseEnvClient


class BehaviorEnvClient(BaseEnvClient):
    """Keep the latest confirmed observation and episode status."""

    execution_unknown = True
    terminated = truncated = False

    def __init__(
        self,
        client,
        *,
        expected_meta: dict,
        reset_on_connect: bool = True,
        slot: int = 0,
        instance_id: int | None = None,
    ) -> None:
        self._slot = slot
        self._instance_id = instance_id
        super().__init__(
            client, expected_meta=expected_meta, reset_on_connect=reset_on_connect
        )

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset the scene and cache the observation separately from info."""
        self.execution_unknown = True
        self.last_obs, self.last_info = self._client.call(
            "env.reset",
            kwargs={"slot": self._slot, "instance_id": self._instance_id},
            timeout_s=self._TIMEOUT_S["env.reset"],
        )
        self.terminated = self.truncated = self.execution_unknown = False
        return self.last_obs, self.last_info

    def chunk_step(
        self, flat_actions: np.ndarray, *, return_all_frames: bool = False
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Submit one action block and retain only confirmed episode state."""
        if self.execution_unknown or self.terminated or self.truncated:
            raise RuntimeError("Reset BEHAVIOR before submitting another action block.")
        if return_all_frames:
            raise ValueError(
                "BEHAVIOR RPC returns the final frame of each action block."
            )

        self.execution_unknown = True
        result = self._client.call(
            "env.chunk_step",
            args=(flat_actions,),
            kwargs={"slot": self._slot},
            timeout_s=self._TIMEOUT_S["env.chunk_step"],
        )
        self.last_obs, _, self.terminated, self.truncated, self.last_info = result
        self.execution_unknown = False
        return tuple(result)
