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

"""Action primitives for BEHAVIOR."""

from collections.abc import Callable

from robots.behavior.env_client import BehaviorEnvClient
from rpent.robots.components.pi05_vla_client import Pi05VLAClient
from rpent.tools import ToolResult, tool, tool_error


class BehaviorPrimitives:
    """Generate and submit robot actions using the current environment state."""

    def __init__(
        self,
        env: BehaviorEnvClient,
        model: Pi05VLAClient,
        check_cancelled: Callable[[], None],
    ) -> None:
        self.env = env
        self.model = model
        self._check_cancelled = check_cancelled

    @tool
    def vla_act(self) -> ToolResult:
        """Use the current task and camera observations to execute one VLA action block."""
        if self.env.execution_unknown:
            return tool_error(
                "execution_unknown", "The last execution could not be confirmed."
            )
        if self.env.terminated or self.env.truncated:
            return tool_error("episode_ended", "The environment episode has ended.")

        actions = self.model.predict(self.env.last_obs)
        self._check_cancelled()
        _, reward, _, _, _ = self.env.chunk_step(actions)
        return ToolResult(data={"requested_actions": len(actions), "reward": reward})
