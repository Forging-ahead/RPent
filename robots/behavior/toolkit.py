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

"""Planner tools and observation capture for BEHAVIOR."""

from functools import partial
from pathlib import Path
from typing import Any

from robots.behavior.env_client import BehaviorEnvClient
from robots.behavior.primitives import BehaviorPrimitives
from robots.behavior.tools import dump_state, view_env_state
from rpent.dashboard.events import DashboardEventSink
from rpent.memory import MemoryManager
from rpent.robots.components.pi05_vla_client import Pi05VLAClient
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult


class BehaviorToolkit(Toolkit):
    """Bind BEHAVIOR tools to one runtime and capture their observations."""

    def __init__(
        self,
        *,
        env: BehaviorEnvClient,
        model: Pi05VLAClient,
        output_dir: Path,
        dashboard_events: DashboardEventSink,
        memory: MemoryManager,
        enable_move_to: bool = True,
    ) -> None:
        super().__init__(
            state=EnvState(output_dir), dashboard_events=dashboard_events, memory=memory
        )
        self._env = env
        self._primitives = BehaviorPrimitives(env, model, self.raise_if_cancelled)
        initial = dump_state(env, self.state, command={"action": "reset"}, elapsed_s=0.0)
        self._publish_step(initial)
        self.add_tool(self._primitives.vla_act)
        if enable_move_to:
            self.add_tool(self._primitives.move_to)
        self.add_tool(
            view_env_state.with_handler(partial(view_env_state, state=self.state, env=env))
        )

    def _register_common_tools(self) -> None:
        # This integration exposes tools explicitly.
        pass

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        """Return the observation produced by a successful action."""
        if result.get("error") is not None:
            return ToolResult(
                data={**result, "execution_unknown": self._env.execution_unknown}
            )
        record = dump_state(
            self._env, self.state, command=command, result=result, elapsed_s=elapsed_s
        )
        return view_env_state(step=record.step_idx, state=self.state)

    def solved(self) -> bool:
        """Use the latest confirmed native environment success flag."""
        return bool(self._env.last_info["episode"]["success_once"][0])

    def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
        """Summarize the last confirmed native episode state."""
        return {
            "episode_length": int(self._env.last_info["episode"]["episode_length"][0]),
            "terminated": self._env.terminated,
            "truncated": self._env.truncated,
            "execution_unknown": self._env.execution_unknown,
        }
