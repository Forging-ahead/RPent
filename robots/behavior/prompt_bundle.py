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

"""Prompt factories for the BEHAVIOR planner."""

from collections.abc import Mapping

from rpent.prompt.utils import PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Describe the available action and how to use its receipt."""
    return {
        "CONTROL": (
            "Call vla_act with no arguments to apply one action block for the current task. "
            "Use the returned observation and native episode status to decide whether to continue. "
            "When the environment ends or reports unknown execution, summarize the result in text."
        ),
    }


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Supply the configured task and scene identity."""
    return {"TASK": "Complete {{task}} in BEHAVIOR instance {{instance}}."}
