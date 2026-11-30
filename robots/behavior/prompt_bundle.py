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
from pathlib import Path

from rpent.prompt.utils import PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Describe the available action and how to use its receipt."""
    sections = {
        "CONTROL": (
            "Stop on termination, truncation, or unknown execution. Use the tools listed for this run. "
            "Track the next required change, which hand is free, and what the last motion did to "
            "the item. Near contact or a control, issue one motion call at a time. Read its receipt "
            "and fresh camera views before choosing the next motion. Use the head view for the "
            "item and both wrist views for contact. At a distant "
            "target, let vla_act() continue while the robot closes the gap. If an arm reaches its "
            "limit, measure the target again after a change of base or torso pose before trying IK.\n"
            "Before handing control back to the VLA, check where BOTH wrists will start. If a free "
            "wrist is closing on a control that the task does not yet require, withdraw that wrist "
            "with move_to when available. Recheck its clearance even after moving the other arm. "
            "Then look for progress toward the intended item: a retreat alone advances no grasp. "
            "The VLA follows the original task; moving an arm cannot command the base to turn.\n"
            "When the fingers meet the intended surface, let the VLA establish contact. Watch the item "
            "through lift and the first transport block. If it descends toward its support, check the "
            "wrist and item together before another block. If they separate, reacquire at a visible "
            "grasp surface. Preserve a confirmed hold. At a closed destination, use a free hand for an "
            "accessible opening part; verify opening, insertion and release before operating it."
        ),
    }
    if variables and variables.get("memory_dir"):
        path = Path(str(variables["memory_dir"])) / "global" / "GLOBAL_MEMORY.md"
        if path.is_file():
            sections["MEMORY"] = path.read_text(encoding="utf-8")
    return sections


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Supply the configured task and scene identity."""
    return {
        "TASK": "Complete {{task}} in BEHAVIOR instance {{instance}}. "
        "Start with view_env_state() to read the instruction and see the three camera views."
    }
