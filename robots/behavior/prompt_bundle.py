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
            "Use vla_act() for approach, changes of posture, and contact. "
            "If two VLA blocks stall, call view_env_state for the target category. Read "
            "hand_to_part_m oldest to newest and protect the hand identified by moving_with_hand. "
            "When move_to is available, use it once if a free hand can close a short, clear "
            "3D gap from this observation. If the gap is still shrinking, continue with the VLA.\n"
            "After any move_to attempt in an active episode, make vla_act() the next motion. "
            "Use it for contact after reached=true and for repositioning after ik_failed. "
            "Then observe the target category again. Use the new part and hand poses to decide "
            "whether a different correction is needed.\n"
            "For multi-stage tasks, verify the object state required by the next action. "
            "Before transport, look for the object moving with the hand. Before insertion, "
            "check the opening is accessible. After release, observe whether the object stays "
            "in the destination as the hand withdraws. Operate a device once its required "
            "contents are in place. If evidence is missing, work on the earliest unconfirmed stage."
        ),
    }
    if variables and variables.get("memory_dir"):
        path = Path(str(variables["memory_dir"])) / "global" / "GLOBAL_MEMORY.md"
        if path.is_file():
            sections["MEMORY"] = path.read_text(encoding="utf-8")
    return sections


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Supply the configured task and scene identity."""
    return {"TASK": "Complete {{task}} in BEHAVIOR instance {{instance}}."}
