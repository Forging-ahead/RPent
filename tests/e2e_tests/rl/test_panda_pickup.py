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

"""Real eight-row policy chunks through the seeded simulator worker."""

import os

import pytest

from robots.rl.pool.worker import _WorkerSessionHost


@pytest.mark.parametrize(
    ("env", "task", "prompt"),
    [
        ("libero", {"suite": "libero_object", "task": 0}, "Pick up the alphabet soup"),
        ("maniskill", {"task_name": "PickCube-v1"}, "Pick up the red cube"),
        ("maniskill", {"task_name": "StackCube-v1"}, "Pick up the red cube"),
    ],
)
def test_real_pickup(env, task, prompt, tmp_path):
    if os.getenv("RPENT_PICKUP_E2E_ENV") != env:
        pytest.skip("select the installed simulator with RPENT_PICKUP_E2E_ENV")
    host = _WorkerSessionHost(env, None, 30, None, None, None)
    req = {
        "task": {**task, "seed": 1},
        "max_episode_steps": 9,
        "output_dir": str(tmp_path),
    }
    try:
        off = host.open({**req, "use_vla": False})
        assert "pick_up" not in {t["function"]["name"] for t in off["tools"]}
        on = host.open({**req, "use_vla": True})
        schema = next(
            t["function"] for t in on["tools"] if t["function"]["name"] == "pick_up"
        )
        budget = schema["parameters"]["properties"]["chunks"]
        assert budget["minimum"] == budget["maximum"] == 12
        result = host.execute({"name": "pick_up", "arguments": {"instruction": prompt}})
        assert not result["infrastructure_error"] and result["done"], result["text"]
        assert 0 < host._toolkit._primitives.env_steps <= 9
    finally:
        host.close()
