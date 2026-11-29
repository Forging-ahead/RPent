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

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np

from robots.behavior.evaluation import BehaviorEvaluation


def test_stages_keep_stepping_finished_rows_without_mixing_planner_receipts():
    ids = [307, 309, 308, 310]
    sequence = []

    def env_call(method, *, kwargs, timeout_s):
        stage = kwargs["stage"]
        instances = ids[2 * stage : 2 * stage + 2]
        obs = dict.fromkeys(
            ("main_images", "wrist_images", "states"), np.array(instances)
        )
        obs["task_descriptions"] = list(map(str, instances))
        if method == "env.reset_batch":
            assert kwargs["instance_ids"] == instances
            return obs, {}
        sequence.append(stage)
        assert kwargs["actions"].flatten().tolist() == instances
        terminated = np.array([[True], [stage == 0 or len(sequence) >= 4]])
        return (
            obs,
            np.array(instances)[:, None],
            terminated,
            np.zeros_like(terminated),
            {},
        )

    env = Mock()
    env.call.side_effect = env_call
    model = Mock()
    model.predict_batch.side_effect = lambda inputs: inputs["states"].reshape(2, 1, 1)
    batch = BehaviorEvaluation(env, model, ids, stages=2)
    batch.reset()

    def episode(slot):
        options = {"slot": slot, "instance_id": ids[slot]}
        obs, _ = batch.dispatch(slot, "env.reset", (), options)
        count = 0
        while True:
            act = batch.dispatch(slot, "vla.predict", (obs, None), {})[0]
            obs, reward, done, _, _ = batch.dispatch(
                slot, "env.chunk_step", (act,), {"slot": slot}
            )
            assert reward == ids[slot]
            count += 1
            if done:
                return count

    with ThreadPoolExecutor(5) as pool:
        runner = pool.submit(batch.run)
        assert list(pool.map(episode, range(4))) == [1, 1, 1, 2]
        runner.result(timeout=5)
    assert sequence == [0, 1, 0, 1]
    assert model.predict_batch.call_count == 4
