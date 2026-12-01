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

"""I-ep1 wire format and chunk reanchoring on the single-Panda backends."""

import io
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.rl import pickup


def test_wire_orders_rgb_state_prompt_and_rotation_columns(monkeypatch):
    ext = np.full((4, 6, 3), 23, np.uint8)
    wrist = np.full_like(ext, 141)
    state = np.linspace(0, 0.07, 8, dtype=np.float32)
    r = Rotation.from_euler("xyz", [0.51, -0.2, 0.33]).as_matrix()
    row = np.r_[0.01, -0.003, 0.052, r[:, 0], r[:, 1], 0.8]
    reply = np.tile(row, (8, 1))
    reply[[0, 7], 9] = [-0.1, 1.2]

    def respond(request, timeout):
        with np.load(io.BytesIO(request.data), allow_pickle=False) as sent:
            np.testing.assert_array_equal(sent["external_rgb"], ext)
            np.testing.assert_array_equal(sent["wrist_rgb"], wrist)
            np.testing.assert_array_equal(sent["state"], state)
            assert (str(sent["prompt"]), int(sent["seed"])) == (
                "Pick up the blue cup",
                9,
            )
        return io.BytesIO(
            json.dumps(
                {"representation": "ee_local_delta_pose6d", "actions": reply.tolist()}
            ).encode()
        )

    monkeypatch.setenv("RPENT_PI05_URL", "http://localhost")
    monkeypatch.setattr(pickup, "urlopen", respond)
    dp, rotations, opening = pickup.predict_rgb(
        ext, wrist, state, "Pick up the blue cup", 9
    )
    np.testing.assert_allclose(dp, reply[:, :3])
    np.testing.assert_allclose(rotations, np.broadcast_to(r, (8, 3, 3)), atol=1e-7)
    np.testing.assert_allclose(opening, [1, *[0.2] * 6, 0], atol=1e-7)


@pytest.mark.parametrize("stop,expected_chunks", [(96, 12), (11, 2)])
def test_fresh_pose_and_budget(monkeypatch, stop, expected_chunks):
    class Episode(pickup.PandaPickup):
        supports_pickup = True
        env_steps = 0

        @property
        def ended(self):
            return self.env_steps >= stop

        def native_success(self):
            return self.ended

        def _check_cancelled(self):
            pass

        def _pickup_frame(self):
            pose = np.eye(4)
            pose[:3, 3] = [self.env_steps / 100, 0.3, 0.1]
            pose[:3, :3] = Rotation.from_euler("z", 0.9).as_matrix()
            self.anchor = pose.copy()
            return pickup.PickupFrame(None, None, None, pose)

        def _pickup_step(self, xyz, r, opening):
            np.testing.assert_allclose(
                xyz, self.anchor[:3, 3] + self.anchor[:3, 0] * 0.01
            )
            np.testing.assert_allclose(r, self.anchor[:3, :3])
            assert opening == 1
            self.env_steps += 1

    seeds = []

    def predict(ext, wrist, state, instruction, seed):
        seeds.append(seed)
        return np.tile([0.01, 0, 0], (8, 1)), np.tile(np.eye(3), (8, 1, 1)), np.ones(8)

    monkeypatch.setattr(pickup, "predict_rgb", predict)
    result = Episode().pick_up("Pick up the cube")
    assert (
        result["executed_steps"] == stop
        and result["executed_chunks"] == expected_chunks
    )
    assert seeds == list(range(expected_chunks))


def test_signed_grasp_axes_and_unsupported_task():
    axes = pickup.pickup_axes(np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(axes[:, 0], [0, -1, 0])
    np.testing.assert_allclose(np.cross(axes[:, 0], axes[:, 1]), axes[:, 2])
    episode = pickup.PandaPickup()
    episode.supports_pickup = False
    with pytest.raises(ValueError, match="supported single Panda"):
        episode.pick_up("Pick up the cube")
