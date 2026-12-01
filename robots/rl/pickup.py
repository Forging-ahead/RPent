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

"""I-ep1 observation, physical action decoder and single-arm pickup loop."""

import json
import os
from dataclasses import dataclass
from io import BytesIO
from urllib.request import Request, urlopen

import numpy as np

from robots.rl.geometry import grasp_axes
from rpent.utils.transforms import rotation_from_wxyz


def predict_rgb(external_rgb, wrist_rgb, state, instruction, seed):
    """Read eight local TCP targets, anchored to the observation at request time."""
    for rgb in (external_rgb, wrist_rgb):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError("I-ep1 requires HWC uint8 RGB camera images")
    if (
        state.shape != (8,)
        or state.dtype != np.float32
        or not np.isfinite(state).all()
        or state[7] < 0
    ):
        raise ValueError(
            "I-ep1 requires seven joint angles in rad and a nonnegative aperture in m"
        )
    buffer = BytesIO()
    np.savez(
        buffer,
        external_rgb=external_rgb,
        wrist_rgb=wrist_rgb,
        state=state,
        prompt=instruction,
        seed=np.int64(seed),
    )
    url = os.environ["RPENT_PI05_URL"].rstrip("/") + "/predict"
    request = Request(
        url,
        data=buffer.getvalue(),
        headers={"Content-Type": "application/octet-stream"},
    )
    with urlopen(request, timeout=60) as response:
        reply = json.load(response)
    actions = np.asarray(reply["actions"], dtype=np.float32)
    if (
        reply["representation"] != "ee_local_delta_pose6d"
        or actions.shape != (8, 10)
        or not np.isfinite(actions).all()
    ):
        raise ValueError("Invalid π0.5 action chunk")

    # The checkpoint encodes the first two rotation columns consecutively.
    x_axis, y_axis = actions[:, 3:6].astype(float), actions[:, 6:9].astype(float)
    x_norm = np.linalg.norm(x_axis, axis=1, keepdims=True)
    if np.any(x_norm <= 1e-8):
        raise ValueError("Degenerate π0.5 rotation")
    x_axis /= x_norm
    y_axis -= np.sum(x_axis * y_axis, axis=1, keepdims=True) * x_axis
    y_norm = np.linalg.norm(y_axis, axis=1, keepdims=True)
    if np.any(y_norm <= 1e-8):
        raise ValueError("Parallel π0.5 rotation axes")
    y_axis /= y_norm
    rotations = np.stack((x_axis, y_axis, np.cross(x_axis, y_axis)), axis=-1)
    return actions[:, :3], rotations, 1 - np.clip(actions[:, 9], 0, 1)


# D13 rig 0 uses OpenGL camera axes. K is scaled from the 1280 x 720 calibration.
RGB_WIDTH, RGB_HEIGHT = 640, 360
WRIST_K = np.array(
    [[909.875 / 2, 0, 642.1258 / 2], [0, 908.881 / 2, 377.137 / 2], [0, 0, 1]]
)


# Published D13 held_gray_desk_rig0, relative to robot link0 (GL camera axes).
EXTERNAL_K = np.array(
    [[908.8644 / 2, 0, 643.1395 / 2], [0, 907.5883 / 2, 364.6291 / 2], [0, 0, 1]]
)
EXTERNAL_IN_BASE = np.array(
    [
        [-0.599221325, 0.382425674, -0.703338047, -0.091647888],
        [-0.800354758, -0.307152202, 0.514868707, 0.388953115],
        [-0.019132818, 0.871440261, 0.490128357, 0.593920675],
        [0, 0, 0, 1],
    ]
)


def pickup_axes(left_minus_right, approach):
    """D13 grasp +X points towards the left pad, +Z from flange towards the pads."""
    axes = grasp_axes(left_minus_right, approach)
    if axes[:, 0] @ left_minus_right < 0:
        axes[:, :2] *= -1
    return axes


def wrist_in_grasp():
    pose = np.eye(4)
    pose[:3, :3] = rotation_from_wxyz(
        [-0.0406168, 0.00948838, 0.969315, -0.242259]
    ).as_matrix()
    pose[:3, 3] = [-0.0111594, -0.0986077, 0.118217 - 0.262]
    return pose


@dataclass
class PickupFrame:
    external_rgb: np.ndarray
    wrist_rgb: np.ndarray
    state: np.ndarray
    grasp_to_world: np.ndarray


class PandaPickup:
    """Reobserve and anchor each eight-row prediction to the physical grasp frame."""

    default_pickup_chunks = 12

    def pick_up(self, instruction: str, chunks: int = 12) -> dict:
        if not self.supports_pickup or not instruction.strip() or not 1 <= chunks <= 12:
            raise ValueError(
                "I-ep1 pickup requires a supported single Panda arm, an instruction and 1..12 chunks"
            )
        start = self.env_steps
        executed = 0
        for _ in range(chunks):
            if self.ended:
                break
            self._check_cancelled()
            frame = self._pickup_frame()
            origin = frame.grasp_to_world[:3, 3].copy()
            axes = frame.grasp_to_world[:3, :3].copy()
            offsets, rotations, openings = predict_rgb(
                frame.external_rgb,
                frame.wrist_rgb,
                frame.state,
                instruction,
                self.env_steps // 8,
            )
            executed += 1
            for delta, rotation, opening in zip(offsets, rotations, openings):
                if self.ended:
                    break
                self._pickup_step(
                    origin + axes @ delta, axes @ rotation, float(opening)
                )
        return {
            "status": ("terminated" if self.native_success() else "truncated")
            if self.ended
            else "executed",
            "executed_chunks": executed,
            "executed_steps": self.env_steps - start,
            "env_steps": self.env_steps,
        }
