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

"""Wire format of the Daibo π0.5 pickup deployment."""

import json
import os
from io import BytesIO
from urllib.request import Request, urlopen

import numpy as np


def predict(vision, state, instruction, seed):
    """Read eight local TCP targets, anchored to the observation at request time."""
    buffer = BytesIO()
    np.savez(
        buffer,
        external_rgb=vision["over_shoulder_left_camera"]["color"],
        wrist_rgb=vision["wrist_cam"]["color"],
        state=state,
        prompt=instruction,
        seed=np.int64(seed),
    )
    url = os.environ["RPENT_PI05_URL"].rstrip("/") + "/predict"
    request = Request(
        url, data=buffer.getvalue(), headers={"Content-Type": "application/octet-stream"}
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
