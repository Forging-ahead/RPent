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

"""RoboLab camera names for the shared Daibo π0.5 pickup client."""

from robots.rl.pickup import predict_rgb


def predict(vision, state, instruction, seed):
    return predict_rgb(
        vision["over_shoulder_left_camera"]["color"],
        vision["wrist_cam"]["color"],
        state,
        instruction,
        seed,
    )
