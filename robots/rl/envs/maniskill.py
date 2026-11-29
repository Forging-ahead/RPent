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

"""Native ManiSkill manipulation episodes for the shared simulator pool."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from robots.rl import geometry
from robots.rl.geometry import (
    Coordinates,
    grasp_axes,
    mounting_calibration,
    world_from_depth,
)
from robots.rl.perception import RecordedPerception
from robots.rl.toolkit import ActionBatch, DualArmBatch, MoveAction
from robots.rl.units import CAMERAS
from rpent.tools import ToolResult, tool

# Task Description sections from ManiSkill v3.0.0b22 (Apache-2.0).
# InsertFlower-v1 has no upstream description and uses the project instruction.
TASK_DESCRIPTIONS = {
    "DrawSVG-v1": (
        "Instantiates a table with a white canvas on it and a svg path specified "
        "with an outline. A robot with a stick is to draw the triangle with a red "
        "line."
    ),
    "DrawTriangle-v1": (
        "Instantiates a table with a white canvas on it and a goal triangle with "
        "an outline. A robot with a stick is to draw the triangle with a red line."
    ),
    "FMBAssembly1Easy-v1": (
        "This task is a simulation version of one of the Multi-Object Multi-Stage "
        "Manipulation Tasks (Assembly1) from [Functional Manipulation Benchmark "
        "(Luo et. "
        "al)](https://functional-manipulation-benchmark.github.io/index.html).\n"
        "The goal here is to assemble parts together with the help of a "
        "reorientation fixture onto a red board."
    ),
    "InsertFlower-v1": "Insert the flower into the vase.",
    "LiftPegUpright-v1": (
        "A simple task where the objective is to move a peg laying on the table to "
        "any upright position on the table"
    ),
    "PegInsertionSide-v1": (
        "Pick up a orange-white peg and insert the orange end into the box with a "
        "hole in it."
    ),
    "PickCube-v1": (
        "A simple task where the objective is to grasp a red cube with the Panda "
        "robot and move it to a target goal position. This is also the *baseline* "
        "task to test whether a robot with manipulation\n"
        "capabilities can be simulated and trained properly. Hence there is extra "
        "code for some robots to set them up properly in this environment as well "
        "as the table scene builder."
    ),
    "PickCubeSO100-v1": (
        "A simple task where the objective is to grasp a red cube with the SO100 "
        "robot and move it to a target goal position. This is also the *baseline* "
        "task to test whether a robot with manipulation\n"
        "capabilities can be simulated and trained properly. Hence there is extra "
        "code for some robots to set them up properly in this environment as well "
        "as the table scene builder."
    ),
    "PickCubeWidowXAI-v1": (
        "A simple task where the objective is to grasp a red cube with the "
        "WidowXAI robot and move it to a target goal position. This is also the "
        "*baseline* task to test whether a robot with manipulation\n"
        "capabilities can be simulated and trained properly. Hence there is extra "
        "code for some robots to set them up properly in this environment as well "
        "as the table scene builder."
    ),
    "PickSingleYCB-v1": (
        "Pick up a random object sampled from the [YCB "
        "dataset](https://www.ycbbenchmarks.com/) and move it to a random goal "
        "position"
    ),
    "PlaceSphere-v1": "Place the sphere into the shallow bin.",
    "PlugCharger-v1": (
        "The robot must pick up one of the misplaced shapes on the board/kit and "
        "insert it into the correct empty slot."
    ),
    "PokeCube-v1": (
        "A simple task where the objective is to poke a red cube with a peg and "
        "push it to a target goal position."
    ),
    "PullCube-v1": (
        "A simple task where the objective is to pull a cube onto a target."
    ),
    "PullCubeTool-v1": (
        "Given an L-shaped tool that is within the reach of the robot, leverage "
        "the\n"
        "tool to pull a cube that is out of it's reach"
    ),
    "PushCube-v1": (
        "A simple task where the objective is to push and move a cube to a goal "
        "region in front of it"
    ),
    "PushT-v1": (
        "A simulated version of the real-world push-T task from Diffusion Policy: "
        "https://diffusion-policy.cs.columbia.edu/\n"
        "\n"
        "In this task, the robot needs to:\n"
        "1. Precisely push the T-shaped block into the target region, and\n"
        "2. Move the end-effector to the end-zone which terminates the episode. [2 "
        "Not required for PushT-easy-v1]"
    ),
    "RollBall-v1": (
        "A simple task where the objective is to push and roll a ball to a goal "
        "region at the other end of the table"
    ),
    "SO100GraspCube-v1": (
        "A simple task where the objective is to grasp a cube with the SO100 arm "
        "and bring it up to a target rest pose."
    ),
    "StackCube-v1": (
        "The goal is to pick up a red cube and stack it on top of a green cube and "
        "let go of the cube without it falling"
    ),
    "StackPyramid-v1": (
        "- The goal is to pick up a red cube, place it next to the green cube, and "
        "stack the blue cube on top of the red and green cube without it falling "
        "off."
    ),
    "TwoRobotPickCube-v1": (
        "The goal is to pick up a red cube and lift it to a goal location. There "
        "are two robots in this task and the\n"
        "goal location is out of reach of the left robot while the cube is out of "
        "reach of the right robot, thus the two robots must work together\n"
        "to move the cube to the goal."
    ),
    "TwoRobotStackCube-v1": (
        "A collaborative task where two robot arms need to work together to stack "
        "two cubes. One robot must pick up the green cube and place it on the "
        "target region, while the other robot picks up the blue cube and stacks it "
        "on top of the green cube.\n"
        "\n"
        "The cubes are initially positioned such that each robot can only reach "
        "one cube - the green cube is near the right robot and the blue cube is "
        "near the left robot. This requires coordination between the robots to "
        "complete the stacking task."
    ),
    "UnitreeG1PlaceAppleInBowl-v1": (
        "Control the humanoid unitree G1 robot to grab an apple with its right arm "
        "and place it in a bowl to the side"
    ),
    "UnitreeG1TransportBox-v1": (
        "A G1 humanoid robot must find a box on a table and transport it to the "
        "other table and place it there."
    ),
}


class ToolTipBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[list[MoveAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K move_to commands for the pen tip in order.

        Args:
            actions: Ordered target poses. Omitted components keep their measured values.
            observe: Request none, all, or a declared camera after the batch.
        """
        return self._execute_actions(actions, observe=observe)


def _unbatch(value):
    from mani_skill.utils import common

    return common.unbatch(common.to_numpy(value))


class LocalManiSkillEnv:
    """Own a single seeded native RGB-D episode."""

    def __init__(
        self,
        task_name: str,
        seed: int,
        max_episode_steps: int = 10000,
        render_device: int | None = None,
    ):
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401 - register native tasks
        from mani_skill.utils.registration import REGISTERED_ENVS

        self.env_id = "PickCube-v1" if task_name == "pick_cube" else task_name
        if self.env_id not in TASK_DESCRIPTIONS:
            raise ValueError(f"Unsupported ManiSkill task: {self.env_id}")
        horizon = gym.spec(self.env_id).max_episode_steps
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        self.max_episode_steps = min(horizon, max_episode_steps)
        modes = REGISTERED_ENVS[self.env_id].cls.SUPPORTED_OBS_MODES
        obs_mode = (
            "rgbd" if "any_textures" in modes or "rgbd" in modes else "rgb+segmentation"
        )
        self.scene = gym.make(
            self.env_id,
            obs_mode=obs_mode,
            sim_backend="physx_cpu",
            render_backend="gpu" if render_device is None else f"cuda:{render_device}",
            max_episode_steps=self.max_episode_steps,
        )
        try:
            native = self.scene.unwrapped
            configs = {}
            for name, camera in native._sensor_configs.items():
                scale = 1024 / max(camera.width, camera.height)
                configs[name] = {
                    "width": round(camera.width * scale),
                    "height": round(camera.height * scale),
                }
                if camera.intrinsic is not None:
                    configs[name]["intrinsic"] = (
                        np.diag([scale, scale, 1]) @ camera.intrinsic
                    )
            native._custom_sensor_configs = configs
            obs, self.info = self.scene.reset(seed=seed, options={"reconfigure": True})
            self.obs = _unbatch(obs)
            self.last_info = {"init_state_id": seed}
            self.task_language = TASK_DESCRIPTIONS[self.env_id]
        except BaseException:
            self.scene.close()
            raise

    def get_task_language(self) -> str:
        return self.task_language

    def close(self) -> None:
        self.scene.close()


def transform(pose):
    """ManiSkill CPU poses have a leading environment dimension."""
    return np.asarray(pose.to_transformation_matrix(), dtype=float).reshape(4, 4)


def _index(link):
    return int(np.asarray(link.index).item())


def _so100_pad_edge(mesh, tip_in_jaw):
    """Slice the fingertip's inner contact face in the SO100 hinge plane."""
    from trimesh.intersections import mesh_plane
    from trimesh.proximity import closest_point_naive

    # Both URDF tip markers sit just inside their distal pad faces.
    _, _, (face,) = closest_point_naive(mesh, tip_in_jaw[None])
    pad = next(facet for facet in mesh.facets if face in facet)
    hinge_axis = [0, 0, 1]  # SO100's gripper joint in each jaw's local frame
    edge = mesh_plane(mesh, hinge_axis, tip_in_jaw, local_faces=pad).reshape(-1, 3)
    along = edge @ np.cross(mesh.face_normals[face], hinge_axis)
    return edge[[along.argmin(), along.argmax()]]


def _normalize_target(controller, target):
    space = controller._original_single_action_space
    return 2 * (target - space.low) / (space.high - space.low) - 1


class UnsupportedRobotPolicy(ValueError):
    """The registered robot lacks a public RPent action for this embodiment."""


@dataclass(frozen=True)
class ControlConfig:
    """Backend servo limits; planners never set these."""

    position_step_m: float = 0.03
    rotation_step_rad: float = 0.12
    position_tolerance_m: float = 0.004
    rotation_tolerance_rad: float = 0.02
    settle_speed_m: float = 0.001
    settle_speed_rad: float = 0.005
    max_motion_steps: int = 300
    stall_steps: int = 15
    stall_progress_m: float = 0.002
    stall_progress_rad: float = 0.01
    opening_tolerance: float = 0.08
    max_gripper_steps: int = 40
    settle_steps: int = 3
    settle_opening: float = 0.01


@dataclass(frozen=True)
class Measurement:
    """Measured end-effector pose and normalized gripper opening."""

    xyz: np.ndarray
    rotation: np.ndarray
    opening: float

    def state(self) -> dict[str, Any]:
        return {
            "pose": {
                "xyz": [round(float(value), 4) for value in self.xyz],
                "orientation_rpy": geometry.rpy_of(self.rotation),
            },
            "opening": round(self.opening, 3),
        }


def _clip_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector if norm <= limit else vector * (limit / norm)


def _stalled(errors: list[tuple[float, float]], config: ControlConfig) -> bool:
    if len(errors) <= config.stall_steps:
        return False
    (old_d, old_a), (d, a) = errors[-1 - config.stall_steps], errors[-1]
    return old_d - d < config.stall_progress_m and old_a - a < config.stall_progress_rad


class ManiSkillArm:
    def __init__(self, episode, agent):
        self.episode = episode
        self.agent = agent
        self._config = episode._config
        self.robot = agent.robot
        arm_names = getattr(agent, "arm_joint_names", ())
        if not arm_names:
            raise UnsupportedRobotPolicy(
                f"{episode.env_id}: {agent.uid} has no mapped arm for move_to"
            )
        modes = agent.supported_control_modes
        mode = next(
            (m for m in ("pd_ee_pose", "pd_joint_pos") if m in modes),
            agent.control_mode,
        )
        agent.set_control_mode(mode)
        agent.controller.reset()
        ctrl = agent.controller
        self.parts = getattr(ctrl, "controllers", {"arm": ctrl})
        self.arm = self.parts["arm"]
        self.slices = {
            key: slice(*indices)
            for key, indices in getattr(
                ctrl, "action_mapping", {"arm": (0, agent.single_action_space.shape[0])}
            ).items()
        }
        self.joints = {j.name: j for j in self.robot.active_joints}
        gripper_names = getattr(agent, "gripper_joint_names", ())
        self.arm_names = [n for n in arm_names if n not in gripper_names]
        self.mount = self.robot.root
        self.ee = getattr(self.arm, "ee_link", None)
        self.arm_slots = self.slices["arm"]
        self.arm_indices = None
        if self.ee is None:
            self.ee = getattr(agent, "tcp", None) or agent.finger1_link
            self.arm_indices = np.asarray(self.arm.active_joint_indices)
            space = self.arm.single_action_space
            self.arm_bounds = (space.low, space.high)
        self.pin = (
            self.robot.create_pinocchio_model()
            if self.arm_indices is not None or gripper_names
            else None
        )
        self.arm_mask = np.array(
            [j.name in self.arm_names for j in self.robot.active_joints]
        )
        self.gripper = self.parts.get("gripper")
        self.has_gripper = bool(gripper_names)
        self.tool_rotation = np.eye(3)
        if self.has_gripper:
            self._calibrate_gripper(gripper_names)
        self.opening_target = self._opening()
        self.last = self._hold_command()

    def _calibrate_gripper(self, names):
        """Compare fingertip separation at both physical limits using native FK."""
        gripper = self.gripper
        fingers = [
            getattr(self.agent, f"finger{i}_tip", None)
            or getattr(self.agent, f"finger{i}_link")
            for i in (1, 2)
        ]
        self.fingertips = fingers
        drive = names[0]
        if gripper is not None:
            controlled = np.asarray(
                getattr(gripper, "control_joint_indices", [0])
            ).reshape(-1)
            if len(controlled) != 1 or gripper.single_action_space.shape != (1,):
                raise UnsupportedRobotPolicy(
                    f"{self.agent.uid} needs independent finger actions"
                )
            drive = gripper.joints[int(controlled[0])].name
        self.finger_index = int(np.asarray(self.joints[drive].active_index).item())
        ends = np.asarray(self.robot.get_qlimits())[0, self.finger_index]
        if gripper is not None:
            space = getattr(
                gripper, "_original_single_action_space", gripper.single_action_space
            )
            ends = np.clip(ends, space.low, space.high)
        qpos = np.asarray(self.robot.get_qpos())[0].copy()
        gaps, axes = [], []
        for target in ends:
            qpos[self.finger_index] = target
            for name, relation in (
                getattr(getattr(gripper, "config", None), "mimic", {}) or {}
            ).items():
                idx = int(np.asarray(self.joints[name].active_index).item())
                qpos[idx] = target * relation.get("multiplier", 1) + relation.get(
                    "offset", 0
                )
            self.pin.compute_forward_kinematics(qpos)
            first, second = (self.pin.get_link_pose(_index(link)).p for link in fingers)
            tcp = self.pin.get_link_pose(_index(self.ee)).to_transformation_matrix()
            wrist = self.pin.get_link_pose(
                _index(self.joints[self.arm_names[-1]].child_link)
            ).p
            jaw = first - second
            gaps.append(np.linalg.norm(jaw))
            approach = (first + second) / 2 - wrist
            axes.append((tcp[:3, :3].T @ jaw, tcp[:3, :3].T @ approach))
        if ends[0] >= ends[1] or abs(gaps[1] - gaps[0]) < 1e-5:
            raise UnsupportedRobotPolicy(
                f"{self.agent.uid}: cannot calibrate parallel jaw travel"
            )
        opened = int(np.argmax(gaps))
        self.closed_position, self.open_position = ends[1 - opened], ends[opened]
        jaw, approach = axes[opened]
        jaw = jaw / np.linalg.norm(jaw)
        approach = approach - jaw * (jaw @ approach)
        self.tool_rotation = grasp_axes(jaw, approach)

    def jaw_mm(self):
        """Measure inner clearance between the opposing fingertip collision pads."""
        from mani_skill.utils.geometry.trimesh_utils import get_component_mesh

        if not hasattr(self, "_pad_meshes"):
            self._pad_meshes = []
            for tip in self.fingertips:
                link = tip
                mesh = get_component_mesh(link._objs[0], to_world_frame=False)
                while mesh is None:
                    link = link.joint.parent_link
                    mesh = get_component_mesh(link._objs[0], to_world_frame=False)
                vertices = mesh.vertices
                if self.agent.uid == "so100":
                    marker = transform(link.pose.inv() * tip.pose)[:3, 3]
                    vertices = _so100_pad_edge(mesh, marker)
                self._pad_meshes.append((link, vertices))
        points = []
        for link, vertices in self._pad_meshes:
            pose = transform(link.pose)
            points.append(vertices @ pose[:3, :3].T + pose[:3, 3])
        if self.agent.uid == "so100":
            from scipy.optimize import lsq_linear

            # The pads rotate about a common hinge. Their physical gap is the
            # shortest distance between the two finite edges in its mid-plane.
            (a, b), (c, d) = points
            fit = lsq_linear(
                np.column_stack((b - a, c - d)), c - a, bounds=(0, 1), method="bvls"
            )
            return round(float(np.linalg.norm(fit.fun)) * 1000, 1)
        axis = self._tcp()[:3, :3] @ self.tool_rotation[:, 0]
        first, second = (v @ axis for v in points)
        gap = max(first.min() - second.max(), second.min() - first.max(), 0.0)
        return round(float(gap) * 1000, 1)

    def _opening(self):
        if not self.has_gripper:
            return 0.0
        q = np.asarray(self.robot.get_qpos())[0, self.finger_index]
        travel = self.open_position - self.closed_position
        return float(np.clip((q - self.closed_position) / travel, 0, 1))

    def _tcp(self):
        pose = getattr(self.agent, "tcp_pose", None)
        return transform(self.ee.pose if pose is None else pose)

    def _measure_native(self):
        tcp = self._tcp()
        return Measurement(tcp[:3, 3], tcp[:3, :3], self._opening())

    @property
    def coordinates(self):
        return self.episode.coordinates

    @property
    def ended(self):
        return self.episode.ended

    def _ended_reason(self):
        return "terminated" if self.episode.terminated else "truncated"

    def _hold_command(self):
        command = np.zeros(self.agent.single_action_space.shape, dtype=np.float32)
        for name, component in self.parts.items():
            if (
                name not in {"arm", "gripper", "base"}
                and not component.config.use_delta
            ):
                command[self.slices[name]] = np.asarray(component.qpos)[0]
        if self.arm_indices is not None:
            command[self.arm_slots] = np.asarray(self.arm.qpos)[0]
        else:
            command[self.arm_slots] = self._cartesian_input(transform(self.ee.pose))
        if self.has_gripper:
            self._command_gripper(command, self.opening_target)
        return command

    def _cartesian_input(self, world):
        ctrl = self.arm
        relative = np.linalg.solve(transform(ctrl.root_link.pose), world)
        if ctrl.config.use_delta:
            # The Bridge controller integrates deltas from its previous target.
            reference = transform(
                ctrl._target_pose if ctrl.config.use_target else ctrl.ee_pose_at_base
            )
            relative[:3, 3] -= reference[:3, 3]
            relative[:3, :3] = relative[:3, :3] @ reference[:3, :3].T
        if (
            ctrl.config.frame != "root_translation:root_aligned_body_rotation"
            or ctrl.config.normalize_action
        ):
            raise UnsupportedRobotPolicy(
                f"Unsupported native Cartesian convention for {self.agent.uid}"
            )
        return np.r_[
            relative[:3, 3], Rotation.from_matrix(relative[:3, :3]).as_euler("XYZ")
        ]

    def _bounded_pose_step(
        self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
    ):
        """World-frame translation and rotation increments, plus unclipped errors."""
        position = xyz - current.xyz
        angle = Rotation.from_matrix(rotation @ current.rotation.T).as_rotvec()
        return (
            _clip_norm(position, self._config.position_step_m),
            _clip_norm(angle, self._config.rotation_step_rad),
            float(np.linalg.norm(position)),
            float(np.linalg.norm(angle)),
        )

    def _pose_action(self, current, xyz, rotation):
        position, rotation_step, distance, angle = self._bounded_pose_step(
            current, xyz, rotation
        )
        target = np.eye(4)
        target[:3, 3] = current.xyz + position
        target[:3, :3] = (
            Rotation.from_rotvec(rotation_step).as_matrix() @ current.rotation
        )
        # SO100's grasp centre follows the moving jaw. Re-measure the link offset each step.
        link_target = target @ np.linalg.solve(self._tcp(), transform(self.ee.pose))
        command = self.last.copy()
        if self.arm_indices is None:
            command[self.arm_slots] = self._cartesian_input(link_target)
        else:
            command[self.arm_slots] = self._joint_target(link_target)
        if self.has_gripper:
            self._command_gripper(command, self.opening_target)
        return command, distance, angle

    def _joint_target(self, link_target):
        import sapien

        goal = np.linalg.solve(transform(self.robot.root.pose), link_target)
        solution, _, _ = self.pin.compute_inverse_kinematics(
            _index(self.ee),
            sapien.Pose(goal),
            initial_qpos=np.asarray(self.robot.get_qpos())[0],
            active_qmask=self.arm_mask,
            max_iterations=100,
        )
        return np.clip(solution[self.arm_indices], *self.arm_bounds)

    def _command_gripper(self, action, opening):
        self.opening_target = opening
        q = self.closed_position + opening * (self.open_position - self.closed_position)
        if self.gripper is None:
            # SO100 uses one combined joint-position controller.
            action[self.finger_index] = q
        else:
            ctrl = self.gripper
            if ctrl.config.normalize_action:
                q = _normalize_target(ctrl, q)
            action[self.slices["gripper"]] = q

    def _step(self, action):
        # G1's two arms share the same body target vector.
        self.last[:] = action
        self.episode.step_controllers()

    def measure(self) -> Measurement:
        native = self._measure_native()
        return Measurement(
            self.coordinates.points(native.xyz),
            self.coordinates.orientation(native.rotation @ self.tool_rotation),
            native.opening,
        )

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Servo the native TCP, keeping omitted components at their measured values."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        if xyz is None and orientation_rpy is None:
            return ToolResult(data={"error": "Supply xyz, orientation_rpy, or both."})
        start = self.measure()
        target = self.coordinates.world_position(
            start.xyz if xyz is None else np.asarray(xyz, dtype=np.float64)
        )
        goal = (
            self.coordinates.world_orientation(start.rotation)
            if orientation_rpy is None
            else self.coordinates.world_orientation(
                Rotation.from_euler("xyz", orientation_rpy).as_matrix()
            )
        ) @ self.tool_rotation.T
        config = self._config
        errors: list[tuple[float, float]] = []
        reason = None
        previous = self._measure_native()
        for steps in itertools.count():
            current = self._measure_native()
            action, distance, angle = self._pose_action(current, target, goal)
            errors.append((distance, angle))
            settled = (
                np.linalg.norm(current.xyz - previous.xyz) < config.settle_speed_m
                and Rotation.from_matrix(
                    current.rotation @ previous.rotation.T
                ).magnitude()
                < config.settle_speed_rad
            )
            previous = current
            within = (
                distance < config.position_tolerance_m
                and angle < config.rotation_tolerance_rad
            )
            stalled = _stalled(errors, config)
            if within and (settled or stalled or steps >= config.max_motion_steps):
                break
            if self.ended:
                reason = self._ended_reason()
            elif steps >= config.max_motion_steps:
                reason = "max_steps"
            elif stalled:
                reason = "stalled"
            if reason is not None:
                break
            self._step(action)
        return ToolResult(
            data={
                "status": "reached" if reason is None else "partial",
                **({} if reason is None else {"reason": reason}),
                "env_steps": steps,
                "position_error_m": round(distance, 4),
                "rotation_error_rad": round(angle, 3),
            }
        )

    def set_gripper(self, opening: float) -> ToolResult:
        """Change the jaw opening while holding the measured TCP pose."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        config = self._config
        hold = self._measure_native()
        hold_xyz = hold.xyz.copy()
        previous, still, reason = hold.opening, 0, None
        for steps in itertools.count():
            current = self._measure_native()
            error = opening - current.opening
            still = (
                still + 1
                if abs(current.opening - previous) < config.settle_opening
                else 0
            )
            previous = current.opening
            settled = still >= config.settle_steps
            within = abs(error) <= config.opening_tolerance
            if within and settled:
                break
            if self.ended:
                reason = self._ended_reason()
            elif steps >= config.max_gripper_steps:
                reason = "max_steps"
            elif settled and error < 0:
                reason = "blocked"
            if reason is not None:
                break
            action, _, _ = self._pose_action(current, hold_xyz, hold.rotation)
            self._command_gripper(action, opening)
            self._step(action)
        return ToolResult(
            data={
                "status": "reached" if reason is None else "partial",
                **({} if reason is None else {"reason": reason}),
                "env_steps": steps,
                "opening_error": round(error, 3),
            }
        )


class ManiSkillJointArm(ManiSkillArm):
    """Use selected channels of an absolute joint-position controller."""

    def __init__(
        self,
        episode,
        agent,
        tcp,
        mount,
        targets,
        channels,
        arm,
        fingers,
        fingertips,
        palm,
    ):
        self.episode = episode
        self.agent = agent
        self._config = episode._config
        self.robot = agent.robot
        self.ee, self.mount = tcp, mount
        self.last = targets
        joints = self.robot.active_joints_map
        self.arm_slots = [channels[n] for n in arm]
        self.arm_indices = [int(np.asarray(joints[n].active_index).item()) for n in arm]
        self.arm_mask = np.isin(np.arange(self.robot.dof[0]), self.arm_indices)
        self.pin = self.robot.create_pinocchio_model()
        limits = np.asarray(self.robot.get_qlimits())[0]
        self.arm_bounds = limits[self.arm_indices].T
        self.has_gripper = True
        self.finger_slots = [channels[n] for n in fingers]
        self.finger_indices = [
            int(np.asarray(joints[n].active_index).item()) for n in fingers
        ]
        limits = limits[self.finger_indices]
        # Both robots use zero as their open pose. Flex toward the longer travel.
        self.closed = (
            0.7 * limits[np.arange(len(fingers)), np.abs(limits).argmax(axis=1)]
        )
        self.fingertips = [self.robot.links_map[name] for name in fingertips]
        first, second = [transform(link.pose)[:3, 3] for link in self.fingertips]
        wrist = transform(self.robot.links_map[palm].pose)[:3, 3]
        tcp_rotation = self._tcp()[:3, :3].T
        jaw = first - second
        jaw /= np.linalg.norm(jaw)
        approach = (first + second) / 2 - wrist
        self.tool_rotation = grasp_axes(
            tcp_rotation @ jaw, tcp_rotation @ (approach - jaw * (jaw @ approach))
        )
        self.opening_target = self._opening()

    def _tcp(self):
        return transform(self.ee.pose)

    def _opening(self):
        qpos = np.asarray(self.robot.get_qpos())[0, self.finger_indices]
        return float(
            np.clip(1 - qpos @ self.closed / (self.closed @ self.closed), 0, 1)
        )

    def _command_gripper(self, action, opening):
        self.opening_target = opening
        action[self.finger_slots] = (1 - opening) * self.closed


def _joint_position_channels(agent):
    """Measure initial hold targets in the native action order, including mimic hands."""
    agent.set_control_mode("pd_joint_pos")
    agent.controller.reset()
    controller = agent.controller
    targets = np.zeros(agent.single_action_space.shape, dtype=np.float32)
    channels = {}
    for name, part in controller.controllers.items():
        start, end = controller.action_mapping[name]
        if start == end:  # Passive joints have state, but no action channels.
            continue
        indices = getattr(part, "control_joint_indices", range(len(part.joints)))
        targets[start:end] = np.asarray(part.qpos)[0, indices]
        channels.update(
            (part.joints[int(j)].name, start + i) for i, j in enumerate(indices)
        )
    return targets, channels


def g1_arms(episode, agent):
    targets, channels = _joint_position_channels(agent)
    arms = {}
    for side in ("left", "right"):
        arm = [
            name
            for name in channels
            if name.startswith((f"{side}_shoulder", f"{side}_elbow"))
        ]
        arms[side] = ManiSkillJointArm(
            episode,
            agent,
            getattr(agent, f"{side}_tcp"),
            agent.robot.active_joints_map[arm[0]].child_link,
            targets,
            channels,
            arm,
            getattr(agent, f"{side}_finger_joints"),
            (f"{side}_two_link", f"{side}_four_link"),
            f"{side}_palm_link",
        )
    return arms


def floating_hand(episode, agent):
    targets, channels = _joint_position_channels(agent)
    return ManiSkillJointArm(
        episode,
        agent,
        agent.robot.links_map[agent.ee_link_name],
        agent.robot.root,
        targets,
        channels,
        agent.root_joint_names,
        [n for n in channels if n not in agent.root_joint_names],
        ("thumb_tip", "index_tip"),
        "base",
    )


class ManiSkillRLPrimitives(RecordedPerception):
    """Drive the native arm through its pose controller."""

    defer_unrecorded_capture = True

    def _display_shape(self, native_shape: tuple[int, int]) -> tuple[int, int]:
        if self.display_size is None or max(native_shape) <= self.display_size:
            return native_shape
        height, width = native_shape
        scale = self.display_size / max(native_shape)
        return max(1, round(height * scale)), max(1, round(width * scale))

    @staticmethod
    def tool_profile(toolkit, perception):
        """Select the shared action batch and cameras supported by this robot."""
        if perception is None:
            cameras = CAMERAS["maniskill"]
            return ActionBatch(toolkit).execute_actions, (cameras,) * 3
        capabilities = perception.tool_capabilities
        if not capabilities["gripper"]:
            batch = ToolTipBatch(toolkit).execute_actions
        else:
            batch_type = DualArmBatch if capabilities["dual_arm"] else ActionBatch
            batch = batch_type(toolkit).execute_actions
        rgb = capabilities["rgb_cameras"]
        return batch, (
            rgb,
            rgb if capabilities["segment"] else (),
            capabilities["depth_cameras"],
        )

    def __init__(self, *, env: LocalManiSkillEnv, max_episode_steps: int, **kwargs):
        self._init_perception(
            env=env,
            max_episode_steps=env.max_episode_steps,
            **kwargs,
        )
        self._config = ControlConfig(position_step_m=0.07)
        self.env_id = env.env_id
        self._obs, self._info = env.obs, env.info
        sensors = self._obs.get("sensor_data", {})
        params = self._obs.get("sensor_param", {})
        self.cameras = tuple(name for name, data in sensors.items() if "rgb" in data)
        self.depth_cameras = tuple(
            name
            for name in self.cameras
            if {"intrinsic_cv", "extrinsic_cv"} <= params.get(name, {}).keys()
        )
        self.terminated = self.truncated = False
        native = self.env.scene.unwrapped
        group = getattr(native.agent, "agents_dict", None)
        self.agent_keys = None
        self._mount_forward_axis = 0
        if group is not None:
            agents = {
                side: getattr(native, f"{side}_agent", None)
                for side in ("left", "right")
            }
            if len(group) != 2 or any(agent is None for agent in agents.values()):
                raise UnsupportedRobotPolicy(
                    f"{self.env_id} needs a physical arm mapping"
                )
            self.arms = {
                side: ManiSkillArm(self, agent) for side, agent in agents.items()
            }
            self.agent_keys = {
                side: next(key for key, member in group.items() if member is agent)
                for side, agent in agents.items()
            }
        elif native.agent.uid in {
            "unitree_g1_simplified_upper_body",
            "unitree_g1_simplified_upper_body_with_head_camera",
        }:
            self.arms = g1_arms(self, native.agent)
        elif native.agent.uid == "floating_ability_hand_right":
            self.arms = {"arm": floating_hand(self, native.agent)}
            # The floating hand's fixed root has its +X axis pointing down.
            self._mount_forward_axis = 2
        else:
            self.arms = {"arm": ManiSkillArm(self, native.agent)}
        self.dual_arm = len(self.arms) == 2
        self.has_gripper = bool(self.arms) and all(
            arm.has_gripper for arm in self.arms.values()
        )
        self.tool_capabilities = {
            "rgb_cameras": list(self.cameras),
            "depth_cameras": list(self.depth_cameras),
            "segment": bool(self.cameras) and self._sam3 is not None,
            "dual_arm": self.dual_arm,
            "gripper": self.has_gripper,
        }
        table = getattr(getattr(native, "table_scene", None), "table", None)
        mesh = table.get_first_collision_mesh() if table is not None else None
        self.surface_kind = "table" if mesh is not None else "floor"
        if mesh is None:
            ground = getattr(native, "ground", None)
            if ground is None:
                ground = native.scene.actors.get("ground")
            if ground is None:
                raise ValueError(f"Missing support surface in {self.env_id}")
            # SAPIEN represents infinite floors with a plane collision.
            body = ground._objs[0].find_component_by_type(
                __import__("sapien").physx.PhysxRigidStaticComponent
            )
            plane = next(
                shape
                for shape in body.collision_shapes
                if type(shape).__name__ == "PhysxCollisionShapePlane"
            )
            self.surface = (ground._objs[0].pose * plane.local_pose).p
        else:
            self.surface = mesh.bounds[1]
        self._refresh_coordinates()
        self._save_artifact("coordinates.json", self.coordinates.metadata(), None)

    @property
    def ended(self) -> bool:
        return self.terminated or self.truncated

    def native_success(self) -> bool:
        success = self._info.get("success")
        if success is None:
            raise ValueError(f"{self.env_id} did not report its native success flag")
        return bool(success)

    def jaw_mm(self):
        if not self.has_gripper:
            return None
        widths = {side: arm.jaw_mm() for side, arm in self.arms.items()}
        return widths if self.dual_arm else widths["arm"]

    def robot_state(self) -> dict:
        states = {}
        for name, arm in self.arms.items():
            measured = arm.measure().state()
            if not arm.has_gripper:
                measured.pop("opening")
            states[name] = measured
        if self.dual_arm:
            return {**states, "env_steps": self.env_steps}
        state = {**states["arm"], "env_steps": self.env_steps}
        goal = self._obs.get("extra", {}).get("goal_pos")
        if goal is not None:
            state["goal"] = {
                "xyz": self.coordinates.points(np.asarray(goal)).round(4).tolist()
            }
        return state

    def _refresh_coordinates(self):
        if self.dual_arm:
            calibration = mounting_calibration(
                transform(self.arms["left"].mount.pose)[:3, 3],
                transform(self.arms["right"].mount.pose)[:3, 3],
                self.surface,
                support_surface=self.surface_kind,
            )
        else:
            mount = transform(self.arms["arm"].mount.pose)
            calibration = {
                "base_xyz": mount[:3, 3],
                "base_rotation": np.roll(
                    mount[:3, :3], -self._mount_forward_axis, axis=1
                ),
                f"{self.surface_kind}_top_xyz": self.surface,
            }
        calibration["tcp"] = (
            "native_grasp_tcp" if self.has_gripper else "native_tool_tip"
        )
        coords = Coordinates.from_control({"coordinate_calibration": calibration})
        self.coordinates = (
            coords.after(self.coordinates) if hasattr(self, "coordinates") else coords
        )

    def move_to(self, *, arm="arm", **target):
        return self.arms[arm].move_to(**target)

    def set_gripper(self, *, opening, arm="arm"):
        return self.arms[arm].set_gripper(opening=opening)

    def step_controllers(self, *, check_cancelled=True) -> None:
        if check_cancelled:
            self._check_cancelled()
        if self.ended:
            raise RuntimeError("ManiSkill episode has ended")
        # Explicit batch dimensions remain valid after an official control-mode switch.
        if self.agent_keys is not None:
            action = {
                self.agent_keys[k]: arm.last[None, :] for k, arm in self.arms.items()
            }
        else:
            action = next(iter(self.arms.values())).last[None, :]
        native = self.env.scene.unwrapped
        mode = native.obs_mode
        try:
            if not self.record_artifacts:
                native._obs_mode = "state_dict"
            obs, _, terminated, truncated, self._info = self.env.scene.step(action)
        finally:
            native._obs_mode = mode
        self.terminated, self.truncated = (
            bool(terminated),
            bool(truncated) and not bool(terminated),
        )
        self._obs = _unbatch(obs)
        self.env_steps += 1

        if self.record_artifacts and self.cameras:
            self.frames.append(self._obs["sensor_data"][self.cameras[0]]["rgb"].copy())
        self._refresh_coordinates()

    def record_observation(self, **kwargs):
        # The control loop already captured the last native frame for this observation.
        has_native_frame = bool(self.frames)
        record = super().record_observation(**kwargs)
        if self.record_artifacts and has_native_frame:
            self.frames.pop()
        return record

    def terminal_flags(self, state: dict) -> dict[str, bool]:
        return {"terminated": self.terminated, "truncated": self.truncated}

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict]:
        if "sensor_data" not in self._obs:
            scene = self.env.scene
            self._obs = _unbatch(scene.unwrapped.get_obs())
        data = self._obs["sensor_data"][camera]
        rgb = data["rgb"]
        params = self._obs["sensor_param"][camera]
        extrinsic = np.asarray(params["extrinsic_cv"], dtype=float)
        if extrinsic.shape == (3, 4):
            extrinsic = np.vstack((extrinsic, [0, 0, 0, 1]))
        elif extrinsic.shape != (4, 4):
            raise ValueError("camera extrinsic must be a 3x4 or 4x4 transform")
        calibration = {
            "intrinsic_K": np.asarray(params["intrinsic_cv"]).tolist(),
            "extrinsic_cam2world": np.linalg.inv(extrinsic).tolist(),
        }
        # ManiSkill reports axial depth in millimetres, zero marks missing pixels.
        depth = data.get("depth")
        if depth is None:
            # Some native observation modes omit the calibrated sensor's depth channel.
            sensor = self.env.scene.unwrapped._sensors[camera]
            depth = _unbatch(
                sensor.get_obs(rgb=False, position=False, segmentation=False)["depth"]
            )
        depth = np.asarray(depth, dtype=np.float32) / 1000
        if depth.ndim == 3:
            depth = depth.squeeze(axis=-1)
        depth[depth <= 0] = np.nan
        points = world_from_depth(depth, calibration).astype(np.float32)
        return rgb, points, calibration
