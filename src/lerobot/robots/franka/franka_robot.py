#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import sys
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.cameras import make_cameras_from_configs
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ..robot import Robot
from .config_franka import FrankaRobotConfig

logger = logging.getLogger(__name__)


def _ensure_franky_importable() -> None:
    """Ensure franky and related dependencies can be imported."""
    # Try direct import first
    try:
        import franky  # noqa: F401
        return
    except ImportError:
        pass

    # Fallback: add third_repo/franky to path
    # This assumes teleop structure is accessible
    try:
        teleop_root = Path(__file__).resolve().parents[5] / "teleop"
        franky_path = teleop_root / "teleop_code" / "third_repo" / "franky"
        if franky_path.exists():
            franky_str = str(franky_path)
            if franky_str not in sys.path:
                sys.path.insert(0, franky_str)
    except Exception:
        pass


def _load_franky_modules():
    """Dynamically load franky modules with fallback."""
    _ensure_franky_importable()

    try:
        from franky import (
            CartesianVelocityMotion,
            Duration,
            Gripper,
            JointMotion,
            JointVelocityMotion,
            RelativeDynamicsFactor,
            Robot as FrankyRobot,
            Twist,
        )
        from franky._franky import ControlException

        return {
            "CartesianVelocityMotion": CartesianVelocityMotion,
            "Duration": Duration,
            "Gripper": Gripper,
            "JointMotion": JointMotion,
            "JointVelocityMotion": JointVelocityMotion,
            "RelativeDynamicsFactor": RelativeDynamicsFactor,
            "FrankyRobot": FrankyRobot,
            "Twist": Twist,
            "ControlException": ControlException,
        }
    except ImportError as e:
        logger.error(
            f"Failed to import franky modules. Ensure franky is installed or available at: "
            f"/teleop/teleop_code/third_repo/franky. Error: {e}"
        )
        raise


# Load modules at module import time
_FRANKY_MODULES = _load_franky_modules()


class FrankaRobot(Robot):
    """
    LeRobot adapter for Franka robot using the franky control library.

    Provides a standardized interface to control Franka via:
    - Joint velocity control for policy execution
    - Franka native gripper control
    - Dual RealSense cameras for observation
    """

    config_class = FrankaRobotConfig
    name = "franka"

    def __init__(self, config: FrankaRobotConfig):
        super().__init__(config)
        self.config = config
        self.robot = None
        self.gripper = None
        self.cameras = make_cameras_from_configs(config.cameras)

        self.last_gripper_target_width = None
        self.gripper_runtime_max_width = None

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        """Define observation structure: joint positions + gripper width + images."""
        features = {
            "observation.state": (8,),  # 7 joint positions + 1 gripper width
        }
        # Add camera features
        for cam_name in self.cameras:
            h = self.config.cameras[cam_name].height
            w = self.config.cameras[cam_name].width
            features[f"observation.images.{cam_name}"] = (h, w, 3)
        return features

    @cached_property
    def action_features(self) -> dict[str, type]:
        """Define action structure: 8 dimensions (7 joint velocities + 1 gripper target width)."""
        return {"action": (8,)}

    @property
    def is_connected(self) -> bool:
        """Check if robot and all cameras are connected."""
        robot_ok = self.robot is not None
        cameras_ok = all(cam.is_connected for cam in self.cameras.values()) if self.cameras else True
        return robot_ok and cameras_ok

    @property
    def is_calibrated(self) -> bool:
        """Franka through franky does not require LeRobot-side motor calibration."""
        return True

    def calibrate(self) -> None:
        """No-op: calibration is handled by Franka control stack."""
        return

    def configure(self) -> None:
        """No-op placeholder for Robot interface compatibility."""
        return

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        """Connect to Franka robot and cameras."""
        logger.info(f"Connecting to Franka at {self.config.ip_address}...")

        FrankyRobot = _FRANKY_MODULES["FrankyRobot"]
        Gripper = _FRANKY_MODULES["Gripper"]
        RelativeDynamicsFactor = _FRANKY_MODULES["RelativeDynamicsFactor"]

        try:
            self.robot = FrankyRobot(self.config.ip_address)
            self.robot.recover_from_errors()

            # Set dynamics factor for safety
            self.robot.relative_dynamics_factor = RelativeDynamicsFactor(
                self.config.relative_dynamics_factor
            )

            if self.config.enable_gripper:
                logger.info("Connecting to Franka native gripper...")
                self.gripper = Gripper(self.config.ip_address)
                try:
                    self.gripper_runtime_max_width = float(self.gripper.max_width)
                except Exception:
                    self.gripper_runtime_max_width = float(self.config.gripper_max_width)

            # Connect cameras
            for cam in self.cameras.values():
                cam.connect()

            logger.info(f"{self} connected successfully.")

        except Exception as e:
            logger.error(f"Failed to connect to Franka: {e}")
            self.disconnect()
            raise

    @check_if_not_connected
    def disconnect(self) -> None:
        """Disconnect from Franka robot and cameras."""
        logger.info(f"Disconnecting {self}...")

        if self.gripper is not None:
            try:
                self.gripper.open(self.config.gripper_move_speed)
            except Exception as e:
                logger.warning(f"Error opening gripper on disconnect: {e}")

        for cam in self.cameras.values():
            try:
                if cam.is_connected:
                    cam.disconnect()
            except Exception as e:
                logger.warning(f"Error disconnecting camera {cam}: {e}")

        self.robot = None
        self.gripper = None

    def get_observation(self) -> dict[str, Any]:
        """Read current robot state and camera images."""
        if not self.is_connected:
            raise RuntimeError("Robot is not connected. Call connect() first.")

        # Read joint positions (7 DOF) and gripper width
        state_q = np.array(self.robot.state.q, dtype=np.float32)  # 7 joint angles
        width_val = None
        try:
            if self.gripper is not None and hasattr(self.gripper, "width"):
                width_val = float(self.gripper.width)
        except Exception:
            width_val = None

        if width_val is None:
            width_val = float(getattr(self.robot.state, "gripper_width", 0.0))

        gripper_width = np.array([width_val], dtype=np.float32)

        observation = {
            "observation.state": np.concatenate([state_q, gripper_width]),
        }

        # Read camera frames
        for cam_name, cam in self.cameras.items():
            frame = cam.async_read()
            if frame is not None:
                observation[f"observation.images.{cam_name}"] = frame

        return observation

    def send_action(self, action: dict[str, Any] | np.ndarray) -> None:
        """
        Execute action: joint velocity control + gripper control.

        Args:
            action: Dictionary with key "action" (8D array) or direct ndarray.
                    First 7 dims: target joint velocities (rad/s)
                    8th dim: gripper target width (m)
        """
        if not self.is_connected:
            raise RuntimeError("Robot is not connected. Call connect() first.")

        # Extract action array
        if isinstance(action, dict):
            action_array = action.get("action", action.get("action"))
            if action_array is None:
                raise ValueError("Action dict must contain 'action' key")
        else:
            action_array = action

        action_array = np.asarray(action_array, dtype=np.float32)

        if action_array.shape != (8,):
            raise ValueError(f"Expected action shape (8,), got {action_array.shape}")

        # Extract joint velocities and gripper target width
        joint_velocities = action_array[:7]
        gripper_target_width = action_array[7]

        # Send joint velocity command
        self._send_joint_velocity_command(joint_velocities)

        # Handle gripper command
        if self.gripper is not None:
            self._send_gripper_target_width(gripper_target_width)

    def _send_joint_velocity_command(self, velocities: np.ndarray) -> None:
        """Send joint velocity command to robot."""
        JointVelocityMotion = _FRANKY_MODULES["JointVelocityMotion"]
        Duration = _FRANKY_MODULES["Duration"]

        try:
            motion = JointVelocityMotion(
                velocities.tolist(),
                duration=Duration(self.config.joint_velocity_duration_ms),
            )
            self.robot.move(motion, asynchronous=True)
        except Exception as e:
            logger.error(f"Error sending joint velocity command: {e}")
            raise

    def move_to_home(self, home_joints: list[float]) -> None:
        """Move robot to a specified home joint position."""
        if not self.is_connected:
            raise RuntimeError("Robot is not connected. Call connect() first.")
        if len(home_joints) != 7:
            raise ValueError(f"Expected 7 home joint values, got {len(home_joints)}")

        JointMotion = _FRANKY_MODULES["JointMotion"]
        try:
            self.robot.recover_from_errors()
        except Exception:
            pass

        self.robot.move(JointMotion([float(v) for v in home_joints]))

    def _send_gripper_target_width(self, target_width: float) -> None:
        """
        Handle gripper command as absolute target width (meters).

        Args:
            target_width: Target gripper opening width in meters.
        """
        try:
            max_width = float(
                self.gripper_runtime_max_width
                if self.gripper_runtime_max_width is not None
                else self.config.gripper_max_width
            )
            clamped = float(np.clip(float(target_width), self.config.gripper_min_width, max_width))

            if self.last_gripper_target_width is not None:
                if abs(clamped - self.last_gripper_target_width) < float(self.config.gripper_command_epsilon):
                    return

            self.gripper.move_async(clamped, float(self.config.gripper_move_speed))
            self.last_gripper_target_width = clamped
        except Exception as e:
            logger.warning(f"Error sending gripper target width: {e}")
