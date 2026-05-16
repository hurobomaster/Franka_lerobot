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

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig


@dataclass
class FrankaConfig:
    """Base configuration class for Franka robot."""

    # Franka FCI IP address
    ip_address: str = "10.19.131.202"

    # Enable gripper control (Franka native gripper)
    enable_gripper: bool = True

    # Relative dynamics factor for franky (safety: 0.0-1.0, lower = slower)
    relative_dynamics_factor: float = 0.15

    # Gripper command speed (m/s)
    gripper_move_speed: float = 0.08

    # Clamp range for gripper target width from policy action[7] (m)
    gripper_min_width: float = 0.0
    gripper_max_width: float = 0.08

    # Deadband to avoid issuing redundant gripper move commands (m)
    gripper_command_epsilon: float = 0.001

    # Joint velocity motion duration (ms) per control step
    joint_velocity_duration_ms: int = 80

    # cameras
    cameras: dict[str, CameraConfig] = field(default_factory=dict)


@RobotConfig.register_subclass("franka")
@dataclass
class FrankaRobotConfig(RobotConfig, FrankaConfig):
    pass
