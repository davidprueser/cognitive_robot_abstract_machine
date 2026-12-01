"""
A robot driving with collision avoidance leaves its parked arms where they are.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pytest

from coraplex.robot_plans.actions.core.navigation import NavigateAction
from krrood_spatial_math.spatial_types import Pose
from semantic_digital_twin.callbacks.callback import StateChangeCallback
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.robots.tiago import Tiago
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from ...plan_running import robot_extensions, run_plan

# %% recording joint positions


@dataclass(eq=False, kw_only=True)
class JointPositionRecorder(StateChangeCallback):
    """
    Records the positions of some joints at every change of the world's state.
    """

    joints: list[ActiveConnection1DOF]
    """
    The joints whose positions are recorded.
    """

    positions: list[list[float]] = field(default_factory=list, init=False)
    """
    The joints' positions, one list per state change, in the order of :attr:`joints`.
    """

    def on_state_change(self, **kwargs) -> None:
        self.positions.append([float(joint.position) for joint in self.joints])


# %% driving


def test_tiago_keeps_its_parked_arms_still_while_driving_with_collision_avoidance(
    _tiago_world_setup,
) -> None:
    """
    Driving one metre forward moves only the base: every arm joint stays at its park
    position at every step of the run.
    """
    world = deepcopy(_tiago_world_setup)
    [tiago] = world.get_semantic_annotations_by_type(Tiago)
    park_states = [
        arm.get_joint_state_by_type(StaticJointState.PARK) for arm in tiago.all_arms
    ]
    for park_state in park_states:
        park_state.apply_to(world)
    joints = [joint for state in park_states for joint in state.connections]
    park_positions = [float(joint.position) for joint in joints]
    recorder = JointPositionRecorder(_world=world, joints=joints)
    start = tiago.root.global_pose

    run_plan(
        NavigateAction(
            target_location=Pose.from_xyz_rpy(
                x=float(start.x) + 1.0, y=float(start.y), reference_frame=world.root
            )
        ),
        robot_extensions(tiago),
        collision_avoidance=True,
    )
    recorder.stop()

    largest_arm_motion = float(
        np.max(np.abs(np.array(recorder.positions) - park_positions))
    )
    assert len(recorder.positions) > 1
    assert largest_arm_motion == pytest.approx(0.0, abs=1e-6)
