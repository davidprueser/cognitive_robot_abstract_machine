"""
The self collisions Tiago's collision configuration leaves its collision avoidance to
keep apart.
"""

from __future__ import annotations

from copy import deepcopy

from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.robots.tiago import Tiago

# %% parked arms


def test_tiago_with_parked_arms_has_no_two_links_inside_its_self_collision_buffer(
    _tiago_world_setup,
) -> None:
    """
    With both arms parked, no pair of Tiago's links the collision checker reports is
    closer than the self-collision buffer, so self-collision avoidance has nothing to
    push apart.
    """
    world = deepcopy(_tiago_world_setup)
    [tiago] = world.get_semantic_annotations_by_type(Tiago)
    for arm in tiago.all_arms:
        arm.get_joint_state_by_type(StaticJointState.PARK).apply_to(world)
    own_bodies = set(tiago.bodies_with_collision)
    manager = world.collision_manager
    manager.update_collision_matrix()

    close_pairs = [
        (contact.body_a.name.name, contact.body_b.name.name)
        for contact in manager.compute_collisions().contacts
        if contact.body_a in own_bodies and contact.body_b in own_bodies
    ]

    assert close_pairs == []
