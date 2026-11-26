"""
Tests of :class:`SlidingDoorElevator`, the elevator cabin with two doors sliding apart.
"""

from __future__ import annotations

import pytest

from semantic_digital_twin.predefined_maps.sliding_door_elevator import (
    SlidingDoorElevator,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Elevator
from semantic_digital_twin.world import World

# %% fixtures


@pytest.fixture()
def sliding_door_elevator() -> SlidingDoorElevator:
    """
    :return: An elevator description with every default.
    """
    return SlidingDoorElevator()


def spawn_alone(sliding_door_elevator: SlidingDoorElevator) -> tuple[World, Elevator]:
    """
    :param sliding_door_elevator: The elevator to spawn.
    :return: A world holding nothing but the elevator, and the elevator in it.
    """
    world = World.create_with_root_body("root")
    return world, sliding_door_elevator.spawn(world=world, name="elevator")


# %% doors


def test_opening_slides_each_door_away_from_the_middle_by_its_width(
    sliding_door_elevator,
):
    """
    Opening clears the whole front: each door slides sideways by its own width.
    """
    world, elevator = spawn_alone(sliding_door_elevator)

    def door_offsets() -> list[float]:
        """
        :return: Each door's sideways offset from the cabin's centre.
        """
        return [
            float(world.compute_forward_kinematics_np(elevator.root, door.root)[1, 3])
            for door in elevator.doors
        ]

    closed_offsets = door_offsets()
    elevator.open()
    opened_offsets = door_offsets()

    door_width = sliding_door_elevator.scale.y / 2
    assert [
        opened - closed for opened, closed in zip(opened_offsets, closed_offsets)
    ] == pytest.approx([-door_width, door_width])


def test_cabin_and_doors_take_their_colors(sliding_door_elevator):
    """
    The doors are coloured apart from the cabin.
    """
    _, elevator = spawn_alone(sliding_door_elevator)
    cabin_colors = {
        shape.color
        for shape in elevator.root.collision.shapes + elevator.root.visual.shapes
    }
    door_colors = {
        shape.color
        for door in elevator.doors
        for shape in door.root.collision.shapes + door.root.visual.shapes
    }
    assert cabin_colors == {sliding_door_elevator.cabin_color}
    assert door_colors == {sliding_door_elevator.door_color}


# %% drive


def test_cabin_travels_from_its_lowest_stop_up_by_its_travel_height():
    """
    The drive's range starts at the lowest stop and ends the travel height above it.
    """
    sliding_door_elevator = SlidingDoorElevator(travel_height=3.0)
    _, elevator = spawn_alone(sliding_door_elevator)
    limits = elevator.movable_joint.dof.limits
    assert (limits.lower.position, limits.upper.position) == (
        0.0,
        sliding_door_elevator.travel_height,
    )


def test_cabin_weighs_its_mass(sliding_door_elevator):
    """
    The cabin carries the mass a physical simulation lifts.
    """
    _, elevator = spawn_alone(sliding_door_elevator)
    assert elevator.root.inertial.mass == sliding_door_elevator.cabin_mass


def test_a_servo_drives_the_cabin_with_the_drive_gains(sliding_door_elevator):
    """
    One servo drives the cabin, with the drive's gains.
    """
    world, elevator = spawn_alone(sliding_door_elevator)

    [servo] = [
        actuator
        for actuator in world.actuators
        if elevator.movable_joint.raw_dof in actuator.dofs
    ]

    assert servo.gains is sliding_door_elevator.drive_servo


def test_a_servo_drives_each_door_with_the_door_gains(sliding_door_elevator):
    """
    Every door has a servo of its own, with the door gains.
    """
    world, elevator = spawn_alone(sliding_door_elevator)

    door_servos = [
        actuator
        for door in elevator.doors
        for actuator in world.actuators
        if door.movable_joint.raw_dof in actuator.dofs
    ]

    assert [servo.gains for servo in door_servos] == [
        sliding_door_elevator.door_servo
    ] * len(elevator.doors)
