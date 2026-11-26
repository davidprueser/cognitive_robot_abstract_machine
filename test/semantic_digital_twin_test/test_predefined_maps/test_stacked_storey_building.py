"""
Tests of :class:`StackedStoreyBuilding`, copies of one storey scene stacked into a
building with an elevator behind the scene's elevator doorway.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from .storey_stage import (
    PXR_AVAILABLE,
    StoreyLayout,
    StoreyPrimPath,
    build_storey_stage,
    storey_layout,
)
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Point2
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.predefined_maps.stacked_storey_building import (
    SpawnedStoreyBuilding,
    StackedStoreyBuilding,
)
from semantic_digital_twin.reasoning.predicates import InsideOf
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Elevator,
    Floor,
    Level,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

pytestmark = pytest.mark.skipif(not PXR_AVAILABLE, reason="usd-core is not installed")

if PXR_AVAILABLE:
    from semantic_digital_twin.adapters.usd.storey_scene import USDStoreyScene

# %% fixtures


@dataclass(kw_only=True)
class SpawnedBuilding:
    """
    A building spawned from the storey stage, with what the tests read off it.
    """

    building: StackedStoreyBuilding
    """
    The building that was spawned.
    """

    layout: StoreyLayout
    """
    The boxes the storey stage was built from.
    """

    world: World
    """
    The world the building was spawned into.
    """

    spawned: SpawnedStoreyBuilding
    """
    What the spawn added to :attr:`world`.
    """

    @property
    def levels(self) -> list[Level]:
        """
        The levels of the storeys, from the ground floor up.
        """
        return self.spawned.levels

    @property
    def elevator(self) -> Elevator:
        """
        The building's elevator.
        """
        return self.spawned.elevator

    def bodies_named(self, *, prim_path: StoreyPrimPath) -> list[Body]:
        """
        :return: The bodies parsed from ``prim_path``, one per storey holding it.
        """
        name = prim_path.removeprefix(f"{StoreyPrimPath.ROOT}/")
        return [body for body in self.world.bodies if body.name.name == name]

    def storey_height(self) -> float:
        """
        :return: The height of the storey stage's shell, from the floor slab's
            underside to the top of the walls.
        """
        return self.layout.ceiling.max_z - self.layout.floor_slab.min_z


@pytest.fixture()
def spawned_building() -> SpawnedBuilding:
    """
    :return: Two copies of the storey stage stacked into a building.
    """
    layout = storey_layout()
    building = StackedStoreyBuilding(
        storey=USDStoreyScene(
            stage=build_storey_stage(layout),
            floor_prim_path=StoreyPrimPath.FLOOR,
            wall_prim_path=StoreyPrimPath.WALL,
            elevator_door_prim_path=StoreyPrimPath.ELEVATOR_DOOR,
        )
    )
    world = World.create_with_root_body("map")
    spawned = building.spawn(world=world, name="lab")
    return SpawnedBuilding(
        building=building, layout=layout, world=world, spawned=spawned
    )


def floor_height(level: Level) -> float:
    """
    :return: The height the level's floor plane stands at in the world.
    """
    return float(level.floor_plane[0].z)


# %% storeys


def test_each_level_stands_one_storey_height_above_the_one_below(spawned_building):
    """
    The ground floor stands at the scene's floor, the first floor a shell height above.
    """
    heights = [floor_height(level) for level in spawned_building.levels]
    storey_height = spawned_building.storey_height()
    walking_height = spawned_building.layout.floor_slab.max_z
    assert [type(level) for level in spawned_building.levels] == (
        spawned_building.building.level_types
    )
    assert heights == pytest.approx(
        [walking_height + index * storey_height for index in range(len(heights))]
    )


def test_every_storey_holds_the_scene_raised_by_the_storey_height(spawned_building):
    """
    Each storey holds its own desk, one storey height above the desk below.
    """
    desk_heights = sorted(
        float(desk.global_transform.z)
        for desk in spawned_building.bodies_named(prim_path=StoreyPrimPath.DESK)
    )
    storey_height = spawned_building.storey_height()
    assert desk_heights == pytest.approx([0.0, storey_height])


def test_no_storey_keeps_the_elevator_door_that_closes_the_doorway(spawned_building):
    """
    The cabin's doors close the doorway instead of the scene's static door.
    """
    assert spawned_building.bodies_named(prim_path=StoreyPrimPath.ELEVATOR_DOOR) == []


# %% floors


def test_each_storey_floor_collides_as_one_slab_up_to_its_walking_height(
    spawned_building,
):
    """
    A floor's skirting is visual only: it collides as one slab whose top is the floor.
    """
    floors = spawned_building.spawned.floors
    slab = spawned_building.layout.floor_slab
    expected_tops = [floor_height(level) for level in spawned_building.levels]

    slab_extents = []
    for floor in floors:
        [shape] = floor.root.collision.shapes
        extent = (
            ShapeCollection([shape], reference_frame=floor.root)
            .as_bounding_box_collection_in_frame(spawned_building.world.root)
            .bounding_box()
        )
        slab_extents.append(
            (extent.min_x, extent.min_y, extent.max_x, extent.max_y, extent.max_z)
        )

    assert isinstance(shape, Box)
    assert slab_extents == [
        pytest.approx((slab.min_x, slab.min_y, slab.max_x, slab.max_y, top))
        for top in expected_tops
    ]
    assert [len(floor.root.visual.shapes) for floor in floors] == [2, 2]


def test_each_storey_floor_is_annotated_in_the_world_it_was_spawned_into(
    spawned_building,
):
    """
    The floors handed back are the world's floor annotations, from the ground floor up,
    so their free space can be built.
    """
    world = spawned_building.world
    world_floors = world.get_semantic_annotations_by_type(Floor)
    assert [floor._world for floor in spawned_building.spawned.floors] == [world] * 2
    assert {id(floor) for floor in spawned_building.spawned.floors} == {
        id(floor) for floor in world_floors
    }


def test_the_free_space_on_each_floor_reaches_into_the_elevator_doorway(
    spawned_building,
):
    """
    A wall face with the doorway cut out of it leaves the doorway free, so a robot can
    plan its way to and from the elevator; the wall beside the doorway stays blocked.
    """
    door = spawned_building.layout.elevator_door
    root = spawned_building.world.root
    robot_radius = 0.1
    just_inside = door.max_x + robot_radius / 2
    at_the_doorway = Point2(
        just_inside, (door.min_y + door.max_y) / 2, reference_frame=root
    )
    beside_the_doorway = Point2(just_inside, door.min_y - 1.0, reference_frame=root)
    answers = []
    for floor in spawned_building.spawned.floors:
        free_space = floor.planar_free_space(
            max_height=1.5, bloat_obstacles=robot_radius
        )
        answers.append(
            (
                free_space.is_free(point=at_the_doorway),
                free_space.is_free(point=beside_the_doorway),
            )
        )
    assert answers == [(True, False)] * len(spawned_building.levels)


# %% elevator


def test_the_cabin_stops_level_with_each_floor(spawned_building):
    """
    At each level's stop, a robot steps from the floor onto the cabin floor without a
    step.
    """
    elevator = spawned_building.elevator
    cabin_floor_heights = []
    for level in spawned_building.levels:
        elevator.drive_to_floor(level)
        cabin_floor_heights.append(
            float(elevator.root.global_transform.z)
            - spawned_building.building.elevator.scale.z / 2
            + spawned_building.building.elevator.floor_thickness
        )
    assert cabin_floor_heights == pytest.approx(
        [floor_height(level) for level in spawned_building.levels]
    )


def test_the_cabin_travels_from_the_lowest_to_the_highest_level(spawned_building):
    """
    The drive's range ends at the top level.
    """
    levels = spawned_building.levels
    limits = spawned_building.elevator.movable_joint.dof.limits
    assert limits.upper.position == pytest.approx(
        floor_height(levels[-1]) - floor_height(levels[0])
    )


def test_the_cabin_opens_into_the_storey_through_the_doorway(spawned_building):
    """
    The cabin stands behind the doorway, outside the storey, its opening facing in.
    """
    elevator = spawned_building.elevator
    door = spawned_building.layout.elevator_door
    cabin_depth = spawned_building.building.elevator.scale.x
    cabin_position = elevator.root.global_transform.to_np()[:3, 3]
    hole_direction = (
        spawned_building.world.transform(
            elevator.hole_direction, spawned_building.world.root
        )
        .to_np()
        .flatten()[:3]
    )

    assert hole_direction == pytest.approx([1.0, 0.0, 0.0])
    assert cabin_position[:2] == pytest.approx(
        [
            door.min_x - spawned_building.building.landing_gap - cabin_depth / 2,
            (door.min_y + door.max_y) / 2,
        ]
    )


def test_each_level_holds_a_robot_riding_the_cabin_at_its_stop(spawned_building):
    """
    A robot in the cabin is on the level the cabin stands at.
    """
    world = spawned_building.world
    elevator = spawned_building.elevator
    with world.modify_world():
        rider = Body(name=PrefixedName("rider"))
        rider.collision = ShapeCollection(
            [Box(scale=Scale(0.5, 0.5, 1.0))], reference_frame=rider
        )
        world.add_connection(
            FixedConnection(
                parent=elevator.root,
                child=rider,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=0.0
                ),
            )
        )

    ratios = []
    for level in spawned_building.levels:
        elevator.drive_to_floor(level)
        ratios.append(
            InsideOf(body=rider, other=level.root).compute_containment_ratio()
        )
    assert ratios == [1.0] * len(spawned_building.levels)


def test_the_shaft_leaves_room_for_the_cabin_and_its_open_doors(spawned_building):
    """
    No shaft wall reaches into the cabin or its open doors, at any stop.
    """
    world = spawned_building.world
    elevator = spawned_building.elevator
    elevator.open()
    shaft_walls = (
        spawned_building.spawned.shaft.collision.as_bounding_box_collection_in_frame(
            world.root
        )
    )

    overlaps = []
    for level in spawned_building.levels:
        elevator.drive_to_floor(level)
        for moving_body in [elevator.root, *[door.root for door in elevator.doors]]:
            moving = moving_body.collision.as_bounding_box_collection_in_frame(
                world.root
            ).bounding_box()
            overlaps.extend(
                wall
                for wall in shaft_walls
                if np.all(
                    np.minimum(
                        [wall.max_x, wall.max_y, wall.max_z],
                        [moving.max_x, moving.max_y, moving.max_z],
                    )
                    - np.maximum(
                        [wall.min_x, wall.min_y, wall.min_z],
                        [moving.min_x, moving.min_y, moving.min_z],
                    )
                    > 1e-9
                )
            )
    assert overlaps == []
