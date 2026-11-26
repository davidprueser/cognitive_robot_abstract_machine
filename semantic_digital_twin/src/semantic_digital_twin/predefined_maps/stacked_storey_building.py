"""
A building whose storeys are copies of one storey scene, stacked on top of each other,
with an elevator in a shaft behind the scene's elevator doorway.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace

import numpy as np
import trimesh

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.predefined_maps.sliding_door_elevator import (
    SlidingDoorElevator,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Elevator,
    FirstFloor,
    Floor,
    GroundFloor,
    Level,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import (
    Box,
    Color,
    Mesh,
    Scale,
    VolumetricBoundingBox,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body, Region

# %% storey scenes


class StoreyScene(ABC):
    """
    One storey of a building, described by a scene that can be turned into a world as
    often as the building has storeys.

    Every box is given in the scene's frame, whose z-axis points up.
    """

    @property
    @abstractmethod
    def shell(self) -> VolumetricBoundingBox:
        """
        The storey's outer extent: the floor's footprint, from the floor's underside to
        the top of the walls, where the storey above begins.
        """

    @property
    @abstractmethod
    def elevator_doorway(self) -> VolumetricBoundingBox:
        """
        The opening in an outer wall through which the elevator is entered, from the
        floor people walk on up to its lintel.
        """

    @abstractmethod
    def create_world(self, *, prefix: str) -> World:
        """
        :param prefix: The prefix of every name in the world.
        :return: A world holding the storey without anything closing the elevator
            doorway, its root at the scene's frame.
        """

    @abstractmethod
    def floor_body(self, *, world: World) -> Body:
        """
        :param world: A world :meth:`create_world` returned.
        :return: The body holding the geometry of the storey's floor and nothing else.
        """

    @abstractmethod
    def wall_body(self, *, world: World) -> Body:
        """
        :param world: A world :meth:`create_world` returned.
        :return: The body holding the geometry of the storey's walls and nothing else.
        """

    @property
    def storey_height(self) -> float:
        """
        The distance from one storey's floor to the floor of the storey above it.
        """
        return self.shell.height

    @property
    def walking_height(self) -> float:
        """
        The height of the floor people walk on.
        """
        return self.elevator_doorway.min_z

    @property
    def elevator_landing_direction(self) -> np.ndarray:
        """
        The horizontal unit vector across the doorway's wall that points out of the
        storey, towards where the elevator stands.
        """
        doorway, shell = self.elevator_doorway, self.shell
        axis = 0 if doorway.depth < doorway.width else 1
        doorway_center = doorway.center.to_np()[:2]
        shell_center = shell.center.to_np()[:2]
        direction = np.zeros(2)
        direction[axis] = np.sign(doorway_center[axis] - shell_center[axis])
        return direction


# %% built building


@dataclass(kw_only=True)
class SpawnedStoreyBuilding:
    """
    What spawning a :class:`StackedStoreyBuilding` added to a world.
    """

    levels: list[Level]
    """
    The level of each storey, from the ground floor up.
    """

    floors: list[Floor]
    """
    The floor of each storey, from the ground floor up.
    """

    elevator: Elevator
    """
    The elevator serving every level.
    """

    shaft: Body
    """
    The walls, pit and roof around the elevator's travel.
    """


# %% building


@dataclass(kw_only=True)
class StackedStoreyBuilding:
    """
    World-independent description of a building that stacks one copy of a storey scene
    per level, each a storey height above the one below, with an elevator standing in a
    shaft outside the storey's elevator doorway.
    """

    storey: StoreyScene
    """
    The scene every storey is a copy of.
    """

    level_types: list[type[Level]] = field(
        default_factory=lambda: [GroundFloor, FirstFloor]
    )
    """
    The level annotation of each storey, from the ground floor up.
    """

    elevator: SlidingDoorElevator = field(
        default_factory=lambda: SlidingDoorElevator(scale=Scale(2.0, 1.6, 2.25))
    )
    """
    The cabin; how far it travels follows from the storeys.
    """

    landing_gap: float = 0.05
    """
    The gap between the outer face of the doorway's wall and the cabin's front, which
    the cabin's doors slide in.
    """

    wall_collision_thickness: float = 0.02
    """
    The thickness a wall triangle's collision box gets across a direction the triangle
    lies flat in.
    """

    shaft_clearance: float = 0.1
    """
    The gap between the shaft's walls and the cabin with its doors open.
    """

    shaft_wall_thickness: float = 0.2
    """
    Thickness of the shaft's walls, pit and roof.
    """

    shaft_color: Color = field(
        default_factory=lambda: Color.from_rgba(0.85, 0.85, 0.85, 0.35)
    )
    """
    Color of the shaft, see-through so the cabin shows inside it.
    """

    @property
    def travel_height(self) -> float:
        """
        How far the cabin rises from the lowest storey to the highest.
        """
        return self.storey.storey_height * (len(self.level_types) - 1)

    def spawn(self, *, world: World, name: str) -> SpawnedStoreyBuilding:
        """
        Add every storey with its level and floor annotation, the elevator shaft and the
        elevator to ``world``, with the lowest storey at the root's frame.

        :param world: The world the building is added to.
        :param name: Prefix for the names of every entity the building creates.
        :return: What was added.
        """
        levels, floors = [], []
        for index, level_type in enumerate(self.level_types):
            storey_name = f"{name}_{level_type.__name__}"
            world_T_storey = HomogeneousTransformationMatrix.from_xyz_rpy(
                z=index * self.storey.storey_height, reference_frame=world.root
            )
            floors.append(
                self._merge_storey(
                    world=world, name=storey_name, world_T_storey=world_T_storey
                )
            )
            levels.append(
                self._spawn_level(
                    world=world,
                    name=storey_name,
                    level_type=level_type,
                    world_T_storey=world_T_storey,
                )
            )
        world_T_cabin = self._world_T_cabin_at_lowest_stop(world=world)
        shaft = self._spawn_shaft(
            world=world, name=f"{name}_elevator_shaft", world_T_cabin=world_T_cabin
        )
        elevator = replace(self.elevator, travel_height=self.travel_height).spawn(
            world=world, name=f"{name}_elevator", parent_T_self=world_T_cabin
        )
        return SpawnedStoreyBuilding(
            levels=levels, floors=floors, elevator=elevator, shaft=shaft
        )

    def create_world(
        self, *, root_name: str = "map", name: str = "building"
    ) -> tuple[World, SpawnedStoreyBuilding]:
        """
        :param root_name: Name of the world's root body, the frame the building is in.
        :param name: Prefix for the names of every entity the building creates.
        :return: A world holding nothing but this building, and what it holds.
        """
        world = World.create_with_root_body(root_name)
        return world, self.spawn(world=world, name=name)

    # %% storeys

    def _merge_storey(
        self,
        *,
        world: World,
        name: str,
        world_T_storey: HomogeneousTransformationMatrix,
    ) -> Floor:
        """
        Add one copy of the storey scene at ``world_T_storey``, its floor annotated and
        colliding as one slab up to the walking height, and its walls colliding as
        :meth:`_wall_triangle_boxes`.

        :return: The storey's floor annotation.
        """
        storey_world = self.storey.create_world(prefix=name)
        floor_body = self.storey.floor_body(world=storey_world)
        wall_body = self.storey.wall_body(world=storey_world)
        shell = self.storey.shell
        slab = VolumetricBoundingBox(
            shell.min_x,
            shell.min_y,
            shell.min_z,
            shell.max_x,
            shell.max_y,
            self.storey.walking_height,
            origin=HomogeneousTransformationMatrix(),
        )
        floor_T_slab = floor_body.global_transform.inverse().to_np() @ (
            HomogeneousTransformationMatrix.from_point_rotation_matrix(
                slab.center
            ).to_np()
        )
        storey_root = storey_world.root
        with world.modify_world():
            world.merge_world(
                storey_world,
                root_connection=FixedConnection(
                    parent=world.root,
                    child=storey_root,
                    parent_T_connection_expression=world_T_storey,
                ),
            )
        floor_body = world.get_kinematic_structure_entity_by_name(floor_body.name)
        wall_body = world.get_kinematic_structure_entity_by_name(wall_body.name)
        with world.modify_world():
            wall_body.collision = self._wall_triangle_boxes(walls=wall_body)
            floor_body.collision = ShapeCollection(
                [
                    Box(
                        origin=HomogeneousTransformationMatrix(
                            floor_T_slab, reference_frame=floor_body
                        ),
                        scale=slab.scale,
                    )
                ],
                reference_frame=floor_body,
            )
            floor = Floor(root=floor_body)
            world.add_semantic_annotation(floor)
        return floor

    def _wall_triangle_boxes(self, *, walls: Body) -> ShapeCollection:
        """
        :param walls: The body holding the storey's walls.
        :return: One box around each triangle of the walls' meshes, at least
            :attr:`wall_collision_thickness` thick, and their other shapes as they are.
            The box around a whole wall face spans the openings cut into it; the boxes
            around its triangles leave them free.
        """
        shapes = []
        for shape in walls.collision.shapes:
            if not isinstance(shape, Mesh):
                shapes.append(shape)
                continue
            corners = trimesh.transform_points(
                shape.mesh.triangles.reshape(-1, 3), shape.origin.to_np()
            ).reshape(-1, 3, 3)
            lower, upper = corners.min(axis=1), corners.max(axis=1)
            extents = np.maximum(upper - lower, self.wall_collision_thickness)
            centers_and_extents = np.unique(
                np.round(np.hstack([(lower + upper) / 2, extents]), 6), axis=0
            )
            shapes.extend(
                Box(
                    origin=HomogeneousTransformationMatrix.from_xyz_rpy(
                        *center, reference_frame=walls
                    ),
                    scale=Scale(*extent),
                )
                for center, extent in zip(
                    centers_and_extents[:, :3], centers_and_extents[:, 3:]
                )
            )
        return ShapeCollection(shapes, reference_frame=walls)

    def _spawn_level(
        self,
        *,
        world: World,
        name: str,
        level_type: type[Level],
        world_T_storey: HomogeneousTransformationMatrix,
    ) -> Level:
        """
        Spawn the level of one storey: a region over the storey and the elevator landing
        outside it, from the walking height up one storey height.

        :return: The level annotation.
        """
        footprint = self._footprint()
        walking_height = self.storey.walking_height
        storey_height = self.storey.storey_height
        region = Region(
            name=PrefixedName(name),
            area=ShapeCollection(
                [Box(scale=Scale(footprint.depth, footprint.width, storey_height))]
            ),
        )
        storey_T_region = HomogeneousTransformationMatrix.from_xyz_rpy(
            float(footprint.center.x),
            float(footprint.center.y),
            walking_height + storey_height / 2,
        )
        with world.modify_world():
            world.add_connection(
                FixedConnection(
                    parent=world.root,
                    child=region,
                    parent_T_connection_expression=HomogeneousTransformationMatrix(
                        world_T_storey.to_np() @ storey_T_region.to_np(),
                        reference_frame=world.root,
                    ),
                )
            )
            level = level_type(root=region)
            world.add_semantic_annotation(level)
        return level

    def _footprint(self) -> VolumetricBoundingBox:
        """
        :return: The smallest box around the storey's shell and the elevator shaft,
            in the frame of the lowest storey.
        """
        shell = self.storey.shell
        cabin = self._storey_T_cabin_at_lowest_stop().to_np()
        corners = np.array(
            [
                (cabin @ np.array([*corner.to_np()[:3], 1.0]))[:2]
                for wall in self._shaft_walls()
                for corner in wall.get_points()
            ]
        )
        return VolumetricBoundingBox(
            min(shell.min_x, corners[:, 0].min()),
            min(shell.min_y, corners[:, 1].min()),
            shell.min_z,
            max(shell.max_x, corners[:, 0].max()),
            max(shell.max_y, corners[:, 1].max()),
            shell.max_z,
            origin=HomogeneousTransformationMatrix(),
        )

    # %% elevator

    def _storey_T_cabin_at_lowest_stop(self) -> HomogeneousTransformationMatrix:
        """
        :return: Placement of the cabin's centre in the lowest storey's frame while it
            stands at the lowest stop: behind the doorway, its floor level with the
            walking height and its opening facing into the storey.
        """
        doorway = self.storey.elevator_doorway
        direction = self.storey.elevator_landing_direction
        doorway_center = doorway.center.to_np()[:2]
        across = np.abs(direction)
        outer_face = doorway_center + direction * (
            across @ np.array([doorway.depth, doorway.width]) / 2
        )
        cabin_center = outer_face + direction * (
            self.landing_gap + self.elevator.scale.x / 2
        )
        return HomogeneousTransformationMatrix.from_xyz_rpy(
            float(cabin_center[0]),
            float(cabin_center[1]),
            self.storey.walking_height
            + self.elevator.scale.z / 2
            - self.elevator.floor_thickness,
            yaw=float(np.arctan2(direction[1], direction[0])),
        )

    def _world_T_cabin_at_lowest_stop(
        self, *, world: World
    ) -> HomogeneousTransformationMatrix:
        """
        :return: :meth:`_storey_T_cabin_at_lowest_stop` in ``world``'s root frame,
            where the lowest storey stands.
        """
        return HomogeneousTransformationMatrix(
            self._storey_T_cabin_at_lowest_stop().to_np(), reference_frame=world.root
        )

    # %% shaft

    def _shaft_interior(self) -> VolumetricBoundingBox:
        """
        :return: The space inside the shaft, in the frame of the cabin at its lowest
            stop: from the storeys' wall to behind the cabin, as wide as the cabin with
            its doors open, from the lowest storey's underside to the top storey's top,
            with :attr:`shaft_clearance` to spare.
        """
        cabin = self.elevator.scale
        cabin_height = float(self._storey_T_cabin_at_lowest_stop().z)
        half_width = cabin.y + self.shaft_clearance
        return VolumetricBoundingBox(
            -cabin.x / 2 - self.landing_gap,
            -half_width,
            self.storey.shell.min_z - cabin_height,
            cabin.x / 2 + self.shaft_clearance,
            half_width,
            self.storey.shell.max_z + self.travel_height - cabin_height,
            origin=HomogeneousTransformationMatrix(),
        )

    def _shaft_walls(self) -> list[VolumetricBoundingBox]:
        """
        :return: The shaft's back wall, side walls, pit and roof around
            :meth:`_shaft_interior`, open towards the storeys' wall, in the same frame.
        """
        inside = self._shaft_interior()
        thickness = self.shaft_wall_thickness
        origin = HomogeneousTransformationMatrix()
        back_wall = VolumetricBoundingBox(
            inside.max_x,
            inside.min_y - thickness,
            inside.min_z - thickness,
            inside.max_x + thickness,
            inside.max_y + thickness,
            inside.max_z + thickness,
            origin=origin,
        )
        side_walls = [
            VolumetricBoundingBox(
                inside.min_x,
                low,
                inside.min_z - thickness,
                inside.max_x,
                low + thickness,
                inside.max_z + thickness,
                origin=origin,
            )
            for low in (inside.min_y - thickness, inside.max_y)
        ]
        pit_and_roof = [
            VolumetricBoundingBox(
                inside.min_x,
                inside.min_y,
                low,
                inside.max_x,
                inside.max_y,
                low + thickness,
                origin=origin,
            )
            for low in (inside.min_z - thickness, inside.max_z)
        ]
        return [back_wall, *side_walls, *pit_and_roof]

    def _spawn_shaft(
        self,
        *,
        world: World,
        name: str,
        world_T_cabin: HomogeneousTransformationMatrix,
    ) -> Body:
        """
        Spawn the shaft :meth:`_shaft_walls` describes.

        :param world_T_cabin: Placement of the cabin at its lowest stop.
        :return: The shaft body, in the frame of the cabin at its lowest stop.
        """
        shaft = Body(name=PrefixedName(name))
        shapes = ShapeCollection(
            [
                Box(
                    origin=HomogeneousTransformationMatrix.from_point_rotation_matrix(
                        wall.center, reference_frame=shaft
                    ),
                    scale=wall.scale,
                    color=self.shaft_color,
                )
                for wall in self._shaft_walls()
            ],
            reference_frame=shaft,
        )
        shaft.visual = shapes
        shaft.collision = shapes
        with world.modify_world():
            world.add_connection(
                FixedConnection(
                    parent=world.root,
                    child=shaft,
                    parent_T_connection_expression=world_T_cabin,
                )
            )
        return shaft
