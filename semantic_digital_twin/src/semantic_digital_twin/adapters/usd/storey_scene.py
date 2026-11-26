"""
One storey of a building read from a USD scene, as :class:`StackedStoreyBuilding` stacks
it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.adapters.usd.parser import (
    Kind,
    Sdf,
    Usd,
    USDComponentParser,
    UsdGeom,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.predefined_maps.stacked_storey_building import (
    StoreyScene,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.world_entity import Body

# %% storey scene


@dataclass(kw_only=True)
class USDStoreyScene(StoreyScene):
    """
    A storey read from a USD stage that :class:`USDComponentParser` turns into a world.

    On creation it hides the elevator door and makes the floor and the walls a component
    each, in the stage's session layer, so every world parsed from the stage shows these
    changes.
    """

    stage: Usd.Stage
    """
    The stage of the storey.
    """

    floor_prim_path: str
    """
    The prim holding the floor's geometry, outside every component.
    """

    wall_prim_path: str
    """
    The prim holding the walls' geometry, outside every component, whose top is the top
    of the storey.
    """

    elevator_door_prim_path: str
    """
    The component that closes the elevator doorway, which the elevator's doors replace.
    """

    _shell: VolumetricBoundingBox = field(init=False)
    """
    The value of :attr:`shell`, measured before the stage is changed.
    """

    _elevator_doorway: VolumetricBoundingBox = field(init=False)
    """
    The value of :attr:`elevator_doorway`, measured before the door is hidden.
    """

    def __post_init__(self) -> None:
        """
        Measures the storey, then hides the elevator door and makes the floor and the
        walls a component each in the stage's session layer.
        """
        floor = self._aligned_extent(prim_path=self.floor_prim_path)
        walls = self._aligned_extent(prim_path=self.wall_prim_path)
        self._shell = VolumetricBoundingBox(
            floor.min_x,
            floor.min_y,
            floor.min_z,
            floor.max_x,
            floor.max_y,
            walls.max_z,
            origin=HomogeneousTransformationMatrix(),
        )
        self._elevator_doorway = self._aligned_extent(
            prim_path=self.elevator_door_prim_path
        )
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.stage.GetPrimAtPath(self.elevator_door_prim_path).SetActive(False)
        for prim_path in (self.floor_prim_path, self.wall_prim_path):
            Usd.ModelAPI(self.stage.GetPrimAtPath(prim_path)).SetKind(
                Kind.Tokens.component
            )

    @classmethod
    def from_file(
        cls,
        *,
        file_path: str,
        floor_prim_path: str,
        wall_prim_path: str,
        elevator_door_prim_path: str,
    ) -> USDStoreyScene:
        """
        :param file_path: The USD stage file of the storey.
        :return: The storey of the stage the file holds; the other parameters are the
            fields of the same name.
        """
        return cls(
            stage=Usd.Stage.Open(file_path),
            floor_prim_path=floor_prim_path,
            wall_prim_path=wall_prim_path,
            elevator_door_prim_path=elevator_door_prim_path,
        )

    @property
    def shell(self) -> VolumetricBoundingBox:
        return self._shell

    @property
    def elevator_doorway(self) -> VolumetricBoundingBox:
        return self._elevator_doorway

    def create_world(self, *, prefix: str) -> World:
        return USDComponentParser(stage=self.stage, prefix=prefix).create_world()

    def floor_body(self, *, world: World) -> Body:
        return self._body_parsed_from(prim_path=self.floor_prim_path, world=world)

    def wall_body(self, *, world: World) -> Body:
        return self._body_parsed_from(prim_path=self.wall_prim_path, world=world)

    def _body_parsed_from(self, *, prim_path: str, world: World) -> Body:
        """
        :param prim_path: A component of the stage.
        :param world: A world :meth:`create_world` returned.
        :return: The body the component was parsed into.
        """
        scene_root = self.stage.GetDefaultPrim().GetPath()
        name = Sdf.Path(prim_path).MakeRelativePath(scene_root)
        return world.get_kinematic_structure_entity_by_name(
            PrefixedName(str(name), prefix=world.root.name.prefix)
        )

    def _aligned_extent(self, *, prim_path: str) -> VolumetricBoundingBox:
        """
        :return: The world-aligned box around everything the prim renders.
        """
        bounds = (
            UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
            )
            .ComputeWorldBound(self.stage.GetPrimAtPath(prim_path))
            .ComputeAlignedRange()
        )
        return VolumetricBoundingBox(
            *bounds.GetMin(), *bounds.GetMax(), origin=HomogeneousTransformationMatrix()
        )
