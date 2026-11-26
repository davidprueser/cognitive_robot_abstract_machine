"""
An in-memory USD stage laid out like one storey of an architectural export: a floor,
walls with an elevator doorway, a ceiling, the elevator door in the doorway and a desk.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix

try:
    from pxr import Gf, Kind, Usd, UsdGeom

    PXR_AVAILABLE = True
except ImportError:
    PXR_AVAILABLE = False

# %% prim paths


class StoreyPrimPath(StrEnum):
    """
    The prims of the storey stage the tests refer to.
    """

    ROOT = "/Root"
    FLOOR = "/Root/Meshes/Base/Floor"
    WALL = "/Root/Meshes/Base/Wall"
    CEILING = "/Root/Meshes/Base/Ceiling"
    ELEVATOR_DOOR = "/Root/Meshes/Assets/Elevatordoor/Actor_0000"
    DESK = "/Root/Meshes/Assets/Desk/Actor_0000"


# %% layout


@dataclass(kw_only=True)
class StoreyLayout:
    """
    The boxes the storey stage is built from, in the stage's frame.
    """

    floor_slab: VolumetricBoundingBox
    """
    The floor slab, whose top is the floor people walk on.
    """

    skirting: VolumetricBoundingBox
    """
    A skirting strip on the floor along the north edge.
    """

    elevator_door: VolumetricBoundingBox
    """
    The elevator door filling the doorway in the west wall.
    """

    west_walls: list[VolumetricBoundingBox]
    """
    The west wall beside and above the doorway.
    """

    west_wall_face: list[VolumetricBoundingBox]
    """
    The rectangles of the west wall's inner face around the doorway, flat across x,
    which the stage holds as one mesh with the doorway cut out.
    """

    ceiling: VolumetricBoundingBox
    """
    The ceiling, whose top is the top of the walls.
    """

    desk: VolumetricBoundingBox
    """
    A desk standing on the floor.
    """


def box(
    minimum: tuple[float, float, float], maximum: tuple[float, float, float]
) -> VolumetricBoundingBox:
    """
    :return: The box between two corners, in the stage's frame.
    """
    return VolumetricBoundingBox(
        *minimum, *maximum, origin=HomogeneousTransformationMatrix()
    )


def storey_layout() -> StoreyLayout:
    """
    :return: A 10 m by 8 m storey whose walls stand 2.6 m above the slab's underside at
        0.1 m below the floor, with a 1.5 m wide, 2.1 m high doorway in the west wall.
    """
    return StoreyLayout(
        floor_slab=box((-5.0, -4.0, -0.1), (5.0, 4.0, 0.0)),
        skirting=box((-4.8, 3.9, 0.0), (5.0, 4.0, 0.08)),
        elevator_door=box((-5.0, -0.75, 0.0), (-4.8, 0.75, 2.1)),
        west_walls=[
            box((-5.0, -4.0, 0.0), (-4.8, -0.75, 2.6)),
            box((-5.0, 0.75, 0.0), (-4.8, 4.0, 2.6)),
            box((-5.0, -0.75, 2.1), (-4.8, 0.75, 2.6)),
        ],
        west_wall_face=[
            box((-4.8, -4.0, 0.0), (-4.8, -0.75, 2.6)),
            box((-4.8, 0.75, 0.0), (-4.8, 4.0, 2.6)),
            box((-4.8, -0.75, 2.1), (-4.8, 0.75, 2.6)),
        ],
        ceiling=box((-4.8, -4.0, 2.4), (5.0, 4.0, 2.6)),
        desk=box((1.0, 1.0, 0.0), (2.0, 2.0, 0.75)),
    )


# %% stage


def _define_box(stage: Usd.Stage, path: str, extent: VolumetricBoundingBox) -> None:
    """
    Define a unit cube at ``path``, translated and scaled to fill ``extent``.
    """
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    center = extent.center
    cube.AddTranslateOp().Set(
        Gf.Vec3d(float(center.x), float(center.y), float(center.z))
    )
    cube.AddScaleOp().Set(Gf.Vec3f(extent.depth, extent.width, extent.height))


def _define_wall_face(
    stage: Usd.Stage, path: str, rectangles: list[VolumetricBoundingBox]
) -> None:
    """
    Define one mesh at ``path`` of the rectangles, each flat across x and split into two
    triangles.
    """
    points, indices = [], []
    for rectangle in rectangles:
        first = len(points)
        x = rectangle.min_x
        points += [
            (x, rectangle.min_y, rectangle.min_z),
            (x, rectangle.max_y, rectangle.min_z),
            (x, rectangle.max_y, rectangle.max_z),
            (x, rectangle.min_y, rectangle.max_z),
        ]
        indices += [first, first + 1, first + 2, first, first + 2, first + 3]
    face = UsdGeom.Mesh.Define(stage, path)
    face.CreatePointsAttr(points)
    face.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
    face.CreateFaceVertexIndicesAttr(indices)


def _define_component(stage: Usd.Stage, path: str) -> None:
    """
    Define an unposed transform of kind ``component`` at ``path``.
    """
    component = UsdGeom.Xform.Define(stage, path).GetPrim()
    Usd.ModelAPI(component).SetKind(Kind.Tokens.component)


def build_storey_stage(layout: StoreyLayout) -> Usd.Stage:
    """
    :param layout: The boxes to build the stage from.
    :return: An in-memory stage whose default prim holds ``layout``'s floor, walls and
        ceiling outside every component, and the elevator door and the desk as one
        component each.
    """
    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, StoreyPrimPath.ROOT).GetPrim())
    _define_box(stage, f"{StoreyPrimPath.FLOOR}/slab", layout.floor_slab)
    _define_box(stage, f"{StoreyPrimPath.FLOOR}/skirting", layout.skirting)
    for index, wall in enumerate(layout.west_walls):
        _define_box(stage, f"{StoreyPrimPath.WALL}/west_{index}", wall)
    _define_wall_face(stage, f"{StoreyPrimPath.WALL}/west_face", layout.west_wall_face)
    _define_box(stage, f"{StoreyPrimPath.CEILING}/panel", layout.ceiling)
    for path, extent in [
        (StoreyPrimPath.ELEVATOR_DOOR, layout.elevator_door),
        (StoreyPrimPath.DESK, layout.desk),
    ]:
        _define_component(stage, path)
        _define_box(stage, f"{path}/body", extent)
    return stage
