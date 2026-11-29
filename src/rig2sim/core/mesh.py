"""MeshStatistics: the numbers intake takes from the skinned mesh of the VisualRig at rest."""

from pydantic import NonNegativeInt, PositiveInt

from rig2sim.core.stack import Frozen
from rig2sim.core.units import PositionM


class BoneDeformation(Frozen):
    """The vertices one bone deforms: those that carry a non-zero weight for it."""

    vertices: PositiveInt
    low: PositionM
    high: PositionM
    """Opposite corners of the box around those vertices."""


class MeshStatistics(Frozen):
    """Written to build/intake/mesh_statistics.json. Metres, Z-up."""

    meshes: PositiveInt
    """Mesh objects the armature deforms."""
    vertices: PositiveInt
    faces: PositiveInt
    triangles: PositiveInt
    materials: NonNegativeInt
    low: PositionM
    high: PositionM
    """Opposite corners of the box around every vertex."""
    unweighted_vertices: NonNegativeInt
    """Vertices no bone deforms."""
    deformation: dict[str, BoneDeformation]
    """By bone name. A bone that deforms no vertex is absent."""


class DominantVertices(Frozen):
    """Written to build/intake/vertices.json. Every vertex of the skinned mesh at rest, under
    the bone that carries its largest weight. Metres, Z-up."""

    by_bone: dict[str, tuple[PositionM, ...]]
