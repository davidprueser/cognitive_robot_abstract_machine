"""
The contract of a native RoboKudo analysis engine: the perception pipeline it runs and
the cameras that pipeline reads.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.statechart.nodes import PerceptionPipeline

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

    from robokudo.io.camera_interface import CameraInterface

# %% Analysis engine contract


@dataclass(kw_only=True)
class StatechartEngine:
    """
    The entry pipeline and the cameras it and its nested pipelines may read.
    """

    pipeline: PerceptionPipeline
    """
    The root of one run, which may contain nested pipelines.
    """

    cameras: dict[str, CameraInterface]
    """
    Cameras exposed under the names used by pipelines.
    """


@dataclass(kw_only=True)
class StatechartAnalysisEngine(ABC):
    """
    An analysis engine loadable by the native RoboKudo command.
    """

    @abstractmethod
    def build(self, *, world: World) -> StatechartEngine:
        """
        Create fresh pipeline nodes and configure their camera interfaces.
        """
