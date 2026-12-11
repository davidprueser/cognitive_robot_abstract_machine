"""
The executor that ticks a RoboKudo perception statechart.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field
from threading import Event

from cramph.executor import StatechartExecutor
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.perception_context import PerceptionContext

if TYPE_CHECKING:
    from cramph.context import ContextExtension

    from robokudo.io.camera_interface import CameraInterface

# %% Perception executor


@dataclass(kw_only=True)
class PerceptionExecutor(StatechartExecutor):
    """
    Ticks a perception statechart whose pipelines read :attr:`cameras` until the
    statechart ends or :attr:`stop_requested` is set.
    """

    cameras: dict[str, CameraInterface]
    """
    The interface of every camera the pipelines can read, under the camera's name.

    They outlive every statechart this executor runs.
    """

    stop_requested: Event = field(default_factory=Event)
    """
    Set from any thread to make :meth:`execute` return after the tick that is running.
    """

    def default_context_extensions(self) -> list[ContextExtension]:
        """
        Differs from
        :meth:`~cramph.executor.StatechartExecutor.default_context_extensions` in
        returning a :class:`.PerceptionContext` holding :attr:`cameras`.
        """
        return [PerceptionContext(camera_interfaces=self.cameras)]

    def execute(self) -> None:
        """
        Differs from :meth:`~cramph.executor.StatechartExecutor.execute` in ticking
        without a tick limit, and in also returning once :attr:`stop_requested` is set.
        """
        try:
            while not (self.statechart.is_ended() or self.stop_requested.is_set()):
                self.tick()
                self.pacer.sleep()
        finally:
            self.finish_run()
