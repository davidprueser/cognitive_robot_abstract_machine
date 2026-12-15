"""
Executor extensions that show what a perception statechart does while it runs.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from cramph.executor import TickingExecutorExtension
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.nodes import AnnotatorNode, PerceptionPipeline
from robokudo.statechart.visualization import PerceptionVisualizationContext

if TYPE_CHECKING:
    from cramph.context import StatechartContext
    from cramph.executor import Executor, StatechartExecutor
    from cramph.visualization import WorldVisualization

    from robokudo.vis.statechart_viewers import StatechartViewers

# %% Annotator visualization


@dataclass(kw_only=True)
class VisualizationExecutorExtension(TickingExecutorExtension):
    """
    Connects the viewers to a running perception chart.

    Registration at compile time lets windows open before the first frame arrives. The
    extension delivers input before each tick, and after it settles publishes requested
    redraws and lets :attr:`viewers` show them.
    """

    visualization: PerceptionVisualizationContext
    """
    The context shared by the executor's context, the annotators and the viewers.
    """

    viewers: StatechartViewers | None = None
    """
    The desktop and ROS image viewers showing :attr:`visualization`, or ``None`` to
    publish without showing.
    """

    def extend_context(self, *, context: StatechartContext) -> None:
        """
        Gives `context` :attr:`visualization`.

        :raises DuplicateContextExtensionError: If `context` already holds a
            :class:`.PerceptionVisualizationContext`.
        """
        context.add_extension(extension=self.visualization)

    def after_compile(self, *, executor: Executor) -> None:
        """
        Register compiled output targets after
        :meth:`~cramph.executor.ExecutorExtension.after_compile`.
        """
        self.visualization.sync_pipelines(
            pipelines=executor.statechart.get_nodes_by_type(
                node_type=PerceptionPipeline
            ),
            annotators=executor.statechart.get_nodes_by_type(node_type=AnnotatorNode),
        )

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Deliver queued input at
        :meth:`~cramph.executor.TickingExecutorExtension.before_tick`.
        """
        self.visualization.deliver_inputs()

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Publish pending redraws and show them in :attr:`viewers` at
        :meth:`~cramph.executor.TickingExecutorExtension.after_tick`.
        """
        self.visualization.publish_pending()
        if self.viewers is not None:
            self.viewers.pump()


# %% World visualization


@dataclass(kw_only=True)
class LocalWorldVisualization(TickingExecutorExtension):
    """
    Shows the world of the executor, which may start without a root, from the first tick
    after which it has one until the run ends.
    """

    world_visualization: WorldVisualization
    """
    The view of the world, which shows a world only once it has a root.
    """

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Start :attr:`world_visualization` at
        :meth:`~cramph.executor.TickingExecutorExtension.after_tick` once the world has
        a root.
        """
        world = executor.context.world
        if world.root is not None:
            self.world_visualization.start(world=world)

    def after_run(self, *, executor: Executor) -> None:
        """
        Stop :attr:`world_visualization` at
        :meth:`~cramph.executor.ExecutorExtension.after_run`.
        """
        self.world_visualization.stop()
