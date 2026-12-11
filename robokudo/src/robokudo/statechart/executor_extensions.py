"""
Executor extensions that show what a perception statechart does while it runs.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from cramph.executor import TickingExecutorExtension
from cramph.visualization import RvizVisualization
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.nodes import AnnotatorNode, PerceptionPipeline
from robokudo.statechart.visualization import PerceptionVisualizationContext

if TYPE_CHECKING:
    from cramph.context import StatechartContext
    from cramph.executor import Executor, StatechartExecutor

# %% Annotator visualization


@dataclass(kw_only=True)
class VisualizationExecutorExtension(TickingExecutorExtension):
    """
    Connects the viewers to a running perception chart.

    Registration at compile time lets windows open before the first frame arrives. The
    extension delivers input before each tick and publishes requested redraws after it
    settles.
    """

    visualization: PerceptionVisualizationContext
    """
    The context shared by the executor's context, the annotators and the viewers.
    """

    def extend_context(self, *, context: StatechartContext) -> None:
        """
        Gives `context` :attr:`visualization`.
        """
        context.ensure_extension(extension=self.visualization)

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
        Publish pending redraws at
        :meth:`~cramph.executor.TickingExecutorExtension.after_tick`.
        """
        self.visualization.publish_pending()


# %% World visualization


@dataclass(kw_only=True)
class GrowingWorldRvizVisualization(RvizVisualization, TickingExecutorExtension):
    """
    An :class:`~cramph.visualization.RvizVisualization` of a world that may still be
    empty when the statechart is compiled, such as one that only perception fills: it
    starts showing the world at the end of the first tick after which the world has a
    root.
    """

    def after_compile(self, *, executor: Executor) -> None:
        """
        Differs from :meth:`~cramph.visualization.WorldVisualization.after_compile` in
        showing the world only if it has a root.
        """
        self.after_tick(executor=executor)

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Start showing the world of `executor` once it has a root.
        """
        world = executor.context.world
        if world.root is None:
            return
        self.start(world=world)
