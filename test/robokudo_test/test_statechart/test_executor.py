"""
Tests of :class:`.PerceptionExecutor` running perception statecharts once or on every
new frame, and of the RViz visualization of a world perception fills.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from cramph.data_types import LifeCycleValue
from cramph.executor import TickingExecutorExtension
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import TYPE_CHECKING

from robokudo.scripts.statechart_main import create_perception_statechart
from robokudo.statechart.executor import PerceptionExecutor
from robokudo.statechart.executor_extensions import GrowingWorldRvizVisualization
from robokudo.statechart.nodes import CameraReaderNode

from ..dataset.camera_mimics import CameraDeliveringFramesOfTheTest, CameraName
from ._annotator_mimics import (
    AnnotatorRecordingItsCAS,
    pipeline_reading_the_camera_of_the_test,
    tick_until,
)

if TYPE_CHECKING:
    from rclpy.node import Node

    from robokudo.statechart.perception_context import PerceptionContext

# %% cameras


def test_pipelines_read_the_cameras_of_the_executor(
    perception_context: PerceptionContext,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    The perception context of the executor holds the cameras the executor was given.
    """
    assert (
        perception_context.find_camera_interface(
            camera_name=CameraName.CAMERA_OF_THE_TEST
        )
        is camera_of_the_test
    )


# %% running once or on every frame


def test_a_statechart_running_once_ends_after_one_frame(
    statechart_executor: PerceptionExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    Running once, :meth:`.PerceptionExecutor.execute` returns after the pipeline
    annotated one frame.
    """
    annotator = AnnotatorRecordingItsCAS()
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[CameraReaderNode(), annotator]
    )
    statechart_executor.compile(
        statechart=create_perception_statechart(
            context=statechart_executor.context, pipeline=pipeline, once=True
        )
    )
    camera_of_the_test.has_unread_frame = True

    statechart_executor.execute()

    assert pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert annotator.annotated_cas_instances == camera_of_the_test.filled_cas_instances
    assert len(annotator.annotated_cas_instances) == 1


def test_a_continuous_statechart_annotates_the_next_frame_after_each_run(
    statechart_executor: PerceptionExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    Running continuously, the pipeline starts again after each run and annotates the
    next frame.
    """
    annotator = AnnotatorRecordingItsCAS()
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[CameraReaderNode(), annotator]
    )
    statechart_executor.compile(
        statechart=create_perception_statechart(
            context=statechart_executor.context, pipeline=pipeline, once=False
        )
    )
    for _ in range(2):
        camera_of_the_test.has_unread_frame = True
        tick_until(
            statechart_executor=statechart_executor,
            condition=lambda: (
                not camera_of_the_test.has_unread_frame
                and pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
            ),
        )

    assert annotator.annotated_cas_instances == camera_of_the_test.filled_cas_instances
    assert len(annotator.annotated_cas_instances) == 2


@dataclass(kw_only=True)
class StopRequestedAfterTicks(TickingExecutorExtension):
    """
    Requests a :class:`.PerceptionExecutor` to stop once it ticked a given number of
    times.
    """

    tick_count: int
    """
    The number of ticks after which the stop is requested.
    """

    def after_tick(self, *, executor: PerceptionExecutor) -> None:
        """
        Request `executor` to stop once it ticked :attr:`tick_count` times.
        """
        if executor.tick_count == self.tick_count:
            executor.stop_requested.set()


def test_a_stop_request_ends_a_statechart_that_never_ends(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
    statechart_executor: PerceptionExecutor,
) -> None:
    """
    A continuous statechart waiting for a frame stops ticking once a stop is requested.
    """
    stop = StopRequestedAfterTicks(tick_count=3)
    statechart_executor.extensions.append(stop)
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[CameraReaderNode()])
    statechart_executor.compile(
        statechart=create_perception_statechart(
            context=statechart_executor.context, pipeline=pipeline, once=False
        )
    )

    statechart_executor.execute()

    assert statechart_executor.tick_count == stop.tick_count
    assert pipeline.life_cycle_state == LifeCycleValue.RUNNING


# %% RViz visualization of a growing world


def test_rviz_shows_the_world_from_the_first_tick_it_has_a_root(
    statechart_executor: PerceptionExecutor, node: Node
) -> None:
    """
    The visualization of an empty world starts on the first tick after which the world
    has a root, and stops with the run.
    """
    visualization = GrowingWorldRvizVisualization(ros_node=node)
    statechart_executor.extensions.append(visualization)
    statechart_executor.compile(
        statechart=create_perception_statechart(
            context=statechart_executor.context,
            pipeline=pipeline_reading_the_camera_of_the_test(
                nodes=[CameraReaderNode()]
            ),
            once=False,
        )
    )
    world = statechart_executor.context.world
    statechart_executor.tick()
    assert not visualization.is_rendering

    with world.modify_world():
        world.add_body(body=Body(name=PrefixedName(name="root")))
    statechart_executor.tick()

    assert visualization.is_rendering
    statechart_executor.finish_run()
    assert not visualization.is_rendering
