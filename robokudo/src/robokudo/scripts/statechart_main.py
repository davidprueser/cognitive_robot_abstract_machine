"""
Run an opt-in native RoboKudo analysis engine with ROS and perception viewers.
"""

from __future__ import annotations

# %% Imports

import argparse
import logging
import signal
import sys
from contextlib import ExitStack
from enum import StrEnum
from threading import Event, Thread

import rclpy
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue
from cramph.executor import RealTimePacer
from cramph.node import EndStatechart
from cramph.statechart import Statechart
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from semantic_digital_twin.adapters.ros.node_registry import ROSNodeRegistry
from semantic_digital_twin.adapters.ros.world_fetcher import (
    find_world_fetcher_service,
    join_shared_world,
)
from semantic_digital_twin.adapters.ros.world_synchronizer import WorldSynchronizer
from semantic_digital_twin.world import World
from typing_extensions import TYPE_CHECKING

from robokudo.defs import LOGGING_IDENTIFIER_MAIN_EXECUTABLE, PACKAGE_NAME
from robokudo.statechart.executor import PerceptionExecutor
from robokudo.statechart.executor_extensions import (
    GrowingWorldRvizVisualization,
    VisualizationExecutorExtension,
)
from robokudo.statechart.visualization import PerceptionVisualizationContext
from robokudo.utils.logging_configuration import configure_logging
from robokudo.utils.module_loader import ModuleLoader
from robokudo.vis.statechart_viewers import RosImageOutputs, StatechartViewers

if TYPE_CHECKING:
    from types import FrameType

    from cramph.executor import ExecutorExtension

    from robokudo.statechart.nodes import PerceptionPipeline

# %% Command-line options


class MainOption(StrEnum):
    """
    Native command options using RoboKudo's underscore-prefixed syntax.
    """

    ENGINE = "_ae"
    PACKAGE = "_ros_pkg"
    HEADLESS = "_headless"
    NO_OPEN3D = "_no3d"
    NODE_SUFFIX = "_nodesuffix"
    TICK_RATE = "_tickrate"
    WORLD_DISCOVERY_TIMEOUT = "_world_discovery_timeout"
    WORLD_FETCH_TIMEOUT = "_world_fetch_timeout"
    DEBUG = "_debugmode"
    CONTINUOUS = "_continuous"
    ONCE = "_once"
    GRAPH = "_graph"


def parse_options(*, arguments: list[str]) -> argparse.Namespace:
    """
    Parse the command-line options after ROS arguments have been removed.
    """
    parser = argparse.ArgumentParser(prefix_chars="_", description=__doc__)
    parser.add_argument(MainOption.ENGINE, default="statechart_rgbd_demo")
    parser.add_argument(MainOption.PACKAGE, default=PACKAGE_NAME)
    parser.add_argument(MainOption.HEADLESS, action="store_true")
    parser.add_argument(MainOption.NO_OPEN3D, action="store_true")
    parser.add_argument(MainOption.NODE_SUFFIX, default="")
    parser.add_argument(MainOption.TICK_RATE, type=float, default=5.0)
    parser.add_argument(MainOption.WORLD_DISCOVERY_TIMEOUT, type=float, default=2.0)
    parser.add_argument(MainOption.WORLD_FETCH_TIMEOUT, type=float, default=300.0)
    parser.add_argument(MainOption.DEBUG, action="store_true")
    run_policy = parser.add_mutually_exclusive_group()
    run_policy.add_argument(
        MainOption.CONTINUOUS,
        action="store_true",
        default=True,
        help="Keep processing new frames automatically (default).",
    )
    run_policy.add_argument(
        MainOption.ONCE, action="store_true", help="Process one frame and exit."
    )
    parser.add_argument(MainOption.GRAPH, action="store_true")
    options = parser.parse_args(arguments)
    if not 0 < options.tickrate < float("inf"):
        parser.error(f"{MainOption.TICK_RATE} requires a finite positive frequency")
    return options


# %% Perception statechart


def create_perception_statechart(
    *, context: StatechartContext, pipeline: PerceptionPipeline, once: bool
) -> Statechart:
    """
    :param context: The context the statechart is built in.
    :param pipeline: The entry pipeline of the analysis engine.
    :param once: Whether the statechart ends after `pipeline` ran once.
    :return: A statechart that runs `pipeline` again whenever it ended, or that ends
        once it ended if `once` holds.
    """
    statechart = Statechart(context=context)
    statechart.add_node(node=pipeline)
    if not once:
        pipeline.reset_condition = pipeline.is_terminated
        return statechart
    end = EndStatechart()
    statechart.add_node(node=end)
    end.start_condition = pipeline.is_terminated
    return statechart


# %% ROS and executor lifecycle


def main() -> int:
    """
    Run the selected engine until shutdown or a requested single run ends.
    """
    options = parse_options(arguments=remove_ros_args(args=sys.argv)[1:])
    settings_path = ModuleLoader.get_module_path(module_name=PACKAGE_NAME)
    configure_logging(
        logging_config_file_name=str(settings_path / "logging_levels.yaml")
    )
    logger = logging.getLogger(LOGGING_IDENTIFIER_MAIN_EXECUTABLE)
    stop_requested = Event()

    def request_stop(signal_number: int, frame: FrameType | None) -> None:
        """
        Stop the executor so cleanup happens before the ROS context is shut down.
        """
        stop_requested.set()

    with ExitStack() as cleanup:
        for signal_number in (signal.SIGINT, signal.SIGTERM):
            previous_handler = signal.signal(signal_number, request_stop)
            cleanup.callback(signal.signal, signal_number, previous_handler)
        rclpy.init(args=sys.argv, signal_handler_options=SignalHandlerOptions.NO)
        cleanup.callback(rclpy.try_shutdown)
        node = rclpy.create_node(PACKAGE_NAME + options.nodesuffix)
        cleanup.callback(node.destroy_node)
        if options.debugmode:
            node.get_logger().set_level(rclpy.logging.LoggingSeverity.DEBUG)
            logger.setLevel(logging.DEBUG)
        registry = ROSNodeRegistry()
        registry.register(node=node)
        cleanup.callback(registry.clear, expected_node=node)
        ros_executor = SingleThreadedExecutor(context=node.context)
        ros_executor.add_node(node)
        worker = Thread(target=ros_executor.spin, daemon=True)
        worker.start()
        cleanup.callback(worker.join)
        cleanup.callback(ros_executor.shutdown)

        extensions: list[ExecutorExtension] = []
        shared_world = find_world_fetcher_service(
            node, timeout_seconds=options.world_discovery_timeout
        )
        if shared_world is None:
            world = World()
            extensions.append(
                GrowingWorldRvizVisualization(
                    ros_node=node, frame_prefix=f"{PACKAGE_NAME}/"
                )
            )
        else:
            world = join_shared_world(node, timeout_seconds=options.world_fetch_timeout)
            synchronizer = WorldSynchronizer.from_world(world=world)
            cleanup.callback(synchronizer.close)
        if not options.headless:
            visualization = PerceptionVisualizationContext()
            extensions.append(
                VisualizationExecutorExtension(visualization=visualization)
            )
            extensions.append(
                StatechartViewers(
                    visualization=visualization,
                    ros_images=RosImageOutputs(node=node),
                    enable_open3d=not options.no3d,
                    stop_requested=stop_requested,
                )
            )

        engine = (
            ModuleLoader()
            .load_statechart_engine(
                ros_package_name=options.ros_pkg, module_name=options.ae
            )
            .build(world=world)
        )
        executor = PerceptionExecutor(
            context=StatechartContext(world=world, tick_duration=1 / options.tickrate),
            cameras=engine.cameras,
            extensions=extensions,
            pacer=RealTimePacer(),
            stop_requested=stop_requested,
        )
        statechart = create_perception_statechart(
            context=executor.context, pipeline=engine.pipeline, once=options.once
        )
        executor.compile(statechart=statechart)
        if options.graph:
            statechart.visualize()
        logger.info("Running native RoboKudo engine %s", options.ae)
        executor.execute()
    if options.once:
        return int(engine.pipeline.life_cycle_state != LifeCycleValue.SUCCEEDED)
    return 0


if __name__ == "__main__":
    sys.exit(main())
