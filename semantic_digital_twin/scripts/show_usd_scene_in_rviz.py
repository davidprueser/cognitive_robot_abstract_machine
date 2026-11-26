"""
Parses a USD scene into a world, one body per placed asset, and shows it in RViz.

Run it as ``python show_usd_scene_in_rviz.py scene.usda`` and add a ``MarkerArray``
display on ``/semworld/viz_marker`` in RViz, with the world's root body as the fixed
frame.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import rclpy

from semantic_digital_twin.adapters.ros.visualization.viz_marker import (
    VizMarkerPublisher,
)
from semantic_digital_twin.adapters.usd.parser import USDComponentParser

# %% viewer


@dataclass(kw_only=True)
class USDSceneViewer:
    """
    Publishes the world :class:`USDComponentParser` builds from a USD scene to RViz,
    until the process is interrupted.
    """

    scene_file: Path
    """
    The USD stage file of the scene.
    """

    node_name: str = "usd_scene_viewer"
    """
    The name of the ROS node the world is published from.
    """

    tf_period: float = 0.1
    """
    The seconds between two publications of the world's transforms.

    The transforms are published only when the world state changes, which a scene nobody
    moves never does, so they are published again in this period.
    """

    def show(self) -> None:
        """
        Parses the scene and publishes its world until the process is interrupted.
        """
        world = USDComponentParser.from_file(str(self.scene_file)).create_world()
        rclpy.init()
        node = rclpy.create_node(self.node_name)
        VizMarkerPublisher(_world=world, node=node)
        node.create_timer(self.tf_period, world.notify_state_change)
        node.get_logger().info(
            f"Publishing {len(world.bodies)} bodies, fixed frame {world.root.name}"
        )
        rclpy.spin(node)


# %% command line


def parse_scene_file() -> Path:
    """
    :return: The scene file named on the command line.
    """
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("scene_file", type=Path)
    return argument_parser.parse_args().scene_file


if __name__ == "__main__":
    USDSceneViewer(scene_file=parse_scene_file()).show()
