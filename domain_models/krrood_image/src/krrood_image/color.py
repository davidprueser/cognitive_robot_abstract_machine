"""
Colours, stored as hue, saturation and value with an independent opacity.
"""

from __future__ import annotations

import re
from colorsys import hsv_to_rgb, rgb_to_hsv
from dataclasses import dataclass
from enum import Enum, StrEnum

import numpy as np
import webcolors
from typing_extensions import Self, Sequence

from krrood.patterns.classproperty import classproperty
from krrood_image.exceptions import MalformedHexadecimalColor

# %% colours


class SRGBTransferFunction(float, Enum):
    """
    The constants of the sRGB transfer function of IEC 61966-2-1, which encodes a
    channel's linear light into the value an 8 bit image or a screen stores.
    """

    LINEAR_SEGMENT_END = 0.0031308
    """
    The largest linear value the function encodes on its straight segment near black.
    """

    LINEAR_SEGMENT_SLOPE = 12.92
    """
    The slope of the straight segment.
    """

    GAMMA = 2.4
    """
    The exponent whose inverse the curved segment raises a linear value to.
    """

    CURVE_SCALE = 1.055
    """
    The factor on the curved segment.
    """

    CURVE_OFFSET = 0.055
    """
    The offset subtracted from the curved segment.
    """

    @classmethod
    def encode(cls, *, linear_channel: float) -> float:
        """
        :param linear_channel: A channel value proportional to the light it stands for.
        :return: The sRGB-encoded channel value.
        """
        if linear_channel <= cls.LINEAR_SEGMENT_END:
            return linear_channel * cls.LINEAR_SEGMENT_SLOPE
        return cls.CURVE_SCALE * linear_channel ** (1 / cls.GAMMA) - cls.CURVE_OFFSET


@dataclass(unsafe_hash=True, kw_only=True)
class Color:
    """
    A color stored as hue, saturation and value, with sRGB-encoded red, green and blue
    channels, as an 8 bit image or a screen stores them, and an independent opacity.

    Channel values are normalized from zero to one. The default color is opaque white.
    Equality and hashing compare the stored hue, saturation, value and opacity.
    """

    hue: float = 0.0
    """
    Position around the hue wheel, from zero inclusive to one exclusive.
    """

    saturation: float = 0.0
    """
    Color saturation from zero to one inclusive.
    """

    value: float = 1.0
    """
    Color value from zero to one inclusive.
    """

    opacity: float = 1.0
    """
    Opacity from zero to one inclusive.
    """

    def set_red_green_blue(self, *, red: float, green: float, blue: float) -> None:
        """
        Replace the color's red, green and blue channels while preserving opacity.
        """
        self.hue, self.saturation, self.value = rgb_to_hsv(
            float(red), float(green), float(blue)
        )

    @property
    def red(self) -> float:
        """
        Red channel of the color.
        """
        return self.to_red_green_blue()[0]

    @property
    def green(self) -> float:
        """
        Green channel of the color.
        """
        return self.to_red_green_blue()[1]

    @property
    def blue(self) -> float:
        """
        Blue channel of the color.
        """
        return self.to_red_green_blue()[2]

    def to_red_green_blue_opacity(self) -> tuple[float, float, float, float]:
        """
        Return the red, green and blue channels followed by the opacity.
        """
        return (*self.to_red_green_blue(), self.opacity)

    def to_red_green_blue(self) -> tuple[float, float, float]:
        """
        Return the red, green and blue channels converted from the stored hue,
        saturation and value.
        """
        return hsv_to_rgb(self.hue, self.saturation, self.value)

    @classproperty
    def opencv_maximum_channel_value(cls) -> int:
        """
        Largest channel value in an 8 bit OpenCV HSV_FULL image.
        """
        return np.iinfo(np.uint8).max

    @classproperty
    def opencv_hue_channel_count(cls) -> int:
        """
        Number of hue steps in one turn of an 8 bit OpenCV HSV_FULL image.
        """
        return cls.opencv_maximum_channel_value + 1

    @classmethod
    def from_opencv_hue_saturation_value_full(
        cls, *, hue: int, saturation: int, value: int
    ) -> Self:
        """
        Create a color from OpenCV's 8 bit HSV_FULL channels.
        """
        return cls(
            hue=hue / cls.opencv_hue_channel_count,
            saturation=saturation / cls.opencv_maximum_channel_value,
            value=value / cls.opencv_maximum_channel_value,
        )

    def to_opencv_hue_saturation_value_full(self) -> tuple[int, int, int]:
        """
        Return OpenCV's 8 bit HSV_FULL channels, excluding opacity.
        """
        return (
            int(self.hue * self.opencv_hue_channel_count),
            round(self.saturation * self.opencv_maximum_channel_value),
            round(self.value * self.opencv_maximum_channel_value),
        )

    def to_hexadecimal(self, *, prefix: str = "#") -> str:
        """
        Return two hexadecimal digits per red, green and blue channel, excluding
        opacity.
        """
        return prefix + "".join(
            f"{round(channel * 255):02X}" for channel in self.to_red_green_blue()
        )

    def to_red_green_blue_bytes(self) -> bytes:
        """
        :return: The red, green and blue channels as one byte each, the way an 8 bit
            image stores a pixel; the opacity is not part of it.
        """
        return bytes(round(channel * 255) for channel in self.to_red_green_blue())

    @classmethod
    def from_red_green_blue(
        cls,
        *,
        red: float = 1.0,
        green: float = 1.0,
        blue: float = 1.0,
        opacity: float = 1.0,
    ) -> Self:
        """
        Create a color from normalized red, green and blue channels and an independent
        opacity.
        """
        color = cls(opacity=float(opacity))
        color.set_red_green_blue(red=red, green=green, blue=blue)
        return color

    @classmethod
    def from_linear_red_green_blue(
        cls, *, red: float, green: float, blue: float, opacity: float = 1.0
    ) -> Self:
        """
        Create a color from linear red, green and blue channels, which are proportional
        to the light of each channel, as USD and MDL state colors.
        """
        return cls.from_red_green_blue(
            red=SRGBTransferFunction.encode(linear_channel=red),
            green=SRGBTransferFunction.encode(linear_channel=green),
            blue=SRGBTransferFunction.encode(linear_channel=blue),
            opacity=opacity,
        )

    @classmethod
    def from_hexadecimal(
        cls,
        *,
        hexadecimal_color: str,
        prefix: str = "#",
        pattern: str = "(?:[0-9a-fA-F]{2}){3,4}",
    ) -> Self:
        """
        Read two hexadecimal digits for each of the red, green and blue channels and
        optionally the opacity, with an optional prefix.

        :raises MalformedHexadecimalColor: If the text is not hexadecimal color data.
        """
        digits = hexadecimal_color.removeprefix(prefix)
        if re.fullmatch(pattern, digits) is None:
            raise MalformedHexadecimalColor(hexadecimal_color=hexadecimal_color)
        red, green, blue, *opacity = (
            int(digits[index : index + 2], 16) / 255
            for index in range(0, len(digits), 2)
        )
        if not opacity:
            return cls.from_red_green_blue(red=red, green=green, blue=blue)
        return cls.from_red_green_blue(
            red=red, green=green, blue=blue, opacity=opacity[0]
        )


# %% named colours


class NamedColor(StrEnum):
    """
    Opaque colors named by their CSS color keyword.
    """

    PINK = "pink"
    BLACK = "black"
    WHITE = "white"
    RED = "red"
    GREEN = "green"
    LIME = "lime"
    BLUE = "blue"
    YELLOW = "yellow"
    CYAN = "cyan"
    MAGENTA = "magenta"
    GRAY = "gray"
    BEIGE = "beige"
    ORANGE = "orange"

    @property
    def color(self) -> Color:
        """
        A new opaque color with the red, green and blue channels CSS gives this name.
        """
        return Color.from_hexadecimal(hexadecimal_color=webcolors.name_to_hex(self))
