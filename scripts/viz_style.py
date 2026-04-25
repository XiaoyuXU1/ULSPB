from __future__ import annotations

from typing import Final


# Unified scientific-looking visualization style.
FONT_FAMILY: Final[str] = 'Arial, "Helvetica Neue", "Noto Sans", sans-serif'

COLOR_BG: Final[str] = "#FFFFFF"
COLOR_BORDER: Final[str] = "#CCD6E4"
COLOR_GRID: Final[str] = "#E7ECF4"
COLOR_TEXT_PRIMARY: Final[str] = "#1E2A3A"
COLOR_TEXT_SECONDARY: Final[str] = "#5B6B82"
COLOR_AXIS: Final[str] = "#93A3BA"

# Okabe-Ito inspired colorblind-safe palette.
PALETTE: Final[list[str]] = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]

TITLE_SIZE: Final[int] = 22
SUBTITLE_SIZE: Final[int] = 13
TICK_SIZE: Final[int] = 11
LABEL_SIZE: Final[int] = 12
LEGEND_SIZE: Final[int] = 12
FIG_DPI: Final[int] = 220


def palette_color(index: int) -> str:
    return PALETTE[index % len(PALETTE)]
