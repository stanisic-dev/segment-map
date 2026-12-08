"""segment-map: judge a signal by its segments, with cluster bootstrap intervals, Benjamini–Hochberg, min-n gates
and walk-forward selection."""

from .bootstrap import cluster_bootstrap, moving_block_bootstrap
from .report import build, forest_svg, html_report, markdown
from .stats import (
    COLLECTING,
    NOT_SIGNIFICANT,
    PASSED,
    Config,
    benjamini_hochberg,
    pooled,
    segment_map,
)
from .walkforward import WalkForward, cumulative, walk_forward

__version__ = "0.1.0"

__all__ = [
    "COLLECTING",
    "NOT_SIGNIFICANT",
    "PASSED",
    "Config",
    "WalkForward",
    "benjamini_hochberg",
    "build",
    "cluster_bootstrap",
    "cumulative",
    "forest_svg",
    "html_report",
    "markdown",
    "moving_block_bootstrap",
    "pooled",
    "segment_map",
    "walk_forward",
]
