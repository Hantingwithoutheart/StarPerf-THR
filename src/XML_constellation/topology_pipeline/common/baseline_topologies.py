"""主管线共用的静态基线拓扑构造器。

构造器只返回无向边，不修改星座对象，也不写 H5。这样优化器只需要接收
``baseline_edges``，不必为 +Grid 和 Global-LSL 维护两套实现。
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.XML_constellation.constellation_connectivity.connectivity_plugin.long_short_isl import (
    global_lsl_links,
)
from src.XML_constellation.constellation_traffic.ground_demand.traffic_clusters import (
    grid_edges,
)


BASELINE_TOPOLOGIES = ("global_lsl", "positive_grid")
