"""两条正式拓扑管线共用的 H5、矩阵转换与合法性校验。

所有边均使用 StarPerf 的 1-based 卫星编号；位置数组仍使用普通的
0-based 行下标。该模块不包含任何优化策略，只负责可靠地转换和持久化拓扑。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import h5py
import numpy as np

from src.XML_constellation.constellation_traffic.ground_demand.pipeline_config import (
    N_SATS,
    SPEED_OF_LIGHT_KM_S,
)
from src.XML_constellation.constellation_traffic.ground_demand.traffic_clusters import (
    satellite_distance_km,
)


def load_positions(h5_path: Path) -> list[np.ndarray | None]:
    """按时隙编号读取 shell1 全部位置，并在索引0放置占位项。"""
    with h5py.File(h5_path, "r") as handle:
        group = handle["position"]["shell1"]
        keys = sorted(
            (key for key in group if key.startswith("timeslot")),
            key=lambda key: int(key.removeprefix("timeslot")),
        )
        return [None] + [group[key][()].astype(float) for key in keys]


def load_position(h5_path: Path, timeslot: int) -> np.ndarray:
    """读取单个时隙的 ``[longitude, latitude, altitude]`` 位置矩阵。"""
    with h5py.File(h5_path, "r") as handle:
        return handle["position"]["shell1"][f"timeslot{int(timeslot)}"][()].astype(float)
