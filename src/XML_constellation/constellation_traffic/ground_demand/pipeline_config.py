"""动态拓扑管线的统一配置。

所有时序模块只依赖这里的 ``PREDICTION_OFFSET_TS``，避免预测、拓扑和
绘图分别维护偏移量而再次出现重复偏移。
"""

from __future__ import annotations

from pathlib import Path


PREDICTION_OFFSET_TS = 1
HISTORY_LEN = 10
TOPOLOGY_VERSION = "traffic_cluster_lsl_sa_v3_shared_reference"

N_ORBITS = 72
N_SATS_PER_ORBIT = 22
N_SATS = N_ORBITS * N_SATS_PER_ORBIT
MAX_ISL_DIST_KM = 5_000.0
SPEED_OF_LIGHT_KM_S = 300_000.0

DATA_ROOT = Path("data") / "ground_demand"
PREDICTION_ROOT = DATA_ROOT / "predictions"
LOAD_PREV_ROOT = DATA_ROOT / "load_prev"
CLUSTER_ROOT = DATA_ROOT / "clusters"


def prediction_directory(issued_at: int, target_timeslot: int) -> Path:
    """返回唯一、显式区分签发与目标时隙的预测目录。"""
    return (
        PREDICTION_ROOT
        / f"issued_at_{int(issued_at)}"
        / f"target_{int(target_timeslot)}"
    )


def prediction_target(issued_at: int) -> int:
    return int(issued_at) + PREDICTION_OFFSET_TS


def prediction_issue(target_timeslot: int) -> int:
    return int(target_timeslot) - PREDICTION_OFFSET_TS
