"""统一路由偏好配置。

三种路由共享完全相同的“4 类微流、单路径、确定性抖动、无备用路径”
机制，只改变传播距离、跳数和拥塞惩罚的相对权重。这样可以把拓扑收益
与路由偏好分开比较，避免维护三套几乎相同的路由代码。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoutingProfile:
    """Unified Routing 的无量纲边代价权重。"""

    name: str
    label: str
    delay_weight: float
    hop_weight: float
    congestion_weight: float


ROUTING_PROFILES = {
    profile.name: profile
    for profile in (
        RoutingProfile(
            "balanced",
            "Balanced Single-path Micro-flow ECMP",
            delay_weight=1.0,
            hop_weight=0.5,
            congestion_weight=0.15,
        ),
        RoutingProfile(
            "hop_priority",
            "Hop-priority Single-path Micro-flow ECMP",
            delay_weight=0.25,
            hop_weight=1.0,
            congestion_weight=0.05,
        ),
        RoutingProfile(
            "congestion_priority",
            "Congestion-priority Single-path Micro-flow ECMP",
            delay_weight=0.25,
            hop_weight=0.10,
            congestion_weight=1.0,
        ),
    )
}


def routing_profile(name: str) -> RoutingProfile:
    """按稳定名称读取配置，并对拼写错误给出明确提示。"""
    try:
        return ROUTING_PROFILES[str(name)]
    except KeyError as exc:
        raise ValueError(
            f"未知 routing_profile={name!r}，可选值为 {sorted(ROUTING_PROFILES)}"
        ) from exc
