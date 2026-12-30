"""THR and distributed routing experiments. Run from the repository root."""
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import argparse, json, math, io
import numpy as np
from functools import lru_cache
from src.XML_constellation.topology_pipeline.resilient.traffic_model import (
    CAPACITY_PROFILES, CongestionConfig, _eligible_flows, _single_path_capacity_audit,
    _split_microflows, evaluate_resilient_topology, _load_ground_od_flows, random_dead_satellites,
    remove_dead_edges, remove_dead_from_flows, load_resilient_predicted_flows, congestion_penalty)
from src.XML_constellation.topology_pipeline.resilient.lhpr import (
    DownstreamPressureNetwork, PressureConfig, GroupDVNetwork, GroupDVConfig, forward_bounded_stretch)
from src.XML_constellation.topology_pipeline.resilient.lhr import optimize_adaptive_hop_topology
from src.XML_constellation.topology_pipeline.resilient.routing_profiles import routing_profile
from src.XML_constellation.constellation_traffic.ground_demand.traffic_clusters import grid_delay_values, grid_edges, N_ORBITS, N_SATS_PER_ORBIT
from src.XML_constellation.constellation_traffic.ground_demand.pipeline_config import N_SATS
from src.XML_constellation.constellation_connectivity.connectivity_plugin.long_short_isl import global_lsl_links
from src.XML_constellation.topology_pipeline.common.topology_io import load_position

@dataclass(frozen=True)
class PreparedTraffic:
    flows: object
    eligible: object
    eligible_indices: np.ndarray
    offered_mbps: np.ndarray
    total_offered_mbps: float


def _config(offered_mbps: float) -> CongestionConfig:
    profile = routing_profile("balanced")
    return CAPACITY_PROFILES["isl_heavy_stress"].congestion_config(
        offered_mbps,
        routing_classes=4,
        assignment_rounds=8,
        route_jitter=0.05,
        routing_mode="single_path_ecmp",
        routing_profile=profile.name,
        beta_delay=profile.delay_weight,
        beta_hops=profile.hop_weight,
        beta_queue=profile.congestion_weight,
    )


def _prepare_traffic(flows, dead: frozenset[int], config: CongestionConfig) -> PreparedTraffic:
    active = remove_dead_from_flows(flows, dead)
    microflows = _split_microflows(active, config.routing_classes)
    eligible, total_weight, _, eligible_indices = _eligible_flows(microflows, dead)
    offered = (
        np.maximum(np.asarray(microflows.weight, dtype=float), 0.0)
        / max(float(total_weight), 1e-15)
        * float(config.offered_load_mbps)
    )
    return PreparedTraffic(
        microflows, eligible, np.asarray(eligible_indices, dtype=int), offered,
        max(float(np.sum(offered)), 1e-15),
    )


def _pair(first: int, second: int) -> tuple[int, int]:
    return tuple(sorted((int(first), int(second))))


def _local_prices(network, attempted, capacity):
    """每颗卫星只安装自己相邻链路的测量值。"""
    return {
        satellite: {
            neighbor: float(congestion_penalty(
                attempted.get(_pair(satellite, neighbor), 0.0) / capacity
            ))
            for neighbor in router.links
        }
        for satellite, router in network.routers.items()
    }


def _metrics(state, prepared, config, dynamic_edges, delay_by_edge,
             previous_paths=None):
    served = state["local_served"]
    total = max(float(np.sum(served)), 1e-15)
    active = served > 0
    hops = np.asarray([len(path) for path in state["paths"]], dtype=float)
    delay = np.asarray([
        1_000.0 * sum(delay_by_edge[edge] for edge in path)
        for path in state["paths"]
    ])
    offered = state["local_offered"]
    finite = state["finite"]
    utilization = np.asarray(list(state["attempted"].values()), dtype=float)
    utilization /= max(config.isl_capacity_mbps, 1e-15)
    dl_util = state["attempted_downlink"][1:] / max(config.downlink_capacity_mbps, 1e-15)
    reason_counts = Counter(map(str, state["reasons"]))
    using_dynamic = sum(
        demand for demand, path in zip(offered, state["paths"])
        if set(path) & dynamic_edges
    )
    changed = 0.0
    if previous_paths is not None:
        changed = float(sum(
            demand for demand, before, after in zip(offered, previous_paths, state["paths"])
            if before != after
        ) / max(float(np.sum(offered)), 1e-15))
    return {
        "throughput_mbps": float(np.sum(state["served"])),
        "served_fraction": float(np.sum(state["served"])) / prepared.total_offered_mbps,
        "route_success_fraction": float(np.sum(offered[finite])) / prepared.total_offered_mbps,
        "average_hops": float(np.dot(served[active], hops[active]) / total),
        "p95_hops": float(np.percentile(hops[active], 95)) if np.any(active) else math.inf,
        "average_delay_ms": float(np.dot(served[active], delay[active]) / total),
        "maximum_isl_utilization": float(utilization.max(initial=0.0)),
        "links_above_safe": int(np.sum(utilization > config.safe_utilization)),
        "congestion_risk": float(
            np.square(np.maximum(utilization - config.safe_utilization, 0)).sum()
            + np.square(np.maximum(dl_util - config.safe_utilization, 0)).sum()
        ),
        "dynamic_flow_fraction": float(using_dynamic / max(np.sum(offered), 1e-15)),
        "path_switch_fraction": changed,
        "isl_rejected_flows": int(reason_counts.get("isl_capacity", 0)),
        "downlink_rejected_flows": int(reason_counts.get("downlink_capacity", 0)),
        "looped_routes": int(state["route_reasons"].get("loop_detected", 0)),
    }


def _route(network, prepared, config, budget, *, prices=None, preferred=None,
           unpriced_detours=False):
    eligible = prepared.eligible
    paths, node_paths = [], []
    landing = np.full(len(eligible.weight), -1, dtype=np.int16)
    cache, route_reasons = {}, Counter()
    for local_index, (source, group) in enumerate(zip(
        eligible.source, eligible.target_group
    )):
        route_class = int(prepared.eligible_indices[local_index] % config.routing_classes)
        key = int(source), int(group), route_class
        result = cache.get(key)
        if result is None:
            result = forward_bounded_stretch(
                network.routers, key[0], key[1], network.epoch,
                extra_hop_budget=budget, flow_hash=key[2],
                destination_link_prices=prices,
                preferred_next_hops=preferred, switching_hysteresis=0.08,
                use_budget_without_price=unpriced_detours,
            )
            cache[key] = result
        route_reasons[result.reason] += 1
        valid = result.reached and int(result.path[-1]) in eligible.landing_groups[key[1]]
        nodes = tuple(map(int, result.path)) if valid else ()
        node_paths.append(nodes)
        paths.append(tuple(
            tuple(sorted((int(a), int(b)))) for a, b in zip(nodes, nodes[1:])
        ))
        if valid:
            landing[local_index] = nodes[-1]

    finite = landing > 0
    served, attempted, admitted, attempted_dl, admitted_dl, reasons = (
        _single_path_capacity_audit(
            prepared.offered_mbps, prepared.eligible_indices, finite,
            paths, landing, config,
        )
    )
    return {
        "paths": paths, "node_paths": node_paths, "landing": landing,
        "finite": finite, "served": served,
        "local_served": served[prepared.eligible_indices],
        "local_offered": prepared.offered_mbps[prepared.eligible_indices],
        "attempted": attempted, "admitted": admitted,
        "attempted_downlink": attempted_dl,
        "admitted_downlink": admitted_dl,
        "reasons": reasons, "route_reasons": dict(route_reasons),
    }


def _preferred(state, prepared, config):
    result = {}
    for local_index, nodes in enumerate(state["node_paths"]):
        route_class = int(prepared.eligible_indices[local_index] % config.routing_classes)
        group = int(prepared.eligible.target_group[local_index])
        for node, following in zip(nodes, nodes[1:]):
            result[(int(node), group, route_class)] = int(following)
    return result


def _run_mode(
    network, mode, prepared, config, dynamic, delays, budget=0,
    *, pressure_rounds=8, feedback_epochs=3,
):
    if mode == "pure_hop":
        state = _route(network, prepared, config, 0)
        metrics = _metrics(state, prepared, config, dynamic, delays)
        metrics["route_failure_reasons"] = state["route_reasons"]
        return metrics, [], state
    if mode == "bounded_unpriced":
        state = _route(
            network, prepared, config, budget, unpriced_detours=True
        )
        metrics = _metrics(state, prepared, config, dynamic, delays)
        metrics["route_failure_reasons"] = state["route_reasons"]
        return metrics, [], state

    price_mode = mode.removeprefix("bounded_")
    state = _route(network, prepared, config, 0)
    preferred = _preferred(state, prepared, config)
    pressure = DownstreamPressureNetwork(network, PressureConfig(
        ewma_alpha=1.0, quantum=0.05, refresh_interval_rounds=0,
    ))
    history, fingerprints = [], []
    for feedback_epoch in range(int(feedback_epochs)):
        pressure.set_measurements(_local_prices(
            network, state["attempted"], config.isl_capacity_mbps
        ))
        start_round = pressure.round_index
        # Local Price只读取本星相邻链路测量，不需要传播下游状态。
        # 旧实现虽然最终仍使用本地价格，却无谓执行了压力传播，导致控制
        # 消息统计虚高；跳过传播不会改变Local路径选择结果。
        if price_mode != "local":
            if pressure_rounds is None:
                pressure.run_until_converged(32)
            else:
                for _ in range(int(pressure_rounds)):
                    pressure.step()
        prices = pressure.destination_neighbor_prices(
            price_mode, include_bounded_neighbors=True
        )
        following = _route(
            network, prepared, config, budget,
            prices=prices, preferred=preferred,
        )
        row = _metrics(
            following, prepared, config, dynamic, delays,
            previous_paths=state["paths"],
        )
        row.update({
            "feedback_epoch": feedback_epoch + 1,
            "pressure_rounds": pressure.round_index - start_round,
            "pressure_bytes_total": pressure.total_bytes,
        })
        history.append(row)
        fingerprint = hash(tuple(following["paths"]))
        fingerprints.append(fingerprint)
        state, preferred = following, _preferred(following, prepared, config)
        if row["path_switch_fraction"] == 0.0:
            break
        if len(fingerprints) >= 3 and fingerprints[-1] == fingerprints[-3]:
            row["two_cycle_detected"] = True
            break
    final = _metrics(state, prepared, config, dynamic, delays)
    final.update({
        "feedback_epochs": len(history),
        "pressure_rounds": pressure.round_index,
        "pressure_messages": pressure.total_messages,
        "pressure_bytes": pressure.total_bytes,
        "two_cycle_detected": bool(history and history[-1].get("two_cycle_detected")),
        "maximum_switch_fraction": max(
            (row["path_switch_fraction"] for row in history), default=0.0
        ),
        "route_failure_reasons": state["route_reasons"],
    })
    return final, history, state


def _common_flow(
    reference: dict,
    candidate: dict,
    reference_delays: dict[tuple[int, int], float],
    candidate_delays: dict[tuple[int, int], float],
) -> dict[str, float]:
    """在两种方案共同承载的流量上比较hop和传播时延。"""
    weights = np.minimum(reference["local_served"], candidate["local_served"])
    total = float(np.sum(weights))
    result = {"common_flow_mbps": total}
    for label, state, delays in (
        ("reference", reference, reference_delays),
        ("candidate", candidate, candidate_delays),
    ):
        hops = np.asarray([len(path) for path in state["paths"]], dtype=float)
        latency = np.asarray([
            1_000.0 * sum(delays[edge] for edge in path)
            for path in state["paths"]
        ])
        result[f"common_{label}_hops"] = (
            float(np.dot(weights, hops) / total) if total else math.inf
        )
        result[f"common_{label}_delay_ms"] = (
            float(np.dot(weights, latency) / total) if total else math.inf
        )
    return result


def _delay_reference(edges: np.ndarray, delays: np.ndarray) -> float:
    """取一步网格边的中位传播时延作为跨拓扑共享尺度。"""
    values = []
    for edge, delay in zip(edges, delays):
        orbit_a, phase_a = divmod(int(edge[0]) - 1, N_SATS_PER_ORBIT)
        orbit_b, phase_b = divmod(int(edge[1]) - 1, N_SATS_PER_ORBIT)
        orbit_delta = min(abs(orbit_a - orbit_b), N_ORBITS - abs(orbit_a - orbit_b))
        phase_delta = min(
            abs(phase_a - phase_b),
            N_SATS_PER_ORBIT - abs(phase_a - phase_b),
        )
        if orbit_delta + phase_delta == 1:
            values.append(float(delay))
    return float(np.median(values or delays))



ROOT = Path(__file__).resolve().parent
SLOTS = json.loads((ROOT/'inputs/slots.json').read_text())
OUT = ROOT/'results'
DEAD = random_dead_satellites(.15, 42)
MODES = ('pure_hop','bounded_local','bounded_downstream')

def inputs(slot):
    return np.load(ROOT/f'inputs/{slot}.npz', allow_pickle=False)

def flows(z, kind):
    # Use the original endpoint mapping without writing temporary OD files.
    buf = io.BytesIO()
    np.savez(buf, **{k:z[f'{kind}_{k}'] for k in ('i','j','weights')})
    buf.seek(0)
    return _load_ground_od_flows(buf, z['positions'], DEAD)

def design(slot, span=9, stress='1p30', budgets=(8,8,8)):
    with inputs(slot) as z:
        pos = z['positions']
        pred = flows(z, 'pred')
        cfg = _config(float(z[stress]))
    base = np.asarray(sorted(set(global_lsl_links(pos, span))), dtype=np.int16)
    base = remove_dead_edges(base, DEAD)
    grid = np.asarray(grid_edges(), dtype=np.int16)
    ref = _delay_reference(grid, grid_delay_values(pos, grid))
    args = (base, grid_delay_values(pos,base), pred, DEAD, ref)
    initial = evaluate_resilient_topology(*args,cfg)
    cfg = replace(cfg, objective_profile='hop', objective_hops_weight=1.,
                  objective_delay_weight=0., objective_risk_weight=0.,
                  objective_hops_reference=max(initial.average_hops,1e-12),
                  objective_delay_reference_ms=max(initial.average_propagation_delay_ms,1e-12))
    snapshot = evaluate_resilient_topology(*args,cfg,capture_routing_state=True)
    result = optimize_adaptive_hop_topology(pos,base,snapshot,DEAD,round_move_budgets=budgets)
    return base,result,cfg,pred

def evaluate(slot, span, stress, budgets=(8,8,8), full=True):
    base,result,cfg,_ = design(slot,span,stress,budgets)
    with inputs(slot) as z:
        pos = z['positions']
        prepared = _prepare_traffic(flows(z,'actual'),DEAD,cfg)
        reference = z['reference']
    rows,states = [],{}
    for label,edges in [('LSL',base),('THR',result.edges)]:
        delays = grid_delay_values(pos,edges)
        dm = {_pair(*x):float(d) for x,d in zip(edges,delays)}
        net = GroupDVNetwork.from_edges(N_SATS,edges,delays,prepared.eligible.landing_groups,slot,
                                        GroupDVConfig(entry_ttl_rounds=512,maximum_message_age=512))
        net.run_until_converged(128)
        for mode in MODES if full else (MODES[0],MODES[2]):
            if label=='LSL' and not full and mode!=MODES[0]:
                continue
            m,_,state = _run_mode(net,mode,prepared,cfg,set(dm)-set(map(tuple,base)),dm)
            if not rows:
                baseline = state,dm
            m.update(_common_flow(baseline[0],state,baseline[1],dm))
            util = np.array([state['attempted'].get(k,0) for k in dm])/cfg.isl_capacity_mbps
            m.update(topology=label,route=mode,slot=slot,span=span,stress=stress,
                     p95=float(np.percentile(util,95)),p99=float(np.percentile(util,99)),
                     overload=float(np.mean(util>1)),structural_bytes=net.total_bytes)
            rows.append(m)
            if label=='THR':
                states[mode]=(state['local_served'],np.array(list(map(len,state['paths']))))
    if full and span==9 and stress=='1p30' and budgets==(8,8,8):
        observed = [[r[k] for k in ('throughput_mbps','average_hops','average_delay_ms')] for r in rows]
        np.testing.assert_allclose(observed,reference,rtol=1e-7,atol=1e-7)
        print('Verified all 18 reference values for slot',slot,flush=True)
    return rows,states,result

def write(name, data):
    OUT.mkdir(exist_ok=True)
    path=OUT/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,default=lambda x:x.item()),encoding='utf8')
    tmp.replace(path)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slot',type=int,default=17)
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--study',choices=['routing','matrix','budget','intent','cutover'],default='routing')
    args=parser.parse_args()
    for t in (SLOTS[:20] if args.study=='budget' else SLOTS) if args.all else [args.slot]:
        if t not in SLOTS:parser.error('Select a slot from inputs/slots.json')
        if args.study in ('intent','cutover'):
            import intent
            intent.run(t,args.study)
        elif args.study=='budget':
            budget(t)
        else:
            for span,stress in ([(9,'1p30'),(9,'0p40'),(9,'0p60'),(1,'1p30'),(5,'1p30')] if args.study=='matrix' else [(9,'1p30')]):
                name=f'{t}_{span}_{stress}.json'
                if args.all and (OUT/name).exists():continue
                rows,_,_=evaluate(t,span,stress,full=span==9 and stress=='1p30')
                write(name,rows)
                print(name,flush=True)

def budget(t):
    settings=[(n,b) for n in range(1,5) for b in (4,8,12)]+[(1,16)]
    records=[]
    for n,b in settings:
        rows,states,res=evaluate(t,9,'1p30',(b,)*n,False)
        records.append((rows,states,res))
    for mode in (MODES[0],MODES[2]):
        w=np.minimum.reduce([s[mode][0] for _,s,_ in records])
        for (n,b),(rows,states,res) in zip(settings,records):
            row=next(r for r in rows if r['topology']=='THR' and r['route']==mode)
            row.update(common_hop=float(np.average(states[mode][1],weights=w)),round_limit=n,
                       move_limit=b,rounds=res.diagnostics['multi_round']['completed_rounds'],
                       moves=len(res.selected),seconds=res.timings['total_optimization'])
    write(f'budget_{t}.json',[r for rows,_,_ in records for r in rows if r['topology']=='THR'])

if __name__=='__main__':
    main()
