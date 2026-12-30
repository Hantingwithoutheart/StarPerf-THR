"""Intent pre-convergence and cutover experiments on the archived slot set."""
from collections import Counter
import random
import numpy as np
import run_thr as e
from src.XML_constellation.topology_pipeline.resilient.lhpr import (
    DownstreamPressureNetwork, PressureConfig, GroupDVNetwork, GroupDVConfig,
)
WINDOW = 57.0
# 两档只改变带宽，避免把丢包率和节点处理能力混入带宽效应。
BANDS = {"nominal": 1.0, "limited": 0.1}
MODES = ("ordinary", "intent", "random")
VERSION = 1


def seconds(band, sender_bytes, receiver_entries, propagation):
    """同节点发送串行、跨节点并行；排队系数1.5，1%丢包按期望重传计时。"""
    retry = 1 / 0.99
    return (propagation * (1 + 2 * (retry - 1))
            + 8 * sender_bytes * 1.5 * retry / (band * 1e6)
            + 0.001 + 5e-6 * receiver_entries)


def seeds(scene, dynamic, count, mode, t):
    """随机对照保留端点、每星条目数和半径；不使用目标时隙实际需求。"""
    groups = {}
    for move in scene["methods"]["lhr_adaptive"]["diagnostics"]["selected_moves"]:
        for edge in move["additions"]:
            if e._pair(*edge) in dynamic:
                for sat in edge:
                    groups.setdefault(int(sat), set()).update(map(int, move["destination_groups"]))
    if mode == "ordinary":
        return {}
    rng = random.Random(20261004 + t)
    result = {}
    for sat, ids in sorted(groups.items()):
        assert all(0 <= g < count for g in ids)
        if mode == "random":
            ids = rng.sample(range(count), len(ids))
        if ids:
            result[sat] = {g: 8 for g in sorted(ids)}
    return result


def context(t):
    _,res,cfg,pred=e.design(t)
    with e.inputs(t) as z:
        pos=z['positions']
        seconds=float(z['seconds'])
    with e.inputs(t-1) as z:
        old_pos=z['positions']
        old=z['old_edges']
    edges=res.edges
    base=e.remove_dead_edges(np.asarray(sorted(set(e.global_lsl_links(pos,9))),dtype=np.int16),e.DEAD)
    scene={'methods':{'lhr_adaptive':{'diagnostics':res.summary(),'optimization_seconds':seconds}}}
    return dict(t=t,p=e,helpers=e,scene=scene,pos=pos,dead=e.DEAD,edges=edges,
                delays=e.grid_delay_values(pos,edges),dynamic=set(map(tuple,edges))-set(map(tuple,base)),
                old=old,old_delays=e.grid_delay_values(old_pos,old),landing=pred.landing_groups,
                config=cfg,pred=pred)

def new_network(c):
    # 目标图可预知，但只有旧物理边可在切换前传递公告。
    network = GroupDVNetwork.from_edges(
        e.N_SATS,
        c["edges"], c["delays"], c["landing"], c["t"],
        GroupDVConfig(per_node_entry_budget=8, entry_ttl_rounds=512,
                      maximum_message_age=512, advertise_successors=True))
    network.set_control_edges(c["old"], c["old_delays"])
    return network


def advance(network, band, limit):
    """先预留本轮发送时间，跨越边界的轮次不安装，待切换后重新发送。
    仅通过现有协议发包接口收集信息；不读取全局最短路。
    """
    clock = 0.0
    waste = 0
    prop = max(network.control_delays.values(), default=0.0)
    while clock < limit:
        # 预览发包会消费触发队列，暂存后恢复，实际投递仍由原协议执行。
        saved = {n: (r.changed_groups.copy(), r.validation_priority_groups.copy())
                 for n, r in network.routers.items() if r.changed_groups}
        if not saved:
            break
        packets = network._outgoing_messages(network.current_round + 1)
        for n, (changed, priority) in saved.items():
            r = network.routers[n]
            r.changed_groups, r.validation_priority_groups = changed, priority
        send, receive = Counter(), Counter()
        for packet in packets:
            send[packet.sender] += packet.byte_size
            receive[packet.receiver] += len(packet.entries)
        dt = seconds(band, max(send.values(), default=0), max(receive.values(), default=0), prop)
        if clock + dt > limit:
            # 同步屏障模型：未完成轮次不生效。保守计入整轮发送预算。
            waste = sum(send.values())
            clock = limit
            break
        row = network.step()
        assert row.bytes == sum(send.values()) and not network.pending
        clock += dt
        yield clock, row
    return clock, waste


def pressure_time(pressure, band):
    """压力消息按同一邻居批量封包，12 B头、每条12 B，与原协议一致。"""
    send, receive = Counter(), Counter()
    for node, group in pressure.changed:
        if (node, group) in pressure.values:
            for neighbor in pressure.structural.control_neighbors[node]:
                send[node, neighbor] += 1
                receive[neighbor] += 1
    by_sender = Counter()
    for (node, _), entries in send.items():
        by_sender[node] += 12 + 12 * entries
    return (seconds(band, max(by_sender.values(), default=0), max(receive.values(), default=0),
                    max(pressure.structural.control_delays.values(), default=0)),
            sum(by_sender.values()))


def cutover(c, mode, profile):
    t, p, config = c["t"], c["p"], c["config"]
    band = BANDS[profile]
    net = new_network(c)
    optimization = float(c["scene"]["methods"]["lhr_adaptive"]["optimization_seconds"])
    intent = seeds(c["scene"], c["dynamic"], len(c["landing"]), mode, t)
    # 假定意图与建链指令同渠道并行分发，按端点最大包计时，按总包计字节。
    sizes = [12 + 4 * len(ids) for ids in intent.values()]
    setup = seconds(band, max(sizes), max(map(len, intent.values())), 0) if sizes else 0
    start = optimization + setup - WINDOW
    net.install_intent_seeds(intent)
    trace = []
    pre = advance(net, band, max(0, -start))
    while True:
        try:
            time, row = next(pre)
            trace.append(dict(phase="pre", time=start + time, bytes=row.bytes, round=row.round_index))
        except StopIteration as end:
            _, pre_waste = end.value
            break
    pre_rounds = net.current_round
    pre_done = not any(r.changed_groups for r in net.routers.values())
    # 此时才读取真实OD。落地集合是星历属性，不随真实交通变化。
    with e.inputs(t) as z:
        actual=e.flows(z,'actual')
    prepared = e._prepare_traffic(actual, c["dead"], config)
    assert tuple(prepared.eligible.landing_groups) == tuple(c["landing"])
    old = {e._pair(*edge) for edge in c["old"]}
    target = {e._pair(*edge) for edge in c["edges"]}
    fresh = target - old
    # 当前版本仅允许已收到对应邻居公告的链路转发；新增边没有旧公告。
    net.set_control_edges(c["edges"], c["delays"])
    for a, b in fresh:
        for node in (a, b):
            r = net.routers[node]
            r.changed_groups.update(r.routes)
    # 分发时间已从预收敛窗口扣除。
    states = []
    errors = Counter()
    def snapshot(at, phase, state=None):
        if state is None:
            state = p._route(net, prepared, config, 0)
        offered, admitted = state["local_offered"], state["local_served"]
        assert np.all(admitted >= 0) and np.all(admitted <= offered + 1e-8)
        assert max(state["admitted"].values(), default=0) <= config.isl_capacity_mbps + 1e-7
        assert max(state["admitted_downlink"], default=0) <= config.downlink_capacity_mbps + 1e-7
        for reason, n in state["route_reasons"].items():
            if reason != "reached":
                errors[reason] += n
        for path, nodes in zip(state["paths"], state["node_paths"]):
            if path:
                assert len(set(nodes)) == len(nodes) and set(path) <= target
                if at == 0:
                    assert not (set(path) & fresh)
        states.append(dict(time=at, phase=phase, gbps=float(admitted.sum()/1000),
                           reachable=float(offered[state["finite"]].sum()/prepared.total_offered_mbps),
                           dynamic_gbps=sum(float(x) for x, path in zip(admitted, state["paths"])
                                            if x > 0 and not c["dynamic"].isdisjoint(path))/1000,
                           new_gbps=sum(float(x) for x, path in zip(admitted, state["paths"])
                                        if x > 0 and not fresh.isdisjoint(path))/1000))
        return state

    ready = max(0.0, start)
    if ready > 0:
        states.append(dict(time=0.0, phase="waiting", gbps=0.0, reachable=0.0,
                           dynamic_gbps=0.0, new_gbps=0.0))
    time = ready
    waste = 0
    if ready < WINDOW:
        state = snapshot(ready, "cutover")
        post = advance(net, band, WINDOW - ready)
        while True:
            try:
                dt, row = next(post)
            except StopIteration as end:
                dt, waste = end.value
                time = ready + dt
                break
            time = ready + dt
            trace.append(dict(phase="post", time=time, bytes=row.bytes, round=row.round_index))
            if time < WINDOW:
                state = snapshot(time, "repair")
        if time < WINDOW:
            pressure = DownstreamPressureNetwork(net, PressureConfig(
                ewma_alpha=1.0, quantum=0.05, refresh_interval_rounds=0))
            preferred = p._preferred(state, prepared, config)
            for epoch in range(3):
                pressure.set_measurements(c["helpers"]._local_prices(
                    net, state["attempted"], config.isl_capacity_mbps))
                for _ in range(8):
                    dt, size = pressure_time(pressure, band)
                    if time + dt >= WINDOW:
                        waste += size
                        time = WINDOW
                        break
                    row = pressure.step()
                    assert row.bytes == size
                    time += dt
                    trace.append(dict(phase="pressure", time=time, bytes=size, round=row.round_index))
                if time >= WINDOW:
                    break
                prices = pressure.destination_neighbor_prices("downstream", include_bounded_neighbors=True)
                following = p._route(net, prepared, config, 2, prices=prices, preferred=preferred)
                snapshot(time, "feedback", following)
                if following["paths"] == state["paths"]:
                    break
                state = following
                preferred = p._preferred(state, prepared, config)
    assert not any("loop" in k for k in errors)
    for i, item in enumerate(states):
        end = states[i+1]["time"] if i+1 < len(states) else WINDOW
        item["seconds"] = end - item["time"]
        assert item["seconds"] >= 0
    assert abs(sum(s["seconds"] for s in states) - WINDOW) < 1e-7
    return dict(version=VERSION, slot=t, mode=mode, profile=profile, optimization=optimization,
                offered_gbps=prepared.total_offered_mbps/1000, setup=setup, intent_bytes=sum(sizes),
                seeds=intent, pre_rounds=pre_rounds, pre_done=pre_done, pre_waste=pre_waste,
                post_waste=waste, fresh_edges=len(fresh), dynamic_edges=len(c["dynamic"]),
                gbit=sum(s["seconds"]*s["gbps"] for s in states),
                dynamic_gbit=sum(s["seconds"]*s["dynamic_gbps"] for s in states),
                cutover=states[0]["reachable"],
                first_dynamic=next((s["time"] for s in states if s["dynamic_gbps"] > 0), None),
                first_new=next((s["time"] for s in states if s["new_gbps"] > 0), None),
                control_bytes=sum(sizes)+net.total_bytes+pre_waste+waste+sum(
                    x["bytes"] for x in trace if x["phase"] == "pressure"),
                failures=dict(errors), states=states, trace=trace)


def snapshot(net):
    # 离线检查零绕行转发：本地值及邻居公告必须同版本且已验证。
    shape = (len(net.routers)+1, len(net.landing_groups))
    rank = np.full(shape, -1, dtype=np.int16)
    safe = np.zeros(shape, bool)
    edges = []
    for u, r in net.routers.items():
        for g, item in r.routes.items():
            if item.validated and item.epoch == net.epoch and np.isfinite(item.rank):
                assert item.rank == int(item.rank)
                rank[u, g] = int(item.rank)
                safe[u, g] = g in r.landing_groups and item.rank == 0
        for (v, g), item in r.neighbor_routes.items():
            if v in r.links and item.validated and item.epoch == net.epoch and np.isfinite(item.rank):
                if item.rank + 1 == rank[u, g]:
                    edges.append((u, v, g))
    # 逐层验证所有等价下一跳。任一可选后继过期或不安全则不算就绪。
    if edges:
        u, v, g = np.asarray(edges).T
        depth = rank[u, g]
        for d in range(1, int(depth.max())+1):
            ix = depth == d
            a, b, k = u[ix], v[ix], g[ix]
            safe[a, k] = True
            safe[a[~safe[b, k]], k[~safe[b, k]]] = False
    rank[~safe] = -1
    return rank


def simulate(c, mode):
    net = new_network(c)
    seeds = seeds(c["scene"], c["dynamic"], len(c["landing"]), mode, c["t"])
    net.install_intent_seeds(seeds)
    n = max(map(len, seeds.values()), default=0)
    setup = seconds(1, 12+4*n, n, 0) if n else 0
    size = sum(12+4*len(ids) for ids in seeds.values())
    times = [[setup*1000, size]]
    states = [snapshot(net)]
    for dt, row in advance(net, 1, 57-setup):
        times.append([(dt+setup)*1000, size+net.total_bytes])
        states.append(snapshot(net))
    assert not any(r.changed_groups for r in net.routers.values())
    return states, np.array(times)


def preconvergence(t,c):
    f = c["pred"]
    ref = None
    result = {}
    for mode in MODES:
        states, costs = simulate(c, mode)
        if ref is None:
            ref = states[-1]
            eligible = ref >= 0
            weight = np.zeros(ref.shape)
            np.add.at(weight, (f.source, f.target_group), f.weight)
            mass = weight[eligible].sum()
            assert mass > 0
        assert np.array_equal(ref, states[-1]), (t, mode, '终态不同')
        curve = []
        for rank in states:
            ok = eligible & (rank == ref)
            curve.append([weight[ok].sum()/mass, ok.sum()/eligible.sum()])
        metrics = {}
        for name, col, threshold in [('traffic95',0,.95), ('table99',1,.99), ('drain',0,1)]:
            # 最后一次未达标之后的首轮，避免短暂达标。
            bad = np.flatnonzero(np.asarray(curve)[:,col] < threshold)
            i = len(curve)-1 if name == 'drain' else int(bad[-1]+1) if len(bad) else 0
            metrics[name] = dict(rounds=i, ms=costs[i,0], bytes=int(costs[i,1]))
        result[mode] = dict(metrics=metrics, curve=curve, costs=costs.tolist())
    data = dict(slot=t, traffic_fraction=mass/f.weight.sum(),
                table_fraction=eligible.sum()/ref[1:].size, modes=result)
    e.write(f"intent_{t}.json",data)
    print(t, [result[m]['metrics']['traffic95']['rounds'] for m in MODES], flush=True)



def run(t, study):
    c=context(t)
    if study=='intent':
        preconvergence(t,c)
    else:
        for band in BANDS:
            for mode in MODES:
                e.write(f'cutover_{t}_{band}_{mode}.json',cutover(c,mode,band))
