"""检查百艇基线及 T3–T7 加载、驻留、空间调度与设备选择，不读图、不构网。"""

import json
import math
import sys
from pathlib import Path


def timings(samples):
    values = sorted(v / 1e6 for v in samples if v is not None)
    return "/".join(f"{values[math.ceil(len(values) * p) - 1]:.3f}" for p in (0.5, 0.95, 1))


def draw_transactions(g):
    # The CPU directory changes only after the device's selection is verified.
    return g["publication_count"] + g.get("gate_submitted", 0) - g.get("gate_confirmed", 0)


def check_gate(header, frames, end, require):
    enabled = header.get("gpu_gate", False)
    submitted = confirmed = waits = wait_ns = high = 0
    edits = []
    if enabled:
        last = end["warmup"]["gpu_scene"]
        require(not last["gate_submitted"] and not last["gate_confirmed"], "暖机不可预交编辑")
        if header.get("capture_mode") != "disabled":
            captured = [f["tick"] for f in frames if f["enqueued_capture"]]
            require(end["capture_status"] == "enqueued_copies_written" and not end["capture_error"]
                    and captured == header["capture_ticks"] and 0 < len(captured) <= 8, "抓帧清单不符")
            if header["capture_mode"] == "island_roam_edits":
                require(captured == [120, 165, 210, 1189, 1190, 1200, 4111, 4112], "未捕获编辑当帧")
    for f in frames:
        g = f["gpu_scene"]
        tick = f["tick"]
        edit = bool(f["edit_event"] or (f.get("tour") or {}).get("edit"))
        # These particular bounded fixtures must all fit; synchronous fallback
        # remains supported by the renderer but is not a T7 acceptance result.
        prior_pending = submitted != confirmed
        if edit:
            edits.append(f)
            if enabled:
                submitted += 1
        ack = g.get("gate_confirmed", 0)
        pending = submitted - ack
        require(g.get("gate_submitted", 0) == submitted and not g.get("gate_fallbacks", 0)
                and confirmed <= ack <= confirmed+1 and pending in (0, 1)
                and (not (enabled and edit) or pending == 1), f"tick {tick}: 设备提交或确认异常")
        confirmed = ack
        candidate, trim = g.get("gate_geometry_bytes", 0), g.get("trim_geometry_bytes", 0)
        live = candidate + trim + g["geometry_bytes"] + g["stream_geometry_bytes"]
        require((candidate > 0) == bool(pending) and min(candidate, trim) >= 0
                and live + (f.get("tour") or {}).get("retiring_bytes", 0) <= 256*2**20,
                f"tick {tick}: 前台几何记账错误")
        if enabled:
            require(max(high, live) <= g["peak_geometry_bytes"] <= 256*2**20,
                    f"tick {tick}: 几何峰值未覆盖在途数据")
            high = g["peak_geometry_bytes"]
            d = f["compile_host_delta"]
            for field in ("compile_waits", "cpu_wait_ns"):
                require(g["cumulative_compile_host"][field] - last["cumulative_compile_host"][field]
                        == d[field] >= 0, f"tick {tick}: {field} 差分错误")
            require((d["compile_waits"] == 0 and not d["cpu_wait_ns"])
                    or (edit and prior_pending and d["compile_waits"] == 1),
                    f"tick {tick}: 非前序事务背压等待")
            last = g
        if edit:
            waits += f["compile_host_delta"]["compile_waits"]
            wait_ns += f["compile_host_delta"]["cpu_wait_ns"]
    if enabled:
        final = end["final_gpu_scene"]
        require(final == last and final["gate_confirmed"] == final["gate_submitted"] == submitted == confirmed
                and not final["gate_geometry_bytes"] and not final["gate_fallbacks"] and not final["cumulative_compile"]["faults"],
                "设备前台事务未全部核销")
    print("device edits", confirmed, "edit waits", waits, "wait_ms", round(wait_ns / 1e6, 3),
          "all_edit_ms", timings(f["endpoint_offset_ns"] - f["logical_done_offset_ns"] for f in edits),
          "edit_prepare_ms", timings(f["gpu_prepare_host_ns"] for f in edits),
          "next_interval_ms", timings(frames[f["tick"]+1]["frame_interval_ns"] for f in edits
                                     if 0 <= f["tick"] < len(frames)-1))


def check_tour(path, header, frames, end, require):
    """Reconstruct slot ownership from events, not the host's end-of-run counters."""
    ids = a, b, c = 10000, 10001, 10004
    order = [a, b, c, a, b, c, a]
    ticks = [30, *range(1260, 9180, 1320)]
    require(len(ticks) == len(order), "巡航请求数与预定路线不符")
    requests = dict(zip(ticks, order))
    cuts = {1200: 2, 5160: 3}
    edits = [120, *range(150, 166), 210]
    require(header["stream_island"] and header["full_last_tick"] == 9240
            and len(frames) == header["requested_frames"] == end["measured_frames"] == 9241
            and not end["surface_skips"], "巡航未完成")
    require([e["tick"] for e in end["applied_edits"]] == edits, "船体编辑脚本不符")
    warm = end["warmup"]["gpu_scene"]
    require(warm["resident_entities"] == 101 and not warm["stream_waves"], "暖机提前加载")
    resident, samples, sources = {}, {}, {}
    pubs, exits, releases, edit_times = [], [], [], []
    lap_peaks, lead_ticks = [0, 0], []
    first_visible = {}
    receipts = set()
    loading = compiling = retiring = None
    waves = held = first_wave = 0
    ship = revision = publications = 1
    peak = 0
    origin = header["origin_meters"]
    r = 2640 / math.tau
    for tick, frame in enumerate(frames):
        def test(cond, why):
            require(cond, f"tick {tick}: {why}")

        g, m, load = frame["gpu_scene"], frame["tour"], frame["load"]
        angle = max(tick - 1260, 0) * math.tau / 3960
        ship_pos = (origin[0] + r * (1 - math.cos(angle)),
                    origin[1] + min(tick, 1260) * 2 / 3 + r * math.sin(angle), origin[2])
        test(frame["tick"] == tick and math.dist(frame["ship_position_meters"], ship_pos) < 0.001, "主船偏离航线")
        ship += int(tick in edits)
        test(frame["ship_logical_revision"] == frame["ship_geometry_revision"] == ship
             and frame["latest_geometry_published"] and bool(frame["edit_event"]) == (tick in edits), "船体版本错误")
        test(load["request"] == load["started"] == requests.get(tick)
             and not any(load[k] for k in ("queued", "rejected", "cancelled", "retired")), "巡航请求时序错误")
        if tick in requests:
            test(loading is retiring is None and len(resident) < 2 and requests[tick] not in resident, "提前复用槽位")
            loading = requests[tick]
            first_wave = None
        if load["ready"] is not None:
            test(load["ready"] == loading and compiling is None and frame["island_generation_ns"] > 0
                 and frame["island_plan_ns"] > 0, "过期计划")
            compiling = loading
            voxels = frame["island_source_voxels"]
            if loading == a:
                test(voxels == 355311360 - 4096 * (revision - 1), "挖掘恢复不符")
            else:
                test(voxels > 0 and voxels == sources.setdefault(loading, voxels), "重访地形变化")
        test(compiling == load["compiling"], "候选不匹配")
        delta = g["stream_waves"] - waves
        test(0 <= delta <= int(compiling is not None), "非法派发")
        if delta and first_wave is None:
            first_wave = tick
        waves += delta
        test(m["edit"] == cuts.get(tick), "挖掘时序错误")
        if tick in cuts:
            test(resident.get(a) == revision, "在错误基版上挖掘")
            revision = resident[a] = cuts[tick]
            edit_times.append(frame["endpoint_offset_ns"] - frame["logical_done_offset_ns"])
        foreground = tick in edits or tick in cuts
        publications += int(foreground)
        compiled = frame["compile_delta"]["compile_waves"] - delta
        test(compiled > 0 if foreground else compiled == 0 and not frame["compile_host_delta"]["compile_waits"], "前台重编或等待异常")
        if m["exit"] is not None:
            test(retiring is loading is None and len(resident) == 2 and m["exit"] == next(iter(resident)), "非法退出")
            retiring = m["exit"]
            receipts.clear()
            del resident[retiring]
            exits.append((tick, retiring))
            held = frames[tick-1]["gpu_scene"]["geometry_bytes"] - g["geometry_bytes"]
            test(held > 0, "退出未移除几何")
            publications += 1
        test(all(m[k] in (None, retiring) for k in ("cpu_done", "gpu_done", "released")), "回执目标错误")
        if retiring:
            seen = {k for k in ("cpu_done", "gpu_done") if m[k] is not None}
            test(receipts <= seen, "退役回执丢失")
            receipts = seen
        if retiring and m["cpu_done"] and m["gpu_done"]:
            test(m["released"] == retiring and tick > exits[-1][0], "缺失回收或同帧回收")
            releases.append((tick, retiring))
            retiring, held = None, 0
        else:
            test(m["released"] is None, "未等双回执即回收")
        test(m["retiring_bytes"] == held, "在途几何漏计")
        actual = dict(zip(ids, (frame["island_revision"], frame["second_island_revision"], m["third_revision"])))
        if compiling and actual[compiling] is not None:
            test(first_wave is not None and first_wave < tick and compiling not in resident, "未完成跨帧构建")
            resident[compiling] = revision if compiling == a else 1
            first_visible[compiling] = tick
            pubs.append((tick, compiling))
            publications += 1
            loading = compiling = None
        test(all(actual[i] == resident.get(i) for i in ids) and g["resident_entities"] == 101 + len(resident)
             and draw_transactions(g) == publications, "目录或版本不符")
        if tick >= 420:
            mask = sum(1 << j for j, i in enumerate(ids) if i in resident)
            test(not (m["frustum_mask"] & ~mask), "巡航视锥内缺岛")
            for j, i in enumerate(ids):
                if i in first_visible and m["frustum_mask"] & (1 << j):
                    lead_ticks.append(tick - first_visible.pop(i))
        test(m["slots"] == len(resident) + int(loading is not None) + int(retiring is not None) <= 2, "槽位漏计或超额")
        test(compiling or not g["stream_geometry_bytes"], "候选未释放")
        charged = g["geometry_bytes"] + held + g["stream_geometry_bytes"]
        peak = max(peak, charged)
        if 1260 <= tick < 9180:
            lap = (tick - 1260) // 3960
            lap_peaks[lap] = max(lap_peaks[lap], charged)
        test(g["peak_work_bytes"] < 128 * 2**20 and max(peak, g["peak_geometry_bytes"]) <= 256 * 2**20
             and g["peak_compile_waves_in_flight"] <= header["gpu_wave_depth"]
             and not g["cumulative_compile"]["faults"], "故障或越界")
        if len(resident) == 1 and not loading and not retiring:
            key = next(iter(resident.items()))
            counters = tuple(g[k] for k in ("resident_pages", "resident_chunks", "quads", "geometry_bytes"))
            test(counters == samples.setdefault(key, counters), "同版本驻留未收敛")
        if tick >= 1260 and (tick - 1260) % 1320 == 0:
            test(m["frustum_mask"] == 1 << (((tick - 1260) // 1320) % 3), "未经过预定岛屿")
    require([i for _, i in pubs] == order and [i for _, i in exits] == [i for _, i in releases] == order[:-1]
            and len(lead_ticks) == len(order) and resident == {a: 3} and loading is retiring is None, "巡航未收敛")
    exact = [e["first_draw_endpoint_at_exact_revision"] for e in end["applied_edits"]]
    require(all(e and not e["ticks_after_edit"] for e in exact), "船体未当帧绘制")
    print(path, "publish", pubs, "exit", exits, "release", releases, "single_resident", samples)
    print("lap_peaks_B", lap_peaks, "frustum_lead_ticks", lead_ticks,
          "retire_ticks", [done - start for (done, _), (start, _) in zip(releases, exits)],
          "release_prepare_ms", timings(frames[t]["gpu_prepare_host_ns"] for t, _ in releases))
    print("waves", waves, "peak_B", peak, "work_B", g["peak_work_bytes"],
          "interval_ms", timings(f["frame_interval_ns"] for f in frames),
          "prepare_ms", timings(f["gpu_prepare_host_ns"] for f in frames),
          "exit_prepare_ms", timings(frames[t]["gpu_prepare_host_ns"] for t, _ in exits),
          "ship_ms", timings(e["ns_after_logic"] for e in exact), "cuts_ms", [v / 1e6 for v in edit_times])


def check_roam(path, header, frames, end, require):
    ids = a, b, c = 10000, 10001, 10004
    r = 2640 / math.tau
    anchors = [(r*(1-math.cos(i*math.tau/3)), 840+r*math.sin(i*math.tau/3), -32) for i in range(3)]
    edits = [120, *range(150, 166), 210]
    cuts = {1190: 2, 1200: 3, 4112: 4}
    require(header["stream_island"] and header["full_last_tick"] == 4232 and not end["surface_skips"]
            and len(frames) == header["requested_frames"] == end["measured_frames"] == 4233, "转向航线未完成")
    require([e["tick"] for e in end["applied_edits"]] == edits and end["warmup"]["gpu_scene"]["resident_entities"] == 101, "脚本或暖机错误")
    approaches, retreat, outside = [0]*3, [0]*3, [0]*3
    resident, costs = {}, {}
    starts, pubs, exits, releases, cancels, retired, crossings = [], [], [], [], [], [], []
    loading = compiling = cancelling = leaving = None
    gpu_ack = None
    waves = held = peak = geo = 0
    ship = revision = publications = 1
    last = None
    for tick, frame in enumerate(frames):
        def test(cond, why):
            require(cond, f"tick {tick}: {why}")

        g, m, d, load = (frame[k] for k in ("gpu_scene", "tour", "demand", "load"))
        pos = [x-y for x, y in zip(frame["ship_position_meters"], header["origin_meters"])]
        vel = [60*(x-y) for x, y in zip(pos, last or pos)]
        test(frame["tick"] == tick and math.dist(vel, d["velocity"]) < 1e-5 and math.hypot(*vel) <= 40.001, "速度不符")
        if 1740 <= tick <= 2976 and (math.dist(last, anchors[0]) > 600) != (math.dist(pos, anchors[0]) > 600):
            crossings.append(tick)
        last = pos
        wanted = keep = eligible = 0
        ranking = []
        for j, (i, center) in enumerate(zip(ids, anchors)):
            bit = 1 << j
            dist = math.dist(center, pos)
            t = sum((x-y)*v for x, y, v in zip(center, pos, vel)) / max(sum(v*v for v in vel), 1e-9)
            miss = math.dist(center, [x+max(0, min(12, t))*v for x, v in zip(pos, vel)])
            seen = m["frustum_mask"] & bit
            hold = seen or dist <= 480 or miss <= 410
            approaches[j] = approaches[j]+1 if miss <= 330 else 0
            retreat[j] = 0 if hold else retreat[j]+1
            outside[j] = outside[j]+1 if i in resident and dist > 600 and not hold else 0
            if (seen and tick) or dist <= 375 or approaches[j] >= 6:
                wanted |= bit
                if i not in resident:
                    ranking.append((0 if seen and dist <= 375 else 1 if dist <= 375 else 2 if miss <= 410 else 3, miss, i))
            if retreat[j] < 12:
                keep |= bit
            if outside[j] >= 36:
                eligible |= bit
        target = min(ranking)[2] if ranking else None
        test((d["wanted"], d["keep"], d["exit"], d["target"]) == (wanted, keep, eligible, target), "空间预测或滞回不符")
        test(load["request"] == load["started"] and not load["queued"] and not load["rejected"], "排队或拒绝异常")
        if load["started"] is not None:
            test(loading is leaving is None and target == load["started"] and target not in resident, "提前复用或过期请求")
            loading = target
            starts.append((tick, target))
            charge = d["reserved_bytes"] - sum(costs[i] for i in resident)
            test(charge > 0 and costs.setdefault(target, charge) == charge, "预留错误")
            first_wave = None
        if load["ready"] is not None:
            test(load["ready"] == loading and compiling is cancelling is None and 0 < d["ready_bytes"] <= costs[loading], "过期交接或源块超额")
            test(frame["island_generation_ns"] > 0 and frame["island_plan_ns"] > 0, "阶段耗时缺失")
            if loading == a:
                test(frame["island_source_voxels"] == 355311360 - 4096*(revision-1), "重访挖掘丢失")
            compiling = loading
        if load["cancelled"] is not None:
            test(compiling == loading == load["cancelled"] == b and first_wave is not None and not keep & 2, "错误撤回")
            cancelling, compiling = loading, None
            cancels.append((tick, cancelling))
        if d["cancelled_gpu_done"] is not None:
            test(gpu_ack is None and cancelling == d["cancelled_gpu_done"] and cancels[-1][0] < tick, "撤回回执错误")
            gpu_ack = cancelling
        if load["retired"] is not None:
            test(gpu_ack == cancelling == load["retired"] and cancels[-1][0] < tick, "撤回未退役")
            retired.append((tick, cancelling))
            gpu_ack = loading = cancelling = None
        delta = g["stream_waves"] - waves
        test(load["compiling"] == compiling and 0 <= delta <= int(compiling is not None), "错误派发")
        if delta and first_wave is None:
            first_wave = tick
        waves += delta
        ship += int(tick in edits)
        test(frame["ship_logical_revision"] == frame["ship_geometry_revision"] == ship and frame["latest_geometry_published"]
             and bool(frame["edit_event"]) == (tick in edits) and m["edit"] == cuts.get(tick), "船体或挖掘错版")
        if tick in cuts:
            test(resident.get(a) == revision, "挖掘基版错误")
            resident[a] = revision = cuts[tick]
        foreground = tick in edits or tick in cuts
        publications += int(foreground)
        count = frame["compile_delta"]["compile_waves"] - delta
        test(count > 0 if foreground else count == 0 and not frame["compile_host_delta"]["compile_waits"], "前台重编或等待异常")
        if m["exit"] is not None:
            leaving_id = m["exit"]
            test(loading is leaving is None and leaving_id in resident and eligible & (1 << ids.index(leaving_id)), "提前退出")
            del resident[leaving_id]
            leaving = leaving_id
            exits.append((tick, leaving))
            held = frames[tick-1]["gpu_scene"]["geometry_bytes"] - g["geometry_bytes"]
            test(held > 0, "未撤出几何")
            publications += 1
        test(all(m[k] in (None, leaving) for k in ("cpu_done", "gpu_done", "released")), "过期回执")
        if leaving and m["cpu_done"] and m["gpu_done"]:
            test(m["released"] == leaving and tick > exits[-1][0], "双回执后未回收")
            releases.append((tick, leaving))
            leaving, held = None, 0
        else:
            test(not m["released"], "缺回执回收")
        actual = dict(zip(ids, (frame["island_revision"], frame["second_island_revision"], m["third_revision"])))
        if compiling and actual[compiling] is not None:
            test(first_wave is not None and first_wave < tick, "未跨帧发布")
            resident[compiling] = revision if compiling == a else 1
            pubs.append((tick, compiling))
            loading = compiling = None
            publications += 1
        test(all(actual[i] == resident.get(i) for i in ids) and g["resident_entities"] == 101+len(resident)
             and draw_transactions(g) == publications, "目录或修订错误")
        if tick >= 420:
            test(not m["frustum_mask"] & ~sum(1 << ids.index(i) for i in resident), "视锥内缺岛")
        charged = list(resident) + [i for i in (loading, leaving) if i is not None]
        test(m["slots"] == len(charged) <= 2 and d["reserved_bytes"] == sum(costs[i] for i in charged)
             <= d["limit_bytes"] == 4*2**30, "源块记账或槽位不符")
        peak = max(peak, d["reserved_bytes"])
        geo = max(geo, g["geometry_bytes"]+held+g["stream_geometry_bytes"], g["peak_geometry_bytes"])
        test(m["retiring_bytes"] == held and geo <= 256*2**20 and g["peak_work_bytes"] < 128*2**20
             and g["peak_compile_waves_in_flight"] <= header["gpu_wave_depth"] and not g["cumulative_compile"]["faults"], "GPU 预算或故障")
    require([i for _, i in starts] == [a,b,c,a] and [i for _, i in pubs] == [a,c,a] and len(cancels) == len(retired) == 1
            and [i for _, i in exits] == [i for _, i in releases] == [a,c] and resident == {a:4}
            and loading is leaving is None and len(crossings) == 7 and exits[0][0] > crossings[-1], "未完成掉头、滞回和重访")
    exact = [e["first_draw_endpoint_at_exact_revision"] for e in end["applied_edits"]]
    require(all(e and not e["ticks_after_edit"] for e in exact), "船体编辑未当帧绘制")
    print(path, "starts", starts, "publish", pubs, "cancel", cancels, "retired", retired,
          "crossings", crossings, "exit", exits, "release", releases)
    print("source_B", peak, "geometry_B", geo, "work_B", g["peak_work_bytes"], "waves", waves,
          "interval_ms", timings(f["frame_interval_ns"] for f in frames), "prepare_ms", timings(f["gpu_prepare_host_ns"] for f in frames),
          "ship_ms", timings(e["ns_after_logic"] for e in exact),
          "cuts_ms", [(frames[t]["endpoint_offset_ns"]-frames[t]["logical_done_offset_ns"])/1e6 for t in cuts])


def check(path):
    with path.open(encoding="utf-8") as source:
        header, *frames, end = map(json.loads, source)

    def require(condition, reason):
        if not condition:
            raise ValueError(f"{path}: {reason}")

    require(header["fleet"] == 100 and header["output_px"] == [2560, 1440], "需要百艇固定分辨率")
    require(end["status"] == "complete" and end["last_submission_completed"], "航线未完成")
    check_gate(header, frames, end, require)
    streaming = header["stream_island"]
    mode = header.get("island_mode", "Preload" if streaming else "Off")
    if mode == "Roam":
        return check_roam(path, header, frames, end, require)
    if mode == "Tour":
        return check_tour(path, header, frames, end, require)
    count = {"Off": 361, "Preload": 361, "Live": 541, "Stress": 1201}[mode]
    require(len(frames) == end["measured_frames"] == header["requested_frames"] == count
            and header["full_last_tick"] == count - 1 and not end["surface_skips"], "帧数或跳帧异常")
    require(streaming == (mode != "Off"), "加载模式不符")
    if mode == "Preload":
        require(frames[0]["island_source_voxels"] == 355_311_360, "非预期 D1 地形")
    live = mode in ("Live", "Stress")
    stress = mode == "Stress"
    if live:
        require(frames[360]["ship_position_meters"] != frames[-1]["ship_position_meters"], "延长航段未飞行")
        require(end["warmup"]["gpu_scene"]["resident_entities"] == 101
                and not end["warmup"]["gpu_scene"]["stream_waves"], "暖机提前加载")
    events = {k: [] for k in ("request", "started", "cancelled", "retired", "ready")}
    active = pending = candidate = cancelling = None
    first_wave = {}
    rejects = 0
    second = None
    edits = [120, *range(150, 166), 210]
    require([e["tick"] for e in end["applied_edits"]] == edits, "编辑脚本不符")
    ship = 1
    waves = 0
    published = None
    for tick, frame in enumerate(frames):
        scene = frame["gpu_scene"]
        editing = tick in edits
        ship += int(editing)
        require(frame["tick"] == tick and bool(frame["edit_event"]) == editing, f"tick {tick}: 航线错位")
        require(frame["ship_geometry_revision"] == frame["ship_logical_revision"] == ship
                and frame["latest_geometry_published"], f"tick {tick}: 前台版本不符")
        delta = scene["stream_waves"] - waves
        if live:
            load = frame["load"]
            for name, log in events.items():
                if load[name] is not None:
                    log.append((tick, load[name]))
            if load["cancelled"] is not None:
                require(active == load["cancelled"] and cancelling is None, "取消目标不符")
                cancelling, candidate = active, None
            if load["request"] is not None:
                require(pending is None, "覆盖了排队请求")
                pending = load["request"]
            if load["rejected"]:
                require(active == 10000 and pending == 10001, "无背压时拒绝")
                rejects += 1
            if load["retired"] is not None:
                require(load["retired"] == cancelling == active, "错误退役")
                active = cancelling = None
            if load["started"] is not None:
                require(active is None and pending == load["started"], "旧任务未结束或启动了错误请求")
                active, pending = pending, None
            require(load["queued"] == pending, "等待槽不一致")
            if load["ready"] is not None:
                require(load["ready"] == active and not cancelling and candidate is None, "过期计划交接")
                require(frame["island_source_voxels"] == 355_311_360 and frame["island_generation_ns"] > 0
                        and frame["island_plan_ns"] > 0, "源地形或阶段耗时异常")
                candidate = active
            require(load["compiling"] == candidate, "GPU 目标不符")
            if delta:
                first_wave.setdefault(candidate, tick)
        can_dispatch = candidate is not None if live else streaming and published is None
        require(0 <= delta <= int(can_dispatch), f"tick {tick}: 后台派发异常")
        waves += delta
        require(frame["compile_delta"]["compile_waves"] == delta + int(editing), f"tick {tick}: 前台重编异常")
        require(editing or not frame["compile_host_delta"]["compile_waits"], f"tick {tick}: 非编辑帧等待")
        if frame["island_revision"] is not None and published is None:
            require(streaming and waves > 1 and tick > 0, f"tick {tick}: 非跨帧发布")
            if live:
                require(candidate == 10000 and first_wave[10000] < tick, "主岛未经构建发布")
                active = candidate = None
            published = tick
        if frame.get("second_island_revision") is not None and second is None:
            require(stress and published is not None and candidate == 10001
                    and published < first_wave[10001] < tick, "第二座岛未串行加载")
            second = tick
            active = candidate = None
        ready = int(published is not None) + int(second is not None)
        require(frame["island_revision"] == (1 if published is not None else None)
                and frame.get("second_island_revision") == (1 if second is not None else None)
                and scene["resident_entities"] == 101 + ready
                and draw_transactions(scene) == ship + ready, f"tick {tick}: 发布目录不一致")
        if (live and candidate is None) or (not live and ready):
            require(not scene["stream_geometry_bytes"], f"tick {tick}: 候选未清空")
        require(scene["peak_work_bytes"] < 128 * 2**20 and scene["peak_geometry_bytes"] <= 256 * 2**20
                and scene["peak_compile_waves_in_flight"] <= header["gpu_wave_depth"], f"tick {tick}: 超出预算")
        require(not scene["cumulative_compile"]["faults"], f"tick {tick}: 编译故障")
    require(streaming == (published is not None), "后台未发布")
    require(stress == (second is not None), "第二座岛发布状态错误")
    require(scene["resident_chunks"] == 162_172 + ready * 817_616, "终点源块数量不符")
    if live:
        ids = [10002, 10003, 10000, 10001] if stress else [10000]
        for name, expected in [("request", ids), ("started", ids), ("cancelled", ids[:-2]),
                               ("retired", ids[:-2]), ("ready", ids[1:] if stress else ids)]:
            require([v for _, v in events[name]] == expected, f"{name} 事件不符")
        require(rejects == int(stress) and active is pending is cancelling is None, "请求未收敛")
        if stress:
            require(events["request"][:2] == [(8, 10002), (14, 10003)] and events["cancelled"][0][0] == 12
                    and frames[events["cancelled"][1][0]]["gpu_scene"]["stream_waves"] == 8, "取消时序不符")
        else:
            require(events["request"] == events["started"] == [(30, 10000)], "未在航行中按时发起任务")
        print(mode, events, "first_wave", first_wave, "second_publish", second,
              "host_ms", timings(r["load"]["host_ns"] for r in frames))
        for entity, final_tick in [(10000, published), (10001, second)]:
            if final_tick is None:
                continue
            request_tick = next(t for t, i in events["request"] if i == entity)
            plan_tick = next(t for t, i in events["ready"] if i == entity)
            start_ns = frames[request_tick]["logical_done_offset_ns"]
            final = frames[final_tick]
            print(entity, "request_logic_to_draw_ms", round((final["endpoint_offset_ns"] - start_ns) / 1e6, 3),
                  "generation_ms", round(frames[plan_tick]["island_generation_ns"] / 1e6, 3),
                  "plan_ms", round(frames[plan_tick]["island_plan_ns"] / 1e6, 3),
                  "publish_prepare_ms", round(final["gpu_prepare_host_ns"] / 1e6, 3))
        print("original_interval_ms", timings(r["frame_interval_ns"] for r in frames[:361]),
              "original_prepare_ms", timings(r["gpu_prepare_host_ns"] for r in frames[:361]))
    exact = [e["first_draw_endpoint_at_exact_revision"] for e in end["applied_edits"]]
    require(all(e and not e["ticks_after_edit"] for e in exact), "编辑当帧未呈现对应版本")
    print(path, header["mode"], "depth", header["gpu_wave_depth"], "waves", waves, "publish", published,
          "warmup_ms", round(end["warmup"]["elapsed_ns"] / 1e6, 2),
          "interval_ms", timings(r["frame_interval_ns"] for r in frames),
          "prepare_ms", timings(r["gpu_prepare_host_ns"] for r in frames),
          "edit_ms", timings(e["ns_after_logic"] for e in exact),
          "work_B", scene["peak_work_bytes"], "geometry_B", scene["peak_geometry_bytes"])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("用法：python3 scripts/check-gs0-stream.py <百艇完整航线.jsonl> ...（毫秒：p50/p95/max）")
    for filename in sys.argv[1:]:
        check(Path(filename))
