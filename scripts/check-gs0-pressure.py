"""T8.1 固定百艇基线。每份完整证据输出一行 JSON；时间分位为 p50/p95/p99/max。"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


ACTIVE = 600
END = ACTIVE + 60
# T8.1 只测现有宏页路径；独立清点见 pressure_baseline_counts_nonempty_chunks_in_the_two_draw_pages。
COUNTS = {1: (74, 142), 10: (335, 668), 32: (989, 1976), 33: (1020, 2036), 100: (3005, 6010)}
PATTERNS = ("Local", "Spread", "Seam")
MIB = 1 << 20


def ms(samples):
    values = sorted(samples)
    return [round(values[math.ceil(len(values) * p / 100) - 1] / 1e6, 3)
            for p in (50, 95, 99, 100)]


def cost(frames):
    # Host scopes include both foreground and background. Keep the two groups
    # separate; do not subtract or add percentiles to estimate GPU time.
    if not frames:
        return None
    return dict(frames=len(frames),
                interval_ms=ms(f["frame_interval_ns"] for f in frames),
                prepare_ms=ms(f["gpu_prepare_host_ns"] for f in frames),
                feedback_ms=ms(f["endpoint_offset_ns"] - f["logical_done_offset_ns"] for f in frames),
                compile_host_ms={key: ms(f["compile_host_delta"][f"cpu_{key}_ns"] for f in frames)
                                 for key in ("pack", "upload_encode", "submit", "poll", "wait", "consume_compact")})


def check(path):
    with path.open(encoding="utf-8") as source:
        records = list(map(json.loads, source))
    if len(records) < 2 or records[-1].get("record") != "run_end":
        raise ValueError(f"{path}: 缺少完整的 run_end，不能统计正在写入的证据")
    h, *frames, end = records
    tick = "header"

    def require(ok, reason):
        if not ok:
            raise ValueError(f"{path} [{tick}]: {reason}")

    cfg = h["pressure"]
    n, pattern = cfg["craft"], cfg["pattern"]
    gated, live = h["gpu_gate"], h["stream_island"]
    precise = h.get("precise_edits", False)
    require(type(precise) is bool and not (gated and precise), "精确路径不能冒充 Gate")
    require(h["record"] == "run_start" and h["frontend"] == "gpu_compiled" and h["fleet"] == 100
            and h["scene_fingerprint_fnv1a64"] == "8e13a562642ae303" and h["simulation_tick_hz"] == 60
            and h["output_px"] == [2560, 1440] and h["initial_logical_revision"] == 1
            and h["gpu_input"] == "packed" and h["gpu_workspace"] == "bounded"
            and h["gpu_wave_depth"] == 2 and h["island_mode"] == ("Live" if live else "Off"), "非固定基线")
    require(n in COUNTS and pattern in PATTERNS and cfg["voxels_per_craft"] == 16
            and (cfg["first"], cfg["last"]) == (1, ACTIVE) and not h["scripted_edits"], "编辑配置不符")
    require(end["record"] == "run_end" and end["status"] == "complete" and end["last_submission_completed"]
            and not end["error"] and not end["surface_skips"] and end["warmup"]["initial_snapshot_ready"]
            and h["full_last_tick"] == end["last_tick"] == END
            and h["requested_frames"] == end["measured_frames"] == len(frames) == END + 1, "不完整、跳帧或失败")
    require([e["tick"] for e in end["applied_edits"]] == list(range(1, ACTIVE + 1)), "编辑时序不符")
    captured = [f["tick"] for f in frames if f["enqueued_capture"]]
    require(not end["capture_error"] and captured == h["capture_ticks"] and
            ((not captured and h["capture_mode"] == "disabled") or
              (captured == [0, 119, 120, 121, 360, 599, 600, END] and
               h["capture_mode"] in ("edit_pressure", "edit_pressure_reverse") and
              end["capture_status"] == "enqueued_copies_written")), "抓帧不完整")
    prev = end["warmup"]["gpu_scene"]
    require(prev["resident_entities"] == 101 and prev["resident_chunks"] == 162_172
            and not any(prev[k] for k in ("stream_waves", "gate_submitted", "gate_confirmed", "gate_fallbacks")),
            "暖机状态错误")
    fb = Counter()
    ready = published = None
    chunks = affected = background = waits = wait_ns = foreground_waves = 0
    batches = 1 if precise else n * (2 if pattern == "Seam" else 1)
    needed = n * (1 if pattern == "Local" else 2)
    compact = {}
    prior_endpoint = None
    for tick, f in enumerate(frames):
        editing = 1 <= tick <= ACTIVE
        g, p, d, host = f["gpu_scene"], f["pressure"], f["compile_delta"], f["compile_host_delta"]
        version = 1 + min(tick, ACTIVE)
        event = ("roof_cut" if tick % 2 else "roof_repair") if editing else None
        require(f["record"] == "frame" and f["tick"] == tick and f["edit_event"] == event
                and f["latest_geometry_published"] and f["ship_logical_revision"] == f["ship_geometry_revision"] == version,
                "绘制目标落后或脚本错位")
        require((p["entities"], p["voxels"], p["affected_chunks"]) ==
                ((n, n * 16, needed) if editing else (0, 0, 0)), "实际修改量或必要块数错误")
        at, done = f["endpoint_offset_ns"], f["logical_done_offset_ns"]
        require(at >= done >= (prior_endpoint or 0) and f["frame_interval_ns"] ==
                (at - prior_endpoint if tick else None), "端点时序错误")
        prior_endpoint = at
        if editing:
            e = end["applied_edits"][tick - 1]
            exact = e["first_draw_endpoint_at_exact_revision"]
            require(e["event"] == event and e["previous_logical_revision"] == version - 1
                    and e["logical_revision"] == version and e["logical_done_offset_ns"] == done
                    and exact and exact["tick"] == tick and not exact["ticks_after_edit"]
                    and exact["ship_geometry_revision"] == version and exact["endpoint_offset_ns"] == at
                    and exact["ns_after_logic"] == at - done, "当帧编辑证据不完整")
        for delta, key in ((d, "cumulative_compile"), (host, "cumulative_compile_host")):
            require(all(g[key][k] - prev[key][k] == v >= 0 for k, v in delta.items()), "编译计数差分错误")
        require(not g["cumulative_compile"]["faults"] and not g["last_gpu_fault_bits"], "编译故障")

        load = f["load"]
        request = 10000 if live and tick == 30 else None
        require(load["request"] == load["started"] == request and not load["cancelled"] and not load["rejected"],
                "预期仅第 30 刻启动大岛")
        if load["ready"] is not None:
            require(live and ready is None and tick > 30 and load["ready"] == 10000
                    and f["island_source_voxels"] == 355_311_360 and f["island_generation_ns"] > 0
                    and f["island_plan_ns"] > 0, "后台源快照不符")
            ready = tick
        building = ready is not None and published is None
        require(load["compiling"] == (10000 if building else None), "后台目标错位")
        waves = g["stream_waves"] - prev["stream_waves"]
        sb, sc = p["stream_batches"], p["stream_chunks"]
        require(0 <= waves <= int(building) and waves <= sb <= 32 * waves and sb <= sc <= 1024 * sb,
                "后台批次/块数越界")
        background += sc
        if f["island_revision"] is not None and published is None:
            require(building and ready < tick and not waves and background == 817_616, "大岛未完整编译即发布")
            published = tick
        resident = int(published is not None)
        require(f["island_revision"] == (1 if resident else None) and g["resident_entities"] == 101 + resident
                and g["resident_chunks"] == 162_172 + resident * 817_616, "驻留目录错误")
        fg = d["chunks"] - sc
        fw = d["compile_waves"] - waves
        require(d["batches"] - sb == batches * editing and math.ceil(batches / 32) * editing <= fw <= batches * editing
                and fg == (needed if precise else COUNTS[n][int(pattern == "Seam")]) * editing, "前台编译量错误")
        chunks += fg
        foreground_waves += fw
        affected += p["affected_chunks"]

        sent = g["gate_submitted"] - prev["gate_submitted"]
        fell = g["gate_fallbacks"] - prev["gate_fallbacks"]
        pending = g["gate_submitted"] - g["gate_confirmed"]
        require(sent in (0, 1) and fell in (0, 1) and sent + fell == int(gated and editing)
                and g["gate_confirmed"] - prev["gate_confirmed"] in (0, 1) and pending in (0, 1)
                and (not editing or pending == sent) and p["unconfirmed_entities"] == n * pending
                and bool(g["gate_geometry_bytes"]) == bool(pending)
                and g["publication_count"] + pending == version + resident, "设备回执、积压或发布计数错误")
        require(bool(p["fallback"]) == bool(fell) and (not sent or (fw == 1 and batches <= 32)), "回退证据不符")
        if fell:
            require(p["fallback"] in ("BatchLimit", "WaveBytes", "BindingLimit", "WorkBudget", "GeometryBudget",
                                      "Isolated", "WaveDepth") and (p["fallback"] != "BatchLimit" or batches > 32),
                    "未知或不可能的回退原因")
            fb[p["fallback"]] += 1
        if editing and not sent and not building:
            # 完整同步前台，且无后台波次收尾：图元差值即该候选的紧凑记录数。
            size = 16 * sum(g["validated_output"][k] - prev["validated_output"][k] for k in ("quads", "slopes"))
            require(size > 0 and compact.setdefault(event, size) == size, "同一输入的紧凑候选量不一致")
        live_bytes = sum(g[k] for k in ("geometry_bytes", "gate_geometry_bytes", "trim_geometry_bytes", "stream_geometry_bytes"))
        peak = f["compile_prepare_peaks"]
        require(max(prev["peak_geometry_bytes"], live_bytes) <= g["peak_geometry_bytes"] <= 256 * MIB
                and max(prev["peak_work_bytes"], peak["work_bytes"]) <= g["peak_work_bytes"] < 128 * MIB
                and peak["compile_waves_in_flight"] <= g["peak_compile_waves_in_flight"] <= 2, "超预算或低报峰值")
        require(editing or not host["compile_waits"], "停手后仍显式等待")
        require(host["compile_waits"] or not host["cpu_wait_ns"], "无等待调用却记录了等待耗时")
        if sent:
            require(host["compile_waits"] <= g["gate_confirmed"] - prev["gate_confirmed"],
                    "设备选版时等待了非前驱事务")
        waits += host["compile_waits"]
        wait_ns += host["cpu_wait_ns"]
        prev = g

    require(live == (published is not None) and (not live or ready <= ACTIVE), "后台岛未在压力期间开始构建或未发布")
    require(prev == end["final_gpu_scene"] and not pending and not prev["trim_geometry_bytes"]
            and not prev["stream_geometry_bytes"] and prev["gate_confirmed"] + sum(fb.values()) == gated * ACTIVE,
            "收尾未核销")
    edits = frames[1:ACTIVE + 1]
    elapsed_ns = sum(f["frame_interval_ns"] for f in edits)
    require(elapsed_ns > 0, "编辑区间时钟未推进")
    ack = next(f["tick"] - ACTIVE for f in frames[ACTIVE:] if not f["pressure"]["unconfirmed_entities"])
    return dict(file=str(path), mode=h["mode"], craft=n, pattern=pattern, gate=gated, island=live, precise=precise,
                device=h["device"]["name"], backend=h["device"]["backend"], capture=bool(captured),
                endpoint=h["endpoint"], build=h["build"], origin=h["origin_meters"], capture_mode=h["capture_mode"],
                batches_per_tick=batches, foreground_waves=foreground_waves,
                edit_tick_hz=round(ACTIVE * 1e9 / elapsed_ns, 3),
                edited_voxels=n * ACTIVE * 16, affected_chunks=affected,
                compiled_chunks=chunks, amplification=round(chunks / affected, 3), stream_chunks=background,
                island_ready=ready, island_publish=published, gate_confirmed=prev["gate_confirmed"], fallbacks=dict(fb),
                waits=waits, wait_ms=round(wait_ns / 1e6, 3), peak_pending=max(f["pressure"]["unconfirmed_entities"] for f in frames),
                draw_lag_ticks=0, host_settle_ticks=ack, peak_work_B=prev["peak_work_bytes"],
                edit_work_B=max(f["compile_prepare_peaks"]["work_bytes"] for f in edits),
                peak_geometry_B=prev["peak_geometry_bytes"], gate_candidate_B=max(f["gpu_scene"]["gate_geometry_bytes"] for f in edits),
                sync_candidate_B=max(compact.values(), default=0),
                **cost(edits), logic_ms=ms(f["logic_ns"] for f in edits),
                with_stream_dispatch=cost([f for f in edits if f["pressure"]["stream_batches"]]),
                next_interval_ms=ms(f["frame_interval_ns"] for f in frames[2:ACTIVE + 2]))


def check_matrix(rows):
    expected = {(n, pattern, gated, live) for pattern in PATTERNS for gated in (False, True)
                for live in (False, True) for n in ((100,) if live else COUNTS)}
    seen = set()
    pairs = {}
    for r in rows:
        key = r["craft"], r["pattern"], r["gate"], r["island"]
        if key not in expected or key in seen:
            raise ValueError(f"重复或非预期样本：{key}")
        seen.add(key)
        if r["capture"] or r["build"] != "release" or any(r[k] != rows[0][k] for k in
                ("device", "backend", "mode", "origin", "endpoint")):
            raise ValueError(f"运行环境不一致或含抓帧：{key}")
        # 除工作负载维度外，路径与后台开关不能改变前台提交量。
        if pairs.setdefault(key[:2], r["compiled_chunks"]) != r["compiled_chunks"]:
            raise ValueError(f"前台重编总数不一致：{key}")
    if expected != seen:
        raise ValueError(f"缺失样本：{sorted(expected - seen)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", action="store_true", help="要求同环境的完整 36 组 release 对照，不含抓帧")
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    results = [check(path) for path in args.files]
    if args.matrix:
        check_matrix(results)
    for row in results:
        print(json.dumps(row, ensure_ascii=False))
