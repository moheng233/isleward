"""Verify staged placement, dismantling and damage replays without sampling pixels."""
import argparse
import json
from pathlib import Path


def check(path):
    with path.open(encoding="utf-8") as source:
        header, *frames, end = map(json.loads, source)
    tick = "header"

    def require(condition, message):
        if not condition:
            raise ValueError(f"{path} [{tick}]: {message}")

    start, due = 90, 120
    require(header["placement"] == dict(start=start, due=due, cell=[0, 4, 31])
            and header["simulation_tick_hz"] == 60 and header["initial_logical_revision"] == 1
            and not header["stream_island"] and not header["gpu_gate"], "不是定刻放置实验")
    require(end["status"] == "complete" and end["last_submission_completed"]
            and not end["surface_skips"] and not end["capture_error"]
            and len(frames) == end["measured_frames"] == header["requested_frames"] == 361,
            "未完整收尾")
    schedule = [(start, due, "place_voxel")]
    expected_captures = [89, 90, 96, 105, 119, 120, 121, 150]
    if "removal" in header:
        removal = header["removal"]
        if removal["event"] == "dismantle_voxel":
            schedule.append((150, 180, "dismantle_voxel"))
            expected_captures = [120, 149, 150, 158, 165, 179, 180, 181]
        else:
            schedule.append((150, 210, "destroy_voxel"))
            expected_captures = [149, 150, 165, 170, 185, 190, 209, 210]
        require(removal == dict(zip(("start", "due", "event"), schedule[-1])), "移除时长错误")
    require(header["scripted_edits"] == [dict(tick=d, event=name) for _, d, name in schedule],
            "计划与动作不符")
    captures = [f["tick"] for f in frames if f["enqueued_capture"]]
    require(captures == header["capture_ticks"] and (not captures or
            (captures == expected_captures
             and end["capture_status"] == "enqueued_copies_written")), "捕获集合错误")
    ready, visible = {}, {}
    prev = end["warmup"]["gpu_scene"]
    for tick, f in enumerate(frames):
        p, g = f["placement"], f["gpu_scene"]
        start, due, name = schedule[-1] if tick >= schedule[-1][0] else schedule[0]
        committed = tick >= due
        base = 1 if name == "place_voxel" else 2
        require(f["tick"] == tick and p["occupied"] == (base + committed == 2)
                and f["ship_logical_revision"] == base + committed
                and f["edit_event"] == (name if tick == due else None), "权威时序或占用错误")
        active = start <= tick < due
        require(p["preview"] == active, "动作时长改变")
        if "removal" in header or "action" in p:
            require(p["action"] == (name if active else None), "动画类型错误")
            t = min(1, ((tick - start) % 20) / 13)
            red = 1 - 3*t*t + 2*t*t*t if active and name == "destroy_voxel" else 0
            require(abs(p["flash"] - red) < 1e-6, "红闪缺失或错时")
        if p["held"]:
            ready.setdefault(name, tick)
        if f["ship_geometry_revision"] == base + 1:
            visible.setdefault(name, tick)
        require(name not in visible or committed, "提前显示候选")
        require(f["ship_geometry_revision"] == base + (name in visible)
                and g["publication_count"] == base + (name in visible)
                and p["syncing"] == (committed and name not in visible)
                and f["latest_geometry_published"] == (not p["syncing"]), "发布或同步标记错误")
        require(p["held"] == (name in ready and tick < due)
                and (not p["held"] or (tick >= start and g["stream_geometry_bytes"] > 0))
                and (name not in ready or not committed or visible.get(name) == due), "提前就绪候选未保留或错过到期切换")
        delta = f["compile_delta"]
        require(delta["compile_waves"] == g["stream_waves"] - prev["stream_waves"] == int(tick == start)
                and delta["chunks"] == (142 if tick == start else 0)
                and not f["compile_host_delta"]["compile_waits"], "预编译缺失、重复派发或阻塞")
        require(not g["cumulative_compile"]["faults"] and not g["last_gpu_fault_bits"]
                and g["peak_work_bytes"] < 128 << 20 and g["peak_geometry_bytes"] <= 256 << 20,
                "编译失败或超预算")
        prev = g
    require(not prev["stream_geometry_bytes"] and prev == end["final_gpu_scene"]
            and len(end["applied_edits"]) == len(schedule) == len(visible), "未完成全部发布")
    results = []
    for base, ((start, due, name), event) in enumerate(zip(schedule, end["applied_edits"]), 1):
        exact = event["first_draw_endpoint_at_exact_revision"]
        seen = visible[name]
        elapsed = frames[seen]["endpoint_offset_ns"] - frames[due]["logical_done_offset_ns"]
        require(event["tick"] == due and event["event"] == name and event["previous_logical_revision"] == base
                and event["logical_revision"] == base + 1 == exact["ship_geometry_revision"]
                and exact["tick"] == seen and exact["ns_after_logic"] == elapsed >= 0, "首个正确画面端点错误")
        results.append(dict(action=name, preview=start, held=ready.get(name), commit=due, visible=seen,
                            late_ticks=seen - due, commit_to_endpoint_ms=elapsed / 1e6,
                            commit_chunks=frames[due]["compile_delta"]["chunks"],
                            candidate_B=max(f["gpu_scene"]["stream_geometry_bytes"] for f in frames[start:seen+1])))
    return dict(file=str(path), endpoint=header["endpoint"], edits=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for file in parser.parse_args().files:
        print(json.dumps(check(file)))
