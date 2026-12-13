"""Check the 100-craft staged replay, not the image pixels. Times use host endpoints."""
import argparse
import json
import math
from pathlib import Path


def schedule(i):
    # start, deadline, action (1 place / 2 dismantle / 3 destroy), cancelled at
    yield 60, 90, 1, None
    if i % 12 == 3:
        yield 120, 150, 2, 130
        yield 130, 190, 3, None
    else:
        yield 120, 180 if i % 3 == 1 else 150, (2, 3, 1)[i % 3], None
    yield 210, 240, 2 if i % 3 == 2 else 1, None
    yield 270, 330, 3, None


def check(path):
    with path.open(encoding='utf-8') as source:
        h, *frames, end = map(json.loads, source)
    tick = 'header'

    def require(ok, message):
        if not ok:
            raise ValueError(f'{path} [{tick}]: {message}')

    mode = h['fleet_orders']['mode']
    prebuild = mode != 'Sync'
    require(mode in ('Sync', 'Burst', 'Paced') and h['fleet_orders']['craft'] == 100
            and h['fleet_orders']['cells'] == 16 and h['simulation_tick_hz'] == 60
            and not h['gpu_gate'] and not h['stream_island'], '错误的回放配置')
    require(len(frames) == end['measured_frames'] == h['requested_frames'] == 361
            and end['status'] == 'complete' and end['last_submission_completed']
            and not end['surface_skips'] and not end['capture_error'], '缺帧或未收尾')
    captures = [f['tick'] for f in frames if f['enqueued_capture']]
    require(captures == h['capture_ticks'] and (not captures or
            (captures == [59, 75, 90, 135, 150, 270, 325, 330]
             and end['capture_status'] == 'enqueued_copies_written')), '关键帧集合不符')
    prev = end['warmup']['gpu_scene']
    schedules = [list(schedule(i)) for i in range(100)]
    ready = {}
    lead = []
    due_frames = []
    commits = waits = batches = chunks = waves = 0
    for tick, f in enumerate(frames):
        g, d = f['gpu_scene'], f['compile_delta']
        rows = f['fleet_orders']['rows']
        require(f['tick'] == tick and len(rows) == 100 and f['latest_geometry_published'],
                '时序错误、漏艇或逾期')
        active = switches = 0
        for i, (identity, cpu, gpu, action, deadline, held, commit) in enumerate(rows):
            expected = 1
            event = current = due = 0
            for start, at, op, cancel in schedules[i]:
                if start <= tick < (cancel or at):
                    current, due = op, at
                if cancel is None and tick >= at:
                    expected += 1
                    if tick == at:
                        event = op
                        if prebuild:
                            require((i, at) in ready, f'艇 {i} 未提前就绪')
                            lead.append(at - ready[i, at])
            require(identity == (1 if i == 0 else i + 2) and cpu == gpu == expected
                    and (action, deadline, commit) == (current, due, event),
                    f'艇 {i} 身份、动作、截止或版本错误')
            if held:
                require(prebuild and current and tick not in (60, 120, 210, 270)
                        and not (tick == 130 and i % 12 == 3), f'艇 {i} 复用过期候选')
                ready.setdefault((i, due), tick)
            require(held == int((i, due) in ready), f'艇 {i} 待命候选丢失')
            active += bool(current)
            switches += bool(event)
        require(active == f['fleet_orders']['instances'] and rows[0][1] == f['ship_logical_revision']
                and rows[0][2] == f['ship_geometry_revision'], '实例数或旗舰证据不符')
        require(g['publication_count'] == prev['publication_count'] + bool(switches)
                and not g['last_gpu_fault_bits'] and not g['cumulative_compile']['faults']
                and g['peak_work_bytes'] < 128 << 20 and g['peak_geometry_bytes'] <= 256 << 20,
                '发布计数、故障或预算错误')
        if switches:
            commits += switches
            due_frames.append(tick)
        wait = f['compile_host_delta']['compile_waits']
        if prebuild:
            require(d['compile_waves'] == g['stream_waves'] - prev['stream_waves'] <= 1
                    and d['batches'] <= 32 and not wait, '超波次或阻塞')
            require(not switches or not d['batches'], '到期仍在编译')
        else:
            require(not g['stream_waves'] and d['batches'] == 2 * switches, '同步对照不符')
        require(not any(row[5] for row in rows) or g['stream_geometry_bytes'], '待命几何未计费')
        for k in ('batches', 'chunks', 'compile_waves'):
            require(g['cumulative_compile'][k] - prev['cumulative_compile'][k] == d[k], '计量不一致')
        waits += wait
        batches += d['batches']
        chunks += d['chunks']
        waves += d['compile_waves']
        prev = g
    require(prev == end['final_gpu_scene'] and not prev['stream_geometry_bytes'] and commits == 400
            and due_frames == [90, 150, 180, 190, 240, 330], '发布未完成或资源未收回')
    # Two macro-pages per craft. Withdrawal can occur before either page is dispatched.
    require(800 <= batches <= (818 if prebuild else 800), '重复编译或缺批')
    intervals = sorted(f['frame_interval_ns'] for f in frames[1:])
    starts = [60, 120, 130, 210, 270]

    def ms(ns):
        return round(ns / 1e6, 3)

    def delay(t):
        return ms(frames[t]['endpoint_offset_ns'] - frames[t]['logical_done_offset_ns'])

    return dict(file=str(path), mode=mode, endpoint=h['endpoint'], commits=commits,
                min_lead=min(lead, default=None), batches=batches, chunks=chunks, waves=waves,
                waits=waits, candidate_B=max(f['gpu_scene']['stream_geometry_bytes'] for f in frames),
                work_B=prev['peak_work_bytes'], geometry_B=prev['peak_geometry_bytes'],
                commit_ms=[delay(t) for t in due_frames],
                start_interval_max_ms=ms(max(frames[t]['frame_interval_ns'] for t in starts)),
                start_logic_max_ms=ms(max(frames[t]['logic_ns'] for t in starts)),
                start_prepare_max_ms=ms(max(frames[t]['gpu_prepare_host_ns'] for t in starts)),
                interval_p50_p95_p99_max_ms=[ms(intervals[math.ceil(len(intervals) * q) - 1])
                                            for q in (.5, .95, .99, 1)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', type=Path, nargs='+')
    for file in parser.parse_args().files:
        print(json.dumps(check(file)))
