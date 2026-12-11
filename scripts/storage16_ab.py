#!/usr/bin/env python3
"""串行启动真实全岛 Release；从原始 JSONL 复核计数、签名和分位数。无第三方包。"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EDITS = ("scatter_hole", "same_leaf_brush", "runway_3782", "batch_build")
SCANS = {"six_neighbors": 8192 * 6, "wide_x_major": 512 * 256 * 24 + 4 * 72 * 96 * 24}
M16 = ("expand_ns", "seal_ns", "directory_ns", "expanded_chunks", "copied_payload_bytes",
       "workspace_bytes", "compared_bricks", "sealed_chunks", "sealed_payload_bytes", "packed_bytes",
       "root_copies", "sector_copies", "region_copies")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def quantiles(a):
    a = sorted(a)
    n = len(a)
    check(n > 0, "无分位数样本")
    return {f"p{p}": a[(n * p + 99) // 100 - 1] for p in (50, 95, 99)}


def singleton(rows, kind):
    matching = [r for r in rows if r["type"] == kind]
    check(len(matching) == 1, f"{kind} 行数 {len(matching)} != 1")
    return matching[0]


def verify(path, layout, retain, rounds, warmup, scans):
    blob = path.read_bytes()
    rows = [json.loads(line) for line in blob.splitlines()]
    cfg = singleton(rows, "config")
    check(rows[0] == cfg and cfg["schema"] == 1 and cfg["seed"] == 24301 and cfg["metered_system_allocator"] is True
          and cfg["debug_assertions"] is False, "不是预期的插桩 release 配置")
    check([cfg[k] for k in ("layout", "retain", "rounds", "warmup", "scan_reps")] == [layout, retain, rounds, warmup, scans], "子进程参数不同")
    fixture = singleton(rows, "fixture")
    check(fixture["old_blocks"] == [20742, 24, 24, 24, 24] and fixture["occupied_voxels"][0] == 355311360,
          "非固定岛与四架飞机")
    check(len(fixture["probe_hashes_u64"]) == 5 and len(fixture["occupied_voxels"]) == 5, "缺实体输入")
    heap = singleton(rows, "heap_baseline")
    check(heap["initial_store_requested_bytes"] + heap["excluded_live_requested_bytes"] == heap["process_live_requested_bytes"], "初始 heap 分解不闭合")
    cold = [r for r in rows if r["type"] == "cold_retained"]
    check([(r["phase"], r["world_roots"]) for r in cold] == [("initial", 1), ("final_with_history", 1 + retain)], "冷清点缺失/不完整")
    census = [r for r in rows if r["type"] == "census16"]
    if layout != "legacy":
        check(singleton(rows, "import")["source_dropped_before_measure"], "候选计时前未释放旧源")
        check([r["entity_id"] for r in census] == list(range(1, 6)), "候选缺实体")
        check([census[0][k] for k in ("sectors", "occupied_chunks", "uniform_chunks", "mixed_chunks", "mixed_bricks", "occupied_voxels")]
              == [316, 115664, 43044, 72620, 1513968, 355311360], "岛静态 census 不一致")
        check(singleton(rows, "island_payload")["mixed_payload_bytes"] == (72620 * 8192 if layout == "dense" else 1513968 * 128), "岛纯载荷未复现")
        check([r["occupied_voxels"] for r in census] == fixture["occupied_voxels"], "候选实体占用错误")
    else:
        check(not census and all("legacy_chunk_lease_requested_bytes" in r for r in cold), "旧模型被当成 16³ 计费")
    edits = [r for r in rows if r["type"] == "edit"]
    n = (rounds + warmup) * len(EDITS)
    check(len(edits) == n, f"缺编辑行：{len(edits)} != {n}")
    retirements = []
    revisions = [1] * 5
    signature = [fixture["old_blocks"], fixture["occupied_voxels"], fixture["probe_hashes_u64"], fixture["corpus_input_hash"]]
    sig_keys = ("phase", "workload", "round", "tx", "entity_id", "base", "target", "input_hash", "writes",
                "before_hash", "content_hash", "oracle_dirty_hash", "dirty_chunks16", "dirty_bricks", "dirty_blocks32")
    for i, r in enumerate(edits):
        rnd, kind = divmod(i, len(EDITS))
        name = EDITS[kind]
        ent = 1 + rnd % 4 if kind == 1 else 0
        check((r["workload"], r["phase"], r["round"], r["tx"], r["entity_id"], r["base"], r["target"])
              == (name, "warmup" if rnd < warmup else "sample", rnd, i + 1, ent + 1, revisions[ent], revisions[ent] + 1), f"编辑次序/版本错误 {i}")
        revisions[ent] += 1
        check(r["writes"] == (1, 512, 3782, 49152)[kind] and r["retained_old"] == min(i + 1, retain), f"写入数/版本保留错误 {i}")
        if kind == 2:
            check([r[k] for k in ("dirty_chunks16", "dirty_bricks", "dirty_blocks32")] == [16, 256, 4], f"薄面脏集不符 {i}")
        check(r["request_to_publish_ns"] == r["begin_write_ns"] + r["publish_ns"], f"发布时钟不闭合 {i}")
        check(r["request_peak_store_requested_bytes"] >= r["steady_store_requested_bytes"] > 0, f"heap 高水反转 {i}")
        m = r["metrics16"]
        if layout == "legacy":
            check(m is None, "旧模型不得伪造候选分段")
        else:
            check(all(isinstance(m.get(k), int) and m[k] >= 0 for k in M16), f"缺少 16³ 原始分段 {i}")
            check(m["sealed_chunks"] == r["dirty_chunks16"], f"净叶数与封存不符 {i}")
        drop = r["retired_before_request"]
        check((drop is None) == (i < retain), f"退休深度不符 {i}")
        if drop is not None:
            retirements.append(drop)
        signature.append([r[k] for k in sig_keys])
    retirements.extend(r for r in rows if r["type"] == "drain")
    check([r["tx_being_preserved"] for r in retirements] == list(range(1, n + 1)), "旧快照未依序全部验证/释放")
    latency = [r for r in rows if r["type"] == "latency"]
    check([r["workload"] for r in latency] == list(EDITS), "缺少工作负载摘要")
    measured = [r for r in edits if r["phase"] == "sample"]
    workload = {}
    for kind, name in enumerate(EDITS):
        selected = [r for r in measured if r["workload"] == name]
        check(len(selected) == rounds and latency[kind]["samples"] == rounds, f"{name} 原始样本数不符")
        fields = ("request_to_publish_ns", "begin_write_ns", "publish_ns", "alloc_calls", "alloc_requested_bytes")
        stats = {k: quantiles([r[k] for r in selected]) for k in fields}
        for p in (50, 95, 99):
            check(stats["request_to_publish_ns"][f"p{p}"] == latency[kind][f"p{p}_ns"], f"{name} p{p} 不符")
        if layout != "legacy":
            stats["metrics16"] = {k: quantiles([r["metrics16"][k] for r in selected]) for k in M16}
        # 归到被保留基线所属事务，而非触发队首出队的后续请求。
        dr = [retirements[r["tx"] - 1] for r in selected]
        stats["retire_base_drop_ns"] = quantiles([r["drop_ns"] for r in dr])
        stats["retire_base_released_bytes"] = quantiles([r["released_bytes"] for r in dr])
        workload[name] = dict(samples=rounds, **stats)
    scan_stats = {}
    scan_rows = [r for r in rows if r["type"] == "scan"]
    check([(r["rep"], r["workload"]) for r in scan_rows] == [(i, k) for i in range(scans) for k in SCANS], "扫描顺序/样本数不符")
    for name, reads in SCANS.items():
        sr = [r for r in scan_rows if r["workload"] == name]
        check(len({r["content_hash"] for r in sr}) == 1 and all(r["reads"] == reads and r["ns"] > 0 for r in sr), f"{name} 非同一完整扫描")
        scan_stats[name] = {"samples": scans, "reads_per_scan": reads, "ns": quantiles([r["ns"] for r in sr]),
                            "million_reads_per_sec": scans * reads * 1000 / sum(r["ns"] for r in sr), "content_hash": sr[0]["content_hash"]}
        signature.append([name, reads, sr[0]["content_hash"]])
    final = singleton(rows, "complete")
    check(rows[-1] == final and [final[k] for k in ("verified_edits", "verified_retirements", "verified_scans", "corpus_input_hash")]
          == [n, n, 2 * scans, fixture["corpus_input_hash"]], "无完整成功尾标/旧版验证计数不符")
    check(final["steady_multiversion_peak_requested_bytes"] == max(r["steady_store_requested_bytes"] for r in measured)
          and final["request_transient_peak_requested_bytes"] == max(r["request_peak_store_requested_bytes"] for r in measured), "原始高水与摘要不符")
    if layout != "legacy":
        check(cold[0]["tree_requested_bytes"] == heap["initial_store_requested_bytes"]
              and cold[1]["tree_requested_bytes"] == edits[-1]["steady_store_requested_bytes"], "首末树去重与独立分配器实测不闭合，不能据此报告持有成本")
        for r in cold:
            check(r["tree_directory_bytes"] + r["tree_leaf_bytes"] == r["tree_requested_bytes"] and
                  r["tree_directory_allocations"] + r["tree_leaf_allocations"] == r["tree_allocations"], "树分项不闭合")
    oracle = digest(json.dumps(signature, separators=(",", ":")).encode())
    return {"raw_sha256": digest(blob), "oracle_signature": oracle, "fixture": fixture, "heap_baseline": heap,
            "cold_retained": cold, "memory": final, "workloads": workload, "scans": scan_stats, "census16": census}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=ROOT / "target/release/examples/storage16_ab")
    p.add_argument("--out", type=Path, required=True, help="必须是尚不存在的输出目录")
    p.add_argument("--layouts", default="legacy,dense,sparse", help="顺序即执行顺序，例如 sparse,dense")
    p.add_argument("--retains", default="1,3,6")
    p.add_argument("--rounds", type=int, default=120, help="每项编辑负载的正式样本数")
    p.add_argument("--warmup", type=int, default=2, help="相同固定序列的预热轮数，不计分位数")
    p.add_argument("--scan-reps", type=int, default=5)
    p.add_argument("--compare", type=Path, help="另一次同二进制/同参数的 summary.json；复核同输入输出，再作性能对照")
    a = p.parse_args()
    layouts = a.layouts.split(",")
    retains = [int(x) for x in a.retains.split(",")]
    check(len(set(layouts)) == len(layouts) and set(layouts) <= {"legacy", "dense", "sparse"}, "layouts 无效/重复")
    check(len(set(retains)) == len(retains) and set(retains) <= {1, 3, 6}, "retains 无效/重复")
    check(1 <= a.rounds <= 4096 and 0 <= a.warmup <= 256 and 1 <= a.scan_reps <= 1024 and (a.warmup + a.rounds) * 4 >= max(retains), "轮数或深度无效")
    binary = a.binary.resolve(strict=True)
    bin_hash = digest(binary.read_bytes())
    signature = None
    if a.compare:
        other = json.loads(a.compare.read_text())
        check(other["ok"] and other["binary_sha256"] == bin_hash and [other[k] for k in ("rounds", "warmup", "scan_reps")]
              == [a.rounds, a.warmup, a.scan_reps], "复跑不是同一二进制/轮数/已通过结果")
        signature = other["oracle_signature"]
    a.out.mkdir(parents=True, exist_ok=False)
    summary = dict(schema=1, ok=False, purpose="functional_smoke_not_performance_baseline" if a.rounds == 1 else "measurement",
                   host=platform.platform(), machine=platform.machine(), binary=str(binary), binary_sha256=bin_hash,
                   seed=24301, rounds=a.rounds, warmup=a.warmup, scan_reps=a.scan_reps, order=[(l, r) for r in retains for l in layouts],
                   compare=str(a.compare) if a.compare else None, quantiles="nearest-rank", memory_basis="Rust System requested Layout bytes, not RSS", runs=[])
    try:
        for layout, retain in summary["order"]:
            name = f"{layout}-keep{retain}"
            raw = a.out / f"{name}.jsonl"
            err = a.out / f"{name}.stderr.log"
            cmd = [str(binary), "--layout", layout, "--retain", str(retain), "--rounds", str(a.rounds), "--warmup", str(a.warmup), "--scan-reps", str(a.scan_reps)]
            record = dict(layout=layout, retain=retain, raw=raw.name, stderr=err.name, command=cmd)
            summary["runs"].append(record)
            print(f"开始 {name}", file=sys.stderr, flush=True)
            before = time.monotonic()
            with raw.open("xb") as out, err.open("xb") as logs:
                child = subprocess.run(cmd, stdout=out, stderr=logs, check=False)
            record.update(exit_code=child.returncode, wall_seconds=time.monotonic() - before)
            check(child.returncode == 0, f"{name} exit={child.returncode}，见 {err}")
            result = verify(raw, layout, retain, a.rounds, a.warmup, a.scan_reps)
            if signature is None:
                signature = result["oracle_signature"]
            check(signature == result["oracle_signature"], f"{name} 与其它配置/前一组的逐事务输入、内容、掩码或扫描校验不同")
            check(digest(binary.read_bytes()) == bin_hash, "运行期间二进制发生变化")
            record.update(result)
            print(f"通过 {name} {record['wall_seconds']:.2f}s", file=sys.stderr, flush=True)
        summary.update(ok=True, oracle_signature=signature)
    finally:
        save(a.out / "summary.json", summary)
    print(a.out / "summary.json")


if __name__ == "__main__":
    main()
