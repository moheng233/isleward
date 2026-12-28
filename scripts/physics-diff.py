import argparse
import hashlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path


PACKAGES = ('isleward_physics', 'isleward_logic', 'isleward_physics_test')
BASE_TESTS = {
    'isleward_physics': '311aa70234714f13707ff9481de0757a0c34c7da912c11ba51d2887fe80f2432',
    'isleward_logic': '917ed51e3c46f349e9b5a3c1898b09ea422fd0e4042c3f16eec06a9b7e7f1909',
    'isleward_physics_test': 'e3bf3d45a75b48036768e076a714ef3c8345a996bf536015ec9ffc1495f2e1cd',
}
# a397cbd 的输入清单。单项筛选也会生成合法的 PVS 报告，不能把它当成整档。
TIERS = {
    'quick': '5cca242bad6f2eaf0017740b821833f69dc3dae38211dd2aaebfbce45d2f1cfc',
    'full': 'ed02e21acc87213677ef06bece1eb9b44496eeb6bc55bb3f016dfdaff5f67e81',
    'stress': 'df4453ef1f97b70f0e59be6d71ce6c541f6f6c4497316c634c969434e12e5d1d',
    'soak': 'f39f57fa33f62db57d6045dbb33967f622f21cd4efa98870050aef228e027e5e',
}
PROFILE = ('--offline', '--locked', '--release', '--no-default-features')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def capture(out, tiers):
    out.mkdir(parents=True)
    failures = 0
    with (out / 'exit.tsv').open('w') as codes:
        def run(name, *args):
            nonlocal failures
            errors = None if name == 'motion' else subprocess.STDOUT
            with (out / name).open('wb') as log:
                code = subprocess.run(['cargo', *args], stdout=log, stderr=errors).returncode
            print(name, code, sep='\t', file=codes, flush=True)
            print(name, code, flush=True)
            failures += code != 0

        run('motion', 'run', '-q', *PROFILE, '-p', PACKAGES[0], '--example', 'kernel_parity')
        for package in PACKAGES:
            run(package + '.log', 'test', *PROFILE, '--no-fail-fast', '-p', package,
                '--lib', '--tests', '--', '--test-threads=1')
        for tier in tiers:
            run(tier + '.log', 'run', '-q', *PROFILE, '-p', PACKAGES[2], '--', '--tier', tier)
    return int(failures > 0)


def exit_code(root, name):
    lines = (root / 'exit.tsv').read_text().splitlines()
    codes = dict(line.split('\t') for line in lines)
    require(len(lines) == len(codes) and name in codes, f'{root} 退出码重复或缺少 {name}')
    return int(codes[name])


def tests(root, package):
    name = package + '.log'
    text = (root / name).read_text()
    text = text.replace('solver::rapier::contacts::', 'solver::simulation::contacts::')
    text = re.sub(r"' \(\d+\) panicked", "' panicked", text)
    text = re.sub(r'''(PVS |--replay ')[^'\n"\\]*/reports/pvs/\d+-\d+''', r'\1PVS_DIR', text)
    sections = re.split(r'^ +Running (?:unittests )?(\S+) \(.*\)$', text, flags=re.M)
    result = {}
    for target, body in zip(sections[1::2], sections[2::2]):
        status = re.findall(r'^test (.+) \.\.\. (ok|FAILED)$', body, re.M)
        diagnostics = dict(re.findall(r'^---- ([^\n]+) stdout ----\n(.*?)(?=^---- |^failures:$)', body, re.M | re.S))
        failed = {test for test, state in status if state == 'FAILED'}
        summary = re.search(r'^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; '
                            r'0 ignored; 0 measured; 0 filtered out;', body, re.M)
        count = re.search(r'^running (\d+) tests?$', body, re.M)
        require(summary and count and int(count[1]) == len(status)
                and set(diagnostics) == failed and len(status) == len(dict(status))
                and tuple(map(int, summary.groups())) == (len(status) - len(failed), len(failed)),
                f'{root} {package} {target} 测试清单、失败输出或汇总不完整')
        for test, state in status:
            key = (package, target.replace('\\', '/'), test)
            require(key not in result, f'测试重复 {key}')
            result[key] = diagnostics[test] if state == 'FAILED' else None
    failed = sum(value is not None for value in result.values())
    require(result and exit_code(root, name) == (101 if failed else 0), f'{root} {name} 退出码或测试清单异常')
    return result


def same_file(left, right):
    with left.open('rb') as a, right.open('rb') as b:
        for number, (x, y) in enumerate(zip_longest(a, b), 1):
            if x != y:
                raise ValueError(f'{left.name} 第 {number} 行不同\n{str(x)[:320]}\n{str(y)[:320]}')


def motion_ticks():
    for workers in (1, 3):
        yield f'workers {workers}\n'
        for count in (1, 80):
            for tick in range(200):
                yield f'cargo {count} {tick} '
        for tick in range(180):
            yield f'rotor {tick} '


def check_motion(path):
    markers = iter(motion_ticks())
    last = ''
    with path.open() as lines:
        for line in lines:
            if line.startswith(('workers ', 'cargo ', 'rotor ')):
                expected = next(markers, None)
                require(expected and line.startswith(expected), f'{path} 刻序异常，期望 {expected!r}')
            last = line
    require(next(markers, None) is None and last.startswith('1 Pose ') and last.endswith('\n'),
            f'{path} 逐刻样例不完整')


@dataclass
class CaseReport:
    directory: Path
    header: str
    values: list
    metrics_header: bytes
    metrics: list
    files: dict


def report_rows(log, code, manifest, allow_timeout):
    match = re.search(r'^PVS (.+) expected=(\d+) timeout_s=', log.read_text(), re.M)
    require(match, f'{log} 缺少 PVS 报告')
    report = Path(match[1])
    summary = (report / 'run.txt').read_text().splitlines()[-1]
    require(read_manifest(report / 'manifest.tsv') == manifest and len(manifest) == int(match[2]),
            f'{report} 清单与预期不同')
    text = (report / 'results.tsv').read_text()
    require(text.endswith('\n'), f'{report} 结果行截断')
    header, *rows = text.splitlines()
    n = len(rows)
    timed_out = allow_timeout and code == 124 and n < len(manifest)
    require(timed_out or (code in (0, 1) and n == len(manifest)), f'{report} 退出码 {code}，{summary}')
    metrics_header, *metrics = (report / 'metrics.tsv').read_bytes().splitlines(keepends=True)
    peaks = iter(metrics)
    peak = next(peaks, None)
    fields = header.split('\t')
    elapsed = fields.index('elapsed_us')
    checks = fields.index('checks')
    require(metrics_header == b'id\tparams\tmetric\tfailed\tmax_error\tlocation\n', f'{report} 指标列异常')
    results, failed = [], 0
    for i, (case, row) in enumerate(zip(manifest, rows)):
        key = case.split('\t')[:2]
        values = row.split('\t')
        require(len(values) == len(fields) and values[:2] == key and int(values[checks]) > 0
                and values[2] in ('pass', 'fail'), f'{report} 清单或状态异常 {i} {case}')
        values.pop(elapsed)
        block = []
        prefix = ('\t'.join(key) + '\t').encode()
        while peak and peak.startswith(prefix):
            block.append(peak)
            peak = next(peaks, None)
        require(block and block[-1].endswith(b'\n'), f'{report} 指标缺失或截断 {i} {case}')
        files = {}
        if values[2] == 'fail':
            failed += 1
            require((report / f'{i}.pvs').read_text() == f'pvs-v1\t{key[0]}\t{key[1]}\n'
                    and (report / f'{i}.trace').is_file(), f'{report} 缺少回放 {i} {case}')
            for suffix in ('.pvs', '.trace', '.min.pvs', '.min.trace'):
                path = report / f'{i}{suffix}'
                if path.exists():
                    files[suffix] = path
            require(len(files) in (2, 4) and all(p.stat().st_size for p in files.values()),
                    f'{report} 回放为空或不完整 {i}')
        results.append(CaseReport(report, header, values, metrics_header, block, files))
    prefix = f'expected={len(manifest)} ran={n} passed={n-failed} failed={failed} undecided=0 '
    if timed_out:
        require(summary == prefix + f'skipped={len(manifest)-n-1} timed_out=1 current={manifest[n]}',
                f'{report} {summary}')
        print(f'{log} 原始退出 124，{summary}', file=sys.stderr)
    else:
        require(summary == prefix + 'skipped=0 timed_out=0' and code == int(bool(failed)), f'{report} {summary}')
        require(peak is None, f'{report} 多余或乱序指标')
        actual = {p for suffix in ('*.pvs', '*.trace') for p in report.glob(suffix)}
        require(actual == {p for row in results for p in row.files.values()}, f'{report} 回放清单异常')
    return results


def read_manifest(path):
    header, *cases = path.read_text().splitlines()
    require(header == 'id\tparams\ttier' and cases and len(cases) == len(set(cases)), f'{path} 清单异常')
    return cases


def tier_manifest(path, tier):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == TIERS[tier], f'{path} 与 a397cbd 的 {tier} 清单不符')
    return read_manifest(path)


def original_rows(root, tier, manifest, split):
    log = root / (tier + '.log')
    if split and not log.exists():
        return []
    return report_rows(log, exit_code(root, log.name), manifest, split)


def batches(tier, manifest, start):
    # Full 的形状配对与朝向交错排列。整类都未执行时按 ID 启动一次，仍按原行号归位。
    started = {row.partition('\t')[0] for row in manifest[:start]}
    groups = {}
    for i in range(start, len(manifest)):
        case = manifest[i].partition('\t')[0]
        key = case if tier == 'full' and case not in started else i
        groups.setdefault(key, []).append(i)
    return groups.values()


def split_cases(root, tier, source, binary, workers):
    manifest = tier_manifest(source, tier)
    start = len(original_rows(root, tier, manifest, True))
    dest = root / tier
    dest.mkdir()

    def run(indices):
        i = indices[0]
        name, params, level = manifest[i].split('\t')
        args = [binary, '--tier', tier, '--case', name]
        if len(indices) == 1 and params:
            args.extend(['--param', params])
        log = dest / f'{i}.log'
        with log.open('wb') as output:
            code = subprocess.run(args, stdout=output, stderr=subprocess.STDOUT).returncode
        (dest / f'{i}.exit').write_text(f'{log.name}\t{code}\n')
        report_rows(log, code, [manifest[j] for j in indices], False)
        print(i, level, name, params if len(indices) == 1 else f'n={len(indices)}', code, flush=True)
        return code

    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes = list(pool.map(run, batches(tier, manifest, start)))
    return int(any(codes) or (start and exit_code(root, tier + '.log') != 0))


def collect(root, tier, manifest, split):
    rows = original_rows(root, tier, manifest, split)
    if split:
        dest = root / tier
        groups = batches(tier, manifest, len(rows))
        expected = {str(indices[0]) for indices in groups}
        for suffix in ('*.exit', '*.log'):
            require({p.stem for p in dest.glob(suffix)} == expected, f'{dest} 分片重复或缺项')
        rest = {}
        for indices in groups:
            i = indices[0]
            name, code = (dest / f'{i}.exit').read_text().strip().split('\t')
            require(name == f'{i}.log', f'{dest} 分片编号异常')
            part = report_rows(dest / name, int(code), [manifest[j] for j in indices], False)
            rest.update(zip(indices, part))
        rows.extend(rest[i] for i in range(len(rows), len(manifest)))
    return rows


def compare_pvs(before, after, tier, source):
    split = source is not None
    if source is None:
        match = re.search(r'^PVS (.+) expected=', (before / (tier + '.log')).read_text(), re.M)
        require(match, f'{before} {tier} 缺少 PVS 报告')
        source = Path(match[1]) / 'manifest.tsv'
    manifest = tier_manifest(source, tier)
    left, right = (collect(root, tier, manifest, split) for root in (before, after))
    require(len(left) == len(right) == len(manifest), f'{tier} 覆盖不全')
    failed, pairs = set(), 0
    digest = hashlib.sha256(left[0].header.replace('\telapsed_us', '').encode() + b'\n')
    for case, a, b in zip(manifest, left, right):
        require(a.directory.resolve() != b.directory.resolve(), f'{case} 两侧指向同一报告')
        require(a.header == b.header, f'{case} 结果字段变化')
        if a.values != b.values:
            raise ValueError(f'{case} 非耗时结果变化 {a.values} -> {b.values}')
        digest.update(('\t'.join(a.values) + '\n').encode())
        require(a.metrics_header == b.metrics_header and a.metrics == b.metrics, f'{case} 指标变化')
        require(a.files.keys() == b.files.keys(), f'{case} 回放清单变化')
        for suffix, path in a.files.items():
            same_file(path, b.files[suffix])
        pairs += len(a.files) // 2
        if a.values[2] == 'fail':
            name, params, level = case.split('\t')
            failed.add((level.lower(), name, params or '-'))
    print(f'{tier} 对齐 {len(left)} 项，其中失败 {len(failed)} 项，回放 {pairs} 对，'
          f'指标 {sum(len(row.metrics) for row in left)} 条，结果 SHA-256 {digest.hexdigest()}', file=sys.stderr)
    return failed


def compare(before, after, tiers, list_failures, shards):
    require(before.resolve() != after.resolve(), '必须提供两份独立采集结果')
    for root in (before, after):
        require(exit_code(root, 'motion') == 0 and (root / 'motion').stat().st_size, f'{root} 逐刻样例失败')
    same_file(before / 'motion', after / 'motion')
    check_motion(before / 'motion')
    failures = set()
    for package in PACKAGES:
        old, new = tests(before, package), tests(after, package)
        manifest = ''.join('\t'.join(key) + '\n' for key in sorted(old))
        require(hashlib.sha256(manifest.encode()).hexdigest() == BASE_TESTS[package],
                f'{before} {package} 测试清单与 a397cbd 不符')
        missing, added = old.keys() - new.keys(), new.keys() - old.keys()
        changed = [k for k in old.keys() & new.keys() if old[k] != new[k]]
        broken = [k for k in added if new[k] is not None]
        require(not (missing or changed or broken), f'{package} 缺项 {sorted(missing)}，'
                f'结果或断言变化 {sorted(changed)}，新测试失败 {sorted(broken)}')
        failed = {k for k in old if old[k] is not None}
        failures.update(failed)
        print(f'{package} 对齐 {len(old)} 项，其中失败 {len(failed)} 项，新增通过 {len(added)} 项', file=sys.stderr)
    require(shards.keys() <= set(tiers), '分片档位必须包含在 --tiers 中')
    for tier in tiers:
        failures.update(compare_pvs(before, after, tier, shards.get(tier)))
    if list_failures:
        print('suite\ttarget\tinput')
        for key in sorted(failures):
            print(*key, sep='\t')
    print('差分一致。原始验收退出码保留在各自的 exit.tsv 和分片记录中。', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description='采集或比较同一输入下的物理迁移结果')
    modes = parser.add_subparsers(dest='mode', required=True)
    record = modes.add_parser('capture')
    record.add_argument('out', type=Path)
    split = modes.add_parser('split')
    split.add_argument('out', type=Path)
    split.add_argument('tier', choices=TIERS)
    split.add_argument('manifest', type=Path)
    split.add_argument('binary', type=Path)
    split.add_argument('--workers', type=int, default=1)
    diff = modes.add_parser('compare')
    diff.add_argument('before', type=Path)
    diff.add_argument('after', type=Path)
    diff.add_argument('--list-failures', action='store_true')
    diff.add_argument('--shards', nargs=2, metavar=('TIER', 'MANIFEST'), action='append', default=[])
    for mode in (record, diff):
        mode.add_argument('--tiers', nargs='+', choices=TIERS, default=['quick'])
    args = parser.parse_args()
    if args.mode != 'split' and len(args.tiers) != len(set(args.tiers)):
        parser.error('不能重复指定档位')
    if args.mode == 'capture':
        return capture(args.out, args.tiers)
    if args.mode == 'split':
        return split_cases(args.out, args.tier, args.manifest, args.binary.resolve(), args.workers)
    if len(args.shards) != len(dict(args.shards)):
        parser.error('不能重复指定同档分片')
    compare(args.before, args.after, args.tiers, args.list_failures, {k: Path(v) for k, v in args.shards})
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(str(error))
