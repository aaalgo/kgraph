"""Benchmark the three existing KGraph construction binaries on Linux."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import tempfile

import numpy as np
from prepare import HERE, digest, prepare, truth

ROOT = HERE.parent
BINARIES = {'pre': ROOT/'releases/pre/index', 'post': ROOT/'releases/post/index',
            'current': ROOT/'index'}
# L, S, R, target recall, delta
CONFIGS = {'fast': (100, 10, 50, .90, .01),
           'medium': (150, 15, 100, .99, .001),
           'slow': (200, 20, 200, .999, .0001)}
COMMON = ['-K', '100', '-I', '30', '-C', '100', '--seed', '1998',
          '--reverse', '0', '--prune', '0']
OMP = dict(OMP_NUM_THREADS=str(len(os.sched_getaffinity(0))), OMP_DYNAMIC='false',
           OMP_PROC_BIND='true', OMP_PLACES='threads')
ENV = dict(os.environ, **OMP, LC_ALL='C')


def evaluate(path, n, width, exact):
    # Version 2, default format: M, degree, then L padded Neighbor records.
    with path.open('rb') as f:
        if struct.unpack('<8sIII', f.read(20)) != (b'KNNGRAPH', 2, 0, n):
            raise ValueError('Unexpected index header')
    dtype = np.dtype([('M', '<u4'), ('degree', '<u4'), ('edges', '<u4', (width, 3))])
    if path.stat().st_size != 20 + n * dtype.itemsize:
        raise ValueError('Unexpected graph size')
    graph = np.memmap(path, mode='r', offset=20, dtype=dtype, shape=n)
    if not np.all(graph['degree'] == width):
        raise ValueError('Unexpected neighbor count')
    ids = np.sort(graph['edges'][exact[:, 0], :100, 0], axis=1)
    if (np.any(ids >= n) or np.any(ids == exact[:, :1])
            or np.any(ids[:, 1:] == ids[:, :-1])):
        raise ValueError('Invalid, duplicate or self neighbor in sampled rows')
    return sum(len(set(a).intersection(b)) for a, b in zip(ids, exact[:, 1:])) / ids.size


def parse(log):
    steps = []
    for line in log.splitlines():
        if line.startswith('iteration:'):
            fields = dict(re.findall(r'([\w-]+):\s+(\S+)', line))
            steps.append(dict(iteration=int(fields['iteration']), seconds=float(fields['time']),
                              control_recall=float(fields['recall']), cost=float(fields['cost'])))
    wall = re.search(r'^\s*([\d.eE+-]+)s wall', log, re.M)
    stop = re.search(r'^([012])$', log, re.M)
    if not (steps and wall and stop):
        raise ValueError('Missing benchmark statistics in log')
    return float(wall[1]), ['iterations', 'delta', 'recall'][int(stop[1])], steps


def append(path, row):
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def benchmark(out, binaries, data, exact, repeats, profiles=CONFIGS):
    n = int(np.fromfile(data, '<u4', count=3)[1])
    names = list(binaries)
    for rep in range(repeats):
        for profile, params in profiles.items():
            flags = [str(x) for pair in zip(['-L', '-S', '-R', '--recall', '--delta'], params)
                     for x in pair]
            for label in names[rep:] + names[:rep]:
                key = dict(profile=profile, binary=label, repetition=rep+1)
                stem = out / f'{profile}-{label}-{rep+1}'
                log = stem.with_suffix('.log')
                graph = out / 'temporary.index'
                print(stem.name, flush=True)
                exe = binaries[label]
                if digest(exe['path']) != exe['sha256']:
                    raise RuntimeError('Binary changed during benchmark')
                cmd = ['/usr/bin/time', '-f', '%M', '-o', stem.with_suffix('.rss'),
                       exe['path'], data, graph, *COMMON, *flags]
                try:
                    with log.open('w') as f:
                        subprocess.run(cmd, env=ENV, stdout=f, stderr=subprocess.STDOUT, check=True)
                    seconds, stop, steps = parse(log.read_text())
                    recall = evaluate(graph, n, params[0], exact)
                finally:
                    graph.unlink(missing_ok=True)
                for step in steps:
                    append(out/'iterations.csv', {**key, **step})
                row = dict(**key, seconds=seconds, recall100=recall, stop=stop,
                           iterations=steps[-1]['iteration'], cost=steps[-1]['cost'],
                           peak_kib=int(stem.with_suffix('.rss').read_text()),
                           sha256=exe['sha256'])
                append(out/'results.csv', row)
                print(f'  {seconds:.3f}s  Recall@100 {recall:.6f}', flush=True)


def check_truth(data, exact):
    base = np.memmap(data, dtype='<f4', mode='r', offset=12).reshape(-1, 128)
    for row in exact:
        distances = np.square(base - base[row[0]]).sum(axis=1)
        distances[row[0]] = np.inf
        expected = np.argsort(distances, kind='stable')[:100]
        np.testing.assert_array_equal(row[1:], expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, help='Run just this index executable')
    parser.add_argument('--smoke', action='store_true', help='Small synthetic integration test')
    parser.add_argument('--profile', choices=CONFIGS, help='Run only this construction profile')
    args = parser.parse_args()
    profiles = {args.profile: CONFIGS[args.profile]} if args.profile else CONFIGS
    paths = BINARIES
    if args.binary:
        path = args.binary.resolve()
        label = next((k for k, v in BINARIES.items() if v == path), 'custom')
        paths = {label: path}
    binaries = {k: dict(path=v, sha256=digest(v), version=subprocess.check_output(
        [v, '--version'], text=True, stderr=subprocess.STDOUT).strip()) for k, v in paths.items()}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    out = HERE / 'results' / (('smoke-' if args.smoke else '') + stamp)
    out.mkdir(parents=True)
    print(out, flush=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        if args.smoke:
            data = Path(tmp)/'sample.data'
            with data.open('wb') as f:
                np.array([4, 2000, 128], '<u4').tofile(f)
                np.random.default_rng(42).integers(0, 256, (2000, 128)).astype('<f4').tofile(f)
        else:
            data = prepare()
        exact, checksum = truth(data, 100 if args.smoke else 10000, ENV)
        if args.smoke:
            check_truth(data, exact)
        meta = dict(dataset='synthetic' if args.smoke else 'SIFT1M', data_sha256=digest(data),
                    truth_sha256=checksum, samples=len(exact), binaries=binaries, omp=OMP,
                    system=platform.platform(), cpu=subprocess.check_output(['lscpu'], text=True),
                    common=COMMON, profiles=profiles, repeats=1 if args.smoke else 3)
        (out/'manifest.json').write_text(json.dumps(meta, indent=2, default=str))
        benchmark(out, binaries, data, exact, meta['repeats'], profiles)
    from report import report
    report(out)


if __name__ == '__main__':
    main()
