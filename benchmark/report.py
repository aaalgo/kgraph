"""Summarize one benchmark directory, optionally reusing earlier release runs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS = {'pre': '#556580', 'post': '#008679', 'current': '#cc5500', 'custom': '#884fa3'}


def read(folder, name):
    with (folder/name).open() as f:
        return list(csv.DictReader(f))


def report(out, baseline=None):
    meta = json.loads((out/'manifest.json').read_text())
    sources = {name: out for name in meta['binaries']}
    if baseline:
        ref = json.loads((baseline/'manifest.json').read_text())
        for field in ['data_sha256', 'truth_sha256', 'omp', 'profiles', 'common', 'repeats']:
            if meta[field] != ref[field]:
                raise ValueError(f'Incompatible baseline: {field}')
        for label in ['pre', 'post']:
            if label in ref['binaries']:
                sources.setdefault(label, baseline)
    names = [name for name in COLORS if name in sources]
    profiles = list(meta['profiles'])
    rows, steps = [], []
    for name in names:
        for table, filename in [(rows, 'results.csv'), (steps, 'iterations.csv')]:
            table.extend(r for r in read(sources[name], filename) if r['binary'] == name)

    summary = {}
    for p in profiles:
        for name in names:
            group = [r for r in rows if r['profile'] == p and r['binary'] == name]
            if len(group) != meta['repeats']:
                raise ValueError(f'Incomplete results for {p} {name}')
            times = [float(r['seconds']) for r in group]
            seconds = median(times)
            pre = summary.get((p, 'pre'), {}).get('seconds')
            summary[p, name] = dict(profile=p, binary=name, seconds=seconds,
                min_s=min(times), max_s=max(times),
                recall100=median(float(r['recall100']) for r in group),
                speedup_vs_pre=round(pre/seconds, 4) if pre and seconds else '',
                source=sources[name].resolve(), sha256=group[0]['sha256'])
    dest = out/'comparison' if baseline else out
    dest.mkdir(exist_ok=True)
    with (dest/'summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(summary.values())).keys())
        writer.writeheader()
        writer.writerows(summary.values())

    title = meta['dataset'] + '  /  ' + meta['omp']['OMP_NUM_THREADS'] + ' threads'
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .18, 'axes.axisbelow': True})
    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(dest/filename, dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = .78 / len(names)
    x = np.arange(len(profiles))
    for j, name in enumerate(names):
        values = [summary[p, name] for p in profiles]
        t = np.array([v['seconds'] for v in values])
        err = [t - [v['min_s'] for v in values], [v['max_s'] for v in values] - t]
        ax.bar(x + (j-(len(names)-1)/2)*width, t, width*.94, yerr=err, capsize=3,
               label=name, color=COLORS[name])
    ax.set_xticks(x, profiles)
    ax.set(title=title + '  •  Median and range', ylabel='Construction time (s)')
    ax.legend()
    save(fig, 'time.png')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in names:
        points = [summary[p, name] for p in profiles]
        ax.plot([v['seconds'] for v in points], [v['recall100'] for v in points],
                'o-', color=COLORS[name], label=name)
    ax.set(title=title + '  •  ' + ', '.join(profiles).capitalize(), xlabel='Median construction time (s)',
           ylabel='Median Recall@100')
    ax.legend()
    save(fig, 'recall.png')

    fig, axes = plt.subplots(1, len(profiles), figsize=(11, 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, profiles):
        for name in names:
            for rep in range(1, meta['repeats']+1):
                curve = [r for r in steps if r['profile'] == p and r['binary'] == name
                         and int(r['repetition']) == rep]
                ax.plot([float(r['seconds']) for r in curve],
                        [float(r['control_recall']) for r in curve], '.-', alpha=.7,
                        color=COLORS[name], label=name if rep == 1 else None)
        ax.set(title=p, xlabel='Elapsed time (s)', ylim=(-.02, 1.02))
    axes[0].set_ylabel('Control Recall@100')
    axes[0].legend()
    fig.suptitle(title + '  •  Construction estimates by iteration')
    save(fig, 'convergence.png')
    print(dest/'summary.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--baseline', type=Path)
    report(**vars(parser.parse_args()))
