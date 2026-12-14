"""Paired summaries for centered_mips.py. Process each query split separately."""
import argparse
from collections import defaultdict
import csv
import json
from statistics import geometric_mean, mean
import sys

import numpy as np


def collect(builds):
    pairs = defaultdict(dict)
    for b in builds:
        key = (b['dataset'], b['seed'], b['jobs'])
        if b['arm'] in pairs[key]:
            raise ValueError("repeated build")
        if abs(mean(b['graph_hits']) - b['graph_recall']*30) > 1e-9 or len(b['graph_hits']) != 4096:
            raise ValueError("graph sample mismatch")
        pairs[key][b['arm']] = b
    for key, pair in pairs.items():
        if set(pair) != {'fp32', 'center'}:
            raise ValueError(f"incomplete pair {key}")
        base, trial = pair['fp32'], pair['center']
        for f in ('selected', 'profile_sha256', 'learn_sha256', 'test_sha256',
                  'reference_sha256', 'train_sha256'):
            if base[f] != trial[f]:
                raise ValueError(f"unmatched {f}")
        if len(set(base['selected'])) != len(base['selected']):
            raise ValueError("duplicate query")
        fits = {}
        for arm, b in pair.items():
            for record in b['records']:
                name = arm, record['fit']
                if name in fits:
                    raise ValueError("duplicate fit")
                fits[name] = record
        for arm in pair:
            if fits[arm, 'stable']['ranges_sha256'] != fits['fp32', 'stable_round']['ranges_sha256']:
                raise ValueError("original-ID selection changed clipping")
            if fits[arm, 'stable_round']['ranges_sha256'] != fits[arm, 'stable']['ranges_sha256']:
                raise ValueError("rounding changed clipping")
            if (arm, 'round') in fits and fits[arm, 'round']['ranges_sha256'] != fits[arm, 'layout']['ranges_sha256']:
                raise ValueError("rounding changed layout clipping")
        if ('center', 'cross') in fits:
            if fits['center', 'cross']['ranges_sha256'] != fits['fp32', 'layout']['ranges_sha256']:
                raise ValueError("crossed fit mismatch")
        if trial['stats']['progressive_bits'] != 8 or base['stats']['progressive_bits'] != 0:
            raise ValueError("wrong precision")
        yield key, pair, fits


def paired(builds):
    for (dataset, seed, jobs), pair, fits in collect(builds):
        n = len(pair['fp32']['selected'])
        measurements = {}
        for name, fit in fits.items():
            points = {}
            for r in fit['settings']:
                point = r['spec'], r['width']
                if point in points:
                    raise ValueError("repeated setting")
                if (any(len(r[k]) != n for k in ('ns', 'hits', 'work')) or min(r['ns']) <= 0
                        or not 0 <= min(r['hits']) <= max(r['hits']) <= 100
                        or abs(mean(r['hits']) - r['recall']) > 1e-8):
                    raise ValueError("invalid result")
                points[point] = r
            measurements[name] = points
        ref = measurements['fp32', 'layout']
        if set(measurements['center', 'stable_round']) != set(ref):
            raise ValueError("unmatched main settings")
        for (arm, label), points in measurements.items():
            for point, r in points.items():
                b = ref[point]
                times = np.asarray(r['ns'])/1000
                control = np.asarray(b['ns'])/1000
                yield dict(dataset=dataset, seed=seed, jobs=jobs, queries=n, arm=arm, fit=label,
                           epsilon=float(point[0].split(':')[1]), width=point[1],
                           encoding_ms=fits[arm, label]['encoding']*1000,
                           recall=r['recall'], delta_pp=r['recall']-b['recall'],
                           mean_us=times.mean(), p95_us=np.percentile(times, 95),
                           p99_us=np.percentile(times, 99),
                           time_pct=100*(times.mean()/control.mean()-1),
                           p95_pct=100*(np.percentile(times, 95)/np.percentile(control, 95)-1),
                           expanded=mean(w[0] for w in r['work']),
                           scored=mean(w[1] for w in r['work']))


def build_summary(builds):
    for (dataset, seed, jobs), pair, fits in collect(builds):
        b, c = pair['fp32'], pair['center']
        yield dict(dataset=dataset, seed=seed, jobs=jobs, fp32_s=b['wall'], center_s=c['wall'],
                   time_pct=100*(c['wall']/b['wall']-1),
                   fp32_mib=b['peak']/2**20, center_mib=c['peak']/2**20,
                   fp32_graph=b['graph_recall']*100, center_graph=c['graph_recall']*100,
                   graph_pp=100*(c['graph_recall']-b['graph_recall']),
                   refit_extra_ms=1000*(fits['center', 'stable_round']['encoding']
                                        - fits['center', 'layout']['encoding']))


def summary(records):
    groups = defaultdict(list)
    for row in records:
        k = tuple(row[f] for f in ('dataset', 'jobs', 'queries', 'arm', 'fit', 'epsilon', 'width'))
        groups[k].append(row)
    for key, rs in sorted(groups.items()):
        out = dict(zip(('dataset', 'jobs', 'queries', 'arm', 'fit', 'epsilon', 'width'), key))
        out.update(seeds=len(rs), worst_pp=min(r['delta_pp'] for r in rs))
        for f in ('recall', 'delta_pp', 'mean_us', 'p95_us', 'p99_us', 'expanded', 'scored'):
            out[f] = mean(r[f] for r in rs)
        for f in ('time_pct', 'p95_pct'):
            out[f] = 100*(geometric_mean(1+r[f]/100 for r in rs)-1)
        yield out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+')
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--builds', action='store_true')
    output.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    builds = []
    for path in args.paths:
        with open(path) as f:
            builds.append(json.load(f))
    results = list(build_summary(builds) if args.builds else paired(builds))
    if args.summary:
        results = list(summary(results))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
