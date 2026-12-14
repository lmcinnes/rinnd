"""Attribute SQ4 search changes to fitted ranges, then check query-aware rounding.

Run each process on one index. Input --peer points to the opposite build's
screen record if refitting the ranges from that build. No test labels are
used for fitting. Requires a bench-internals extension on PYTHONPATH.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import rinnd

from build_comparison import peak_bytes
from mips_bounds import subset, timing
from progressive_vibe import fingerprint, query_hits, training_reference
from vibe_mips import graph_check, read_split
from vibe_mips_grid import settings_for


def profile(learn):
    # A fixed, dispersed sample shared by all seeds and construction modes.
    a = learn[::max(1, (len(learn)+4095)//4096)].astype(np.float64)
    return a.mean(0), a.var(0)


def fits(args, moments):
    mu, var = moments
    out = {'layout': {}}
    if args.peer:
        with args.peer.open() as f:
            peer = json.load(f)
        if (peer['seed'] != args.seed or peer['arm'] == args.arm
                or peer['dataset'] != args.dataset.stem or peer['jobs'] != args.jobs):
            raise ValueError("need the same data and seed with the opposite construction method")
        out['cross'] = dict(ranges=tuple(peer['ranges']))
    if args.screen:
        out.update({f'clip{v}': dict(clip=v) for v in (0.0005, 0.001, 0.002, 0.005)})
        for passes, scale in ((1, 1), (2, 1), (3, 1), (1, 4), (2, 4), (2, 0.25)):
            out[f'round{passes}x{scale}'] = dict(
                moments=(mu.tolist(), (var*scale).tolist()), passes=passes)
    else:
        rounded = dict(moments=(mu.tolist(), (var*4).tolist()), passes=1)
        out['stable'] = dict(stable=True)
        out['stable_round'] = dict(stable=True, **rounded)
        if args.ablate:
            out['round'] = rounded
        if args.compare_sq8:
            out['sq8'] = {}
    return out


def run(args):
    x, test, distances = read_split(args.dataset)
    with h5py.File(args.dataset) as f:
        learn = np.ascontiguousarray(f['learn'], dtype=np.float32)
        labels = np.ascontiguousarray(f['learn_neighbors'], dtype=np.int32)
    selected = subset(len(test), 'tuning' if args.screen else args.split)
    q = test[selected]
    threshold = distances[selected, 99]
    os.environ['RINND_CENTER_SQ8'] = str(int(args.arm == 'center'))
    integrated = args.arm == 'center' and not args.screen
    os.environ['RINND_MIPS_SQ4_FIT'] = str(int(integrated))
    start = time.perf_counter()
    idx = rinnd.RINND(
        x, metric='mips', random_state=args.seed, n_jobs=args.jobs, n_neighbors=30,
        progressive_build=False if args.arm == 'fp32' else 'sq8',
        quantization='sq4', rerank_precision='float16', query_sample=learn,
        query_neighbors=labels, pruning_degree_multiplier=1.5, diversify_prob=1.0)
    idx.prepare()
    wall = time.perf_counter() - start
    rss = peak_bytes()
    stats = idx.build_stats
    if stats['progressive_bits'] != (0 if args.arm == 'fp32' else 8):
        raise ValueError('unexpected precision')
    sample, truth = training_reference(x, 'ip', 30, 4096, 100499, args.truth_cache)
    graph = graph_check(idx, sample, truth)
    print(time.strftime('%T'), args.dataset.stem, args.seed, args.arm, 'build',
          round(wall, 3), round(graph['graph_recall']*100, 4), file=sys.stderr, flush=True)
    moments = profile(learn)
    result = dict(dataset=args.dataset.stem, seed=args.seed, jobs=args.jobs, arm=args.arm,
                  selected=selected.tolist(), wall=wall, peak=rss, stats=stats, **graph,
                  encode=idx.storage_info()['encode_seconds'], train_sha256=fingerprint(x),
                  test_sha256=fingerprint(test, distances[:, 99]), learn_sha256=fingerprint(learn, labels),
                  reference_sha256=fingerprint(sample, truth), profile_sha256=fingerprint(*moments),
                  integrated=integrated, records=[])
    controls = idx.query_quantized(q[:32], k=100, epsilon=0.005,
                                   candidate_width=200, rerank_width=200)[0]
    options = fits(args, moments)
    settings = settings_for(args.dataset.stem, True)
    if args.screen:
        settings = [(s, w) for s, w in settings if (s, w) in (
            ('graph:0.002', 150), ('graph:0.005', 200), ('graph:0.01', 200))]
    if args.reverse:
        options = dict(reversed(list(options.items())))
        settings.reverse()
    for label, kw in options.items():
        start = time.perf_counter()
        if label == 'sq8':
            encoding, _ = idx._replay_mips_search(8, 0)
            ranges = []
        else:
            encoding, ranges = idx._refit_mips_sq4(**kw)
        if label == 'layout':
            result['ranges'] = ranges
        primary = 'stable_round' if integrated else 'layout'
        if label == primary:
            again = idx.query_quantized(q[:32], k=100, epsilon=0.005,
                                        candidate_width=200, rerank_width=200)[0]
            np.testing.assert_array_equal(controls, again)
        record = dict(fit=label, encoding=encoding, ranges_sha256=fingerprint(np.array(ranges, 'f')),
                      passes=kw.get('passes', 0), settings=[])
        sweep = settings
        if args.full and label in (primary, 'sq8'):
            from vibe_mips_grid import grid
            sweep = list(grid())
            if args.reverse:
                sweep.reverse()
        for spec, width in sweep:
            ids, work, ns = timing(idx, q, 100, spec, width)
            if ids.shape != (len(q), 100) or ids.min() < 0 or ids.max() >= len(x):
                raise ValueError("short or invalid search")
            if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
                raise ValueError("duplicate result")
            hits = query_hits(x, q, ids, threshold, 'ip')
            record['settings'].append(dict(spec=spec, width=width, recall=np.mean(hits),
                                           hits=hits, work=work.tolist(), ns=ns,
                                           query_sha256=fingerprint(ids)))
        elapsed = time.perf_counter()-start
        result['records'].append(record)
        print(time.strftime('%T'), label, 'encode ms', round(1000*encoding, 1),
              'recall', [round(r['recall'], 3) for r in record['settings']],
              's', round(elapsed, 2), file=sys.stderr, flush=True)
    if graph_check(idx, sample, truth) != graph:
        raise ValueError("changed construction graph, pruned graph or tree")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--arm", choices=["fp32", "stock", "center"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--truth-cache", type=Path, required=True)
    p.add_argument("--peer", type=Path)
    p.add_argument("--screen", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--compare-sq8", action="store_true")
    p.add_argument("--split", choices=['tuning', 'confirmation', 'all'], default='confirmation')
    print(json.dumps(run(p.parse_args())), flush=True)
