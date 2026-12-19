#!/usr/bin/env python3
"""Generate per-TM directed link-failure plans via rejection sampling.

Each sampled failure instance guarantees that every OD pair retains at least
one valid candidate path avoiding all failed directed links. The resulting
JSONL file can be passed to `main.py` via `--add_failures 1 --plan_dir <dir>
--plan_mode per_tm` for reproducible failure evaluation across runs.
"""
import argparse
import json
import os
import random
import sys
from typing import Dict, List, Set, Tuple

import networkx as nx
import numpy as np


def load_topology(topology_json: str) -> nx.DiGraph:
    with open(topology_json) as f:
        data = json.load(f)
    try:
        g = nx.node_link_graph(data, edges='links')
    except TypeError:
        g = nx.node_link_graph(data)
    if not g.is_directed():
        g = g.to_directed()
    return g


def load_paths(paths_file: str, num_paths: int) -> Dict[Tuple[int, int], List[List[Tuple[int, int]]]]:
    """Parse candidate paths from paths.txt."""
    pij: Dict[Tuple[int, int], List[List[Tuple[int, int]]]] = {}
    with open(paths_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            head, tail = line.split(':', 1)
            src, dst = [int(x) for x in head.strip().lstrip('(').rstrip(')').split(',')]
            path_strs = [p.strip() for p in tail.split(';') if p.strip()]
            paths_edges: List[List[Tuple[int, int]]] = []
            for ps in path_strs:
                nodes = [int(x) for x in ps.split('-')]
                paths_edges.append([(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)])
            if len(paths_edges) < num_paths and paths_edges:
                paths_edges = paths_edges + [paths_edges[0]] * (num_paths - len(paths_edges))
            pij[(src, dst)] = paths_edges[:num_paths]
    return pij


def compute_test_tm_indices(tm_csv: str, window_size: int, test_ratio: float) -> List[int]:
    """Reproduce the test-split CSV row indices used by TEDataset."""
    with open(tm_csv) as f:
        num_rows = sum(1 for _ in f)
    num_seq = num_rows - window_size
    if num_seq <= 0:
        raise ValueError(f'TM CSV has too few rows ({num_rows}) for window_size={window_size}')
    all_csv = np.arange(num_seq, dtype=np.int64) + window_size
    n_test = int(test_ratio * num_seq)
    if n_test <= 0:
        raise ValueError(f'test_ratio={test_ratio} yields an empty test split')
    return all_csv[-n_test:].tolist()


def sample_valid_plan(
    tm_seed: int,
    num_failures: int,
    all_dir_edges: List[Tuple[int, int]],
    path_edge_sets: Dict[Tuple[int, int], List[Set[Tuple[int, int]]]],
    max_attempts: int = 5000,
) -> Tuple[List[Tuple[int, int]], int]:
    rng = random.Random(tm_seed)
    if num_failures > len(all_dir_edges):
        raise ValueError(f'num_failures={num_failures} exceeds edge count {len(all_dir_edges)}')
    for attempt in range(1, max_attempts + 1):
        chosen = rng.sample(all_dir_edges, num_failures)
        failed_set = set(chosen)
        if all(any(pe.isdisjoint(failed_set) for pe in psets) for psets in path_edge_sets.values()):
            return list(chosen), attempt
    raise RuntimeError(
        f'Could not sample a feasible {num_failures}-link failure plan in {max_attempts} attempts.'
    )


def main() -> int:
    ap = argparse.ArgumentParser(description='Generate per-TM directed link-failure plans.')
    ap.add_argument('--topology', required=True, help='Topology name (e.g., Nobel)')
    ap.add_argument('--topology-json', required=True, help='Path to topology.json')
    ap.add_argument('--paths-file', required=True, help='Path to paths.txt')
    ap.add_argument('--tm-csv', required=True, help='Path to <Topology>.csv')
    ap.add_argument('--num-paths', type=int, default=8, help='Candidate paths per OD pair')
    ap.add_argument('--num-failures', type=int, required=True, help='Failed directed links per TM')
    ap.add_argument('--seed', type=int, default=2025, help='Base random seed')
    ap.add_argument('--window-size', type=int, default=12, help='TM history window length')
    ap.add_argument('--test-ratio', type=float, default=0.2, help='Test split ratio')
    ap.add_argument('--max-attempts', type=int, default=5000, help='Max rejection-sampling tries')
    ap.add_argument('--out', required=True, help='Output path (e.g., plans/Nobel_f1/scenario_metadata.jsonl)')
    ap.add_argument('--scenario', default='failure_random', help='Scenario tag recorded in JSONL')
    args = ap.parse_args()

    g = load_topology(args.topology_json)
    pij = load_paths(args.paths_file, args.num_paths)
    path_edge_sets = {od: [set(edges) for edges in paths] for od, paths in pij.items()}
    all_dir_edges = [(int(u), int(v)) for u, v in g.edges()]

    test_tm_indices = compute_test_tm_indices(args.tm_csv, args.window_size, args.test_ratio)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    with open(args.out, 'w') as f:
        for tm_pos, tm_index in enumerate(test_tm_indices):
            tm_seed = int(args.seed) * 1_000_000 + int(tm_pos)
            failed_edges, attempts = sample_valid_plan(
                tm_seed=tm_seed,
                num_failures=args.num_failures,
                all_dir_edges=all_dir_edges,
                path_edge_sets=path_edge_sets,
                max_attempts=args.max_attempts,
            )
            rec = {
                'scenario': args.scenario,
                'topology': args.topology,
                'tm_pos': int(tm_pos),
                'tm_index': int(tm_index),
                'failure_type': 'random_directed_link',
                'failed_edges': [{'u': int(u), 'v': int(v)} for (u, v) in failed_edges],
                'num_failed_directed_edges': int(args.num_failures),
                'seed': int(tm_seed),
                'num_resample_attempts': int(attempts),
            }
            f.write(json.dumps(rec) + '\n')

    print(f'[gen_failure_plan] wrote {len(test_tm_indices)} entries to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
