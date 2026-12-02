"""Spectrum-free calibration of gradient decoding at 8D and 16D."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from optimizer import create_optimizer
from decoder import EmbeddingDecoderMutation
from instrumentation import timing_events
from problem import PlasmonProblem
from artifacts import merged, write_json
from artifacts import source_snapshot


def run(plan_path, output):
    torch.set_num_threads(1)
    plan = json.loads(plan_path.read_text())
    base = merged(json.loads(Path(plan['base_config']).read_text()), {'solver': plan['solver_overrides']})
    output.mkdir(parents=True, exist_ok=False)
    source_snapshot(output)
    write_json(output / 'config.json', plan)
    all_rows, summary = [], []
    with timing_events(output / 'events.jsonl'):
        for n in plan['counts']:
            for dimensions in [8, 16]:
              for mode in ['anchor_distances', 'projection']:
                problem = PlasmonProblem.from_config({**base['problem'], 'n_points': n})
                solver = merged(base['solver'], {'run': {'seed': 43}, 'embedding': {'dimensions': dimensions},
                    'distance': {'type': 'bare_transitions'}})
                solver.pop('type',None)
                optimizer = create_optimizer(problem, **solver)
                optimizer.ask()
                config = {**plan['decoder'], 'objective': mode}
                decoder = EmbeddingDecoderMutation(problem, config, 43)
                parents = list(optimizer._pool_indices[:8])
                clock = time.perf_counter()
                batch = decoder.children(optimizer.sampler, optimizer.metric, optimizer._model,
                    optimizer._points, optimizer._pool_indices, optimizer.candidates,
                    parents, np.full(8, 1/8), 8, 1)
                elapsed = time.perf_counter() - clock
                rows = [{'n_points': n, 'dimensions': dimensions, **row} for row in decoder.records]
                all_rows.extend(rows)
                accepted = [r for r in rows if r['status'] == 'accepted']
                item = {'n_points': n, 'dimensions': dimensions, 'objective_mode': mode, 'seconds': elapsed,
                    'queries': len(rows), 'accepted': len(accepted),
                    'seconds_per_query': elapsed / len(rows),
                    'continuous_improved': sum(r.get('continuous_loss', float('inf')) < r.get('initial_loss', 0) for r in rows),
                    'grid_improved': sum(r['repaired_loss'] < r['initial_loss'] for r in accepted),
                    'latent_error_improved': sum(r['latent_error'] < r['seed_latent_error'] for r in accepted),
                    'operators': batch.diagnostics()['operator_counts']}
                summary.append(item)
                print(json.dumps(item), flush=True)
    write_json(output / 'queries.json', all_rows)
    write_json(output / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
