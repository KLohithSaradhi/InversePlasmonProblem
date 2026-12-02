"""Adapters for historical numerical fixtures; all execution uses the shared runner."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import numpy as np
from execution import run

def convert_fixture(config):
    cfg=deepcopy(config)
    internal=cfg['solver'].pop('run',{})
    cfg['solver']['type']='fastmap'
    cfg['run']=dict(seeds=[internal.pop('seed',42)],threads=cfg.pop('torch_threads',1),
                    evaluation_budget=internal.pop('evaluation_budget',100),
                    wall_time_limit_seconds=60,record_embeddings=False,**internal)
    return cfg


def run_experiment(config,*,evaluation_callback=None):
    """Compare original numerical assertions with the shared runner's artifacts."""
    with tempfile.TemporaryDirectory() as temp:
        cfg=convert_fixture(config)
        root=run(cfg,Path(temp)/'run')/f"seed_{cfg['run']['seeds'][0]}"
        result=json.loads((root/'trial/results.json').read_text())
        resolved=json.loads((root/'resolved_config.json').read_text())
        events=[json.loads(line) for line in (root/'trial/evaluations.jsonl').read_text().splitlines()]
        if evaluation_callback:
            for event in events:evaluation_callback(event)
        with np.load(root/'trial/best.npz') as arrays:
            best=arrays['spectrum'].tolist();target=arrays['target_spectrum'].tolist();positions=arrays['target_positions'].tolist()
        return dict(problem=resolved['problem'],objective=result['objective_settings'],
            objective_evaluations=result['budgeted_evaluations'],objective_metrics=result['objective_metrics'],
            spectrum_mse=result['objective_metrics']['spectrum_mse'],spectrum_rmse=result['objective_metrics']['spectrum_rmse'],
            best_spectrum=best,target_spectrum=target,target_positions=positions,
            effective_settings=result['algorithm_diagnostics']['effective_settings'],diagnostics=result['algorithm_diagnostics'])
