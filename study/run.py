"""Configured study dispatch using the same physics and distance implementations."""
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import json
import tempfile
import time
import numpy as np
from artifacts import write_json, source_snapshot, now
from configuration import load

TYPES = ('dataset', 'validate_dataset', 'correlation', 'descriptors',
         'embedding_dimensions', 'displacements', 'electron_counts', 'decoder_calibration', 'geometry')


def run(config, output, *, resume=False):
    """Run one analysis and keep its input, source, timings and console output."""
    config_path = Path(config).resolve()
    cfg = load(config_path)
    settings = dict(cfg['study'])
    kind = settings.pop('type')
    if kind not in TYPES:
        raise ValueError(f'Unknown study type {kind!r}; choose {TYPES}')
    # References are relative to the config file, not the caller's cwd.
    for key in ('dataset', 'base_config', 'pilot_output'):
        if key in settings:
            settings[key] = str((config_path.parent / settings[key]).resolve())
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not resume:
        raise FileExistsError(output)
    if resume:
        if kind not in ('dataset','electron_counts'):raise ValueError('Only dataset/electron-count studies support cached resume')
        if load(output/'input_config.json')!=cfg:raise ValueError('Study resume config differs')
        from artifacts import provenance
        if load(output/'provenance.json')['source_sha256']!=provenance()['source_sha256']:raise ValueError('Study source changed; choose a new output directory')
    started = time.perf_counter()
    state = dict(type=kind, status='running', started_utc=now())
    # Some study functions create their output exclusively. Collect stdout outside
    # the output folder until their lifecycle has created it.
    with tempfile.TemporaryDirectory(prefix='plasmon-study-') as temporary:
        log = Path(temporary) / 'study.log'
        try:
            with log.open('w') as stream, redirect_stdout(stream), redirect_stderr(stream):
                if kind == 'geometry':
                    from study.geometry_study import run_study
                    run_study(settings, output)
                elif kind == 'dataset':
                    from study.dataset import generate_dataset
                    generate_dataset(settings, output,resume=resume)
                elif kind == 'validate_dataset':
                    from study.dataset_validation import validate_dataset
                    output.mkdir()
                    write_json(output/'validation.json', validate_dataset(settings['dataset'], settings.get('recompute', 3)))
                elif kind == 'descriptors':
                    from study.descriptor_study import run_offline
                    run_offline(settings, output)
                elif kind == 'embedding_dimensions':
                    from study.dimension_study import run as dimension_run
                    plan = Path(temporary)/'plan.json'
                    write_json(plan, settings)
                    dimension_run(plan, output)
                elif kind == 'displacements':
                    from study.displacement_study import run_study
                    run_study(settings, output)
                elif kind == 'electron_counts':
                    from study.electron_count_study import run_study,plot_comparison
                    run_study(settings, output)
                    import matplotlib.pyplot as plt
                    plt.close(plot_comparison(settings, output))
                elif kind == 'decoder_calibration':
                    from study.decoder_calibration import run as calibrate
                    plan = Path(temporary)/'plan.json'
                    write_json(plan, settings)
                    calibrate(plan, output)
                elif kind == 'correlation':
                    correlation_study(settings, output)
            state['status'] = 'complete'
        except BaseException as error:
            state.update(status='failed', error=str(error))
            raise
        finally:
            output.mkdir(parents=True, exist_ok=True)
            with (output/'study.log').open('a' if resume else 'w') as stream:
                stream.write(log.read_text() if log.exists() else '')
            state.update(finished_utc=now(), wall_seconds=time.perf_counter()-started)
            write_json(output/'study_run.json', state)
            write_json(output/'input_config.json', cfg)
            source_snapshot(output)
    return output


def correlation_study(settings, output):
    """Train-only PCA/CCA with a held-out split and permutation control."""
    from study.correlation import load_features, fit_cca, permutation_null
    features = load_features(settings['dataset'])
    count = len(features['spectrum'])
    if count < 6:
        raise ValueError('CCA needs at least six configurations')
    rng = np.random.default_rng(settings.get('seed', 42))
    split = rng.permutation(count)
    ntest = max(2, int(np.ceil(count*settings.get('heldout_fraction', .2))))
    train, test = split[ntest:], split[:ntest]
    output.mkdir()
    write_json(output/'split.json', dict(train=train.tolist(), test=test.tolist()))
    rows = []
    for key in settings.get('features', ['V', 'H', 'susceptibility']):
        fit = fit_cca(features[key], features['spectrum'], train, test,
                      pca_components=settings.get('pca_components', 20),
                      cca_components=settings.get('cca_components', 3),
                      seed=settings.get('seed', 42))
        null = permutation_null(fit, repetitions=settings.get('permutations', 99), seed=settings.get('seed', 42))
        rows.append(dict(feature=key, train_correlations=fit['train_correlations'].tolist(),
                         test_correlations=fit['test_correlations'].tolist(),
                         permutation_null=null.tolist()))
    write_json(output/'correlations.json', rows)
