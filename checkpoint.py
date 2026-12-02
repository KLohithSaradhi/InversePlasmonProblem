"""Durable forward-computation cache for replaying interrupted deterministic runs."""
from contextlib import closing, contextmanager
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import importlib.metadata

import numpy as np
import torch


def recovery_fingerprint(config):
    """Reject recovery when inputs, numerical/search code, or libraries changed."""
    from artifacts import source_files
    root = Path(__file__).resolve().parent
    sources = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in source_files()}
    payload = {'config': config, 'sources': sources, 'numpy': np.__version__, 'torch': torch.__version__}
    if config.get('problem', {}).get('objective', {}).get('type') == 'peaks':
        payload['scipy'] = importlib.metadata.version('scipy')
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class ForwardCheckpoint:
    """One worker, one SQLite cache. Each completed computation is committed.

    Recovery reconstructs search/RNG state from the same config and seed,
    reusing cached objective values and signatures by their exact inputs.
    It does not deserialize executable optimizer objects.
    """

    def __init__(self, path, fingerprint, recover_from=None):
        self.path, self.fingerprint = Path(path), fingerprint
        self.recover_from = Path(recover_from) if recover_from else None
        self.connection = None
        self.stats = {'objective_computed': 0, 'objective_restored': 0,
                      'signature_computed': 0, 'signature_restored': 0}

    def _open(self):
        if self.connection is not None:
            return self.connection
        # execute_run creates the output directory before the first forward call.
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            if self.recover_from is not None:
                uri = self.recover_from.resolve().as_uri() + '?mode=ro'
                with closing(sqlite3.connect(uri, uri=True)) as source:
                    stored = source.execute('SELECT fingerprint FROM identity').fetchone()
                    if stored != (self.fingerprint,):
                        raise ValueError('Recovery inputs/code/libraries differ from this checkpoint')
                    source.backup(connection)
            connection.execute('PRAGMA journal_mode=WAL')
            connection.execute('PRAGMA synchronous=FULL')
            connection.execute('CREATE TABLE IF NOT EXISTS identity (fingerprint TEXT NOT NULL)')
            stored = connection.execute('SELECT fingerprint FROM identity').fetchone()
            if stored is None:
                connection.execute('INSERT INTO identity VALUES (?)', (self.fingerprint,))
            elif stored != (self.fingerprint,):
                raise ValueError('Checkpoint fingerprint mismatch')
            connection.execute('CREATE TABLE IF NOT EXISTS computations '
                               '(kind TEXT, key TEXT, value BLOB, PRIMARY KEY(kind, key))')
            connection.commit()
        except BaseException:
            connection.close()
            raise
        self.connection = connection
        self.recover_from = None
        return connection

    def get(self, kind, key, compute):
        connection = self._open()
        row = connection.execute('SELECT value FROM computations WHERE kind=? AND key=?', (kind, key)).fetchone()
        if row is not None:
            self.stats[f'{kind}_restored'] += 1
            return np.load(io.BytesIO(row[0]), allow_pickle=False)
        value = np.asarray(compute())
        if not np.isfinite(value).all():
            raise ValueError('Cannot checkpoint nonfinite computation')
        buffer = io.BytesIO()
        np.save(buffer, value, allow_pickle=False)
        with connection:
            connection.execute('INSERT INTO computations VALUES (?,?,?)', (kind, key, buffer.getvalue()))
        self.stats[f'{kind}_computed'] += 1
        return value

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


@contextmanager
def checkpoint_forward_calls(cache):
    """Process-local hooks for a dedicated worker; restore methods on exit."""
    from problem import PlasmonProblem
    from distances import SusceptibilityDistance, DownsampledSpectrumDistance
    from descriptor_distances import DescriptorDistance
    original_evaluate = PlasmonProblem.evaluate
    original_metrics = PlasmonProblem.evaluate_metrics
    classes = (SusceptibilityDistance, DownsampledSpectrumDistance, DescriptorDistance)
    originals = {cls: cls._compute_signature for cls in classes}
    prefixes = {}

    def prefix(owner, settings):
        key = id(owner)
        if key not in prefixes:
            prefixes[key] = (owner, hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest())
        return prefixes[key][1]

    def evaluate(problem, candidate):
        key = prefix(problem, problem.to_config()) + ':' + problem.coordinates(candidate).numpy().tobytes().hex()
        def compute():
            metrics = original_metrics(problem, candidate)
            return np.frombuffer(json.dumps(metrics, allow_nan=False).encode(), dtype=np.uint8)
        encoded = cache.get('objective', key, compute)
        metrics = json.loads(encoded.tobytes())
        problem._last_evaluation_metrics = metrics
        problem._last_evaluation_candidate = problem.coordinates(candidate).numpy().copy()
        return metrics['objective']

    def signature_wrapper(original):
        def signature(metric, sites):
            key = prefix(metric, {"distance": metric.settings(), "problem": metric.problem.to_config()}) + ':' + ','.join(map(str, sites))
            return cache.get('signature', key, lambda: original(metric, sites))
        return signature

    PlasmonProblem.evaluate = evaluate
    for cls, original in originals.items():
        cls._compute_signature = signature_wrapper(original)
    try:
        yield
    finally:
        PlasmonProblem.evaluate = original_evaluate
        for cls, original in originals.items():
            cls._compute_signature = original
        cache.close()
