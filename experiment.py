"""Canonical evaluation lifecycle for FastMap and experimental hop strategies."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import io,json,os,random,sqlite3,time
import numpy as np
import torch
from optimizer import create_optimizer
from problem import PlasmonProblem
from artifacts import now,write_json,merged,source_snapshot
from random_search import RandomController
from gradient_moves import GradientOracle,ranked_hops
DISTANCE_KINDS=('susceptibility','bare_transitions','downsampled_spectrum','casida','compressed_casida','fsum','coulomb_eigenvalues')
class BudgetExpired(Exception):
    pass

class _TrialBase:

    def __init__(self, plan, base, case, n, method, seed, root, master):
        self.plan = plan
        self.base = base
        self.n = n
        self.method = method
        self.seed = seed
        self.root = root
        self.master = master
        root.mkdir(parents=True, exist_ok=False)
        problem_config = deepcopy(base['problem'])
        problem_config.update(n_points=n, frequency_resolution=plan['true_frequency_count']); problem_config.setdefault('spectrum_backend', 'paired')
        self.problem = PlasmonProblem.from_config(problem_config)
        with np.load(case) as arrays:
            self.target_positions = arrays['positions'].copy()
            self.problem.target_spectrum = tuple(arrays['spectrum'])
        self.solver = deepcopy(base['solver'])
        self.solver['search']['round_evaluation_budget'] = plan.get('round_evaluation_budget', 16)
        self.solver['run'].update(seed=seed, evaluation_budget=1000000000, cache_objectives=True)
        self.cache = {}
        self.rows = []
        self.best_loss = float('inf')
        self.best_sites = None
        self.best_metrics = None
        self.cache_hits = 0
        self.gradient_calls = 0
        self.gradient_cache_hits = 0
        self.gradient_failures = 0
        self.proxy_seconds = 0.0
        self.ranking_seconds = 0.0
        self.fastmap_requests = 0
        self.random = np.random.default_rng(seed + 10007 * n)
        self.db = sqlite3.connect(root / 'evaluations.sqlite3')
        self.db.execute('CREATE TABLE evaluations (sites TEXT PRIMARY KEY, positions BLOB, spectrum BLOB, metrics TEXT, seconds REAL, elapsed REAL, within_budget INTEGER)')
        self.events = (root / 'evaluations.jsonl').open('x')
        self.proposals = (root / 'proposals.jsonl').open('x')
        (root / 'gradients').mkdir()
        write_json(root / 'config.json', {'problem': problem_config, 'solver': self.solver, 'method': method, 'wall_budget_seconds': plan['seconds_per_trial'], 'note': 'The solver evaluation ceiling is deliberately inactive; the external wall deadline controls this run.'})
        self.started = time.perf_counter()
        self.deadline = self.started + plan['seconds_per_trial']
        self.optimizer = RandomController(self.problem) if method == 'random_search' else create_optimizer(self.problem, **self.solver)
        self.codec = self.optimizer.metric.codec
        self.sampler = self.optimizer.sampler

    def check(self):
        if (self.master / 'STOP').exists():
            raise KeyboardInterrupt('Pilot STOP requested')
        if time.perf_counter() >= self.deadline:
            raise BudgetExpired()

    def evaluate(self, candidate, phase, proposal=None):
        self.check()
        sites = self.codec.encode(candidate)
        if sites in self.cache:
            self.cache_hits += 1
            spectrum, metrics = self.cache[sites]
            self.problem._last_evaluation_metrics = metrics
            self.problem._last_evaluation_candidate = np.asarray(candidate).copy().reshape(self.problem.n_dimensions, self.n)
            return metrics['objective']
        clock = time.perf_counter()
        restored = None
        if self.plan.get('restore_database'):
            with sqlite3.connect('file:' + self.plan['restore_database'] + '?mode=ro', uri=True) as previous:
                restored = previous.execute('SELECT spectrum,metrics FROM evaluations WHERE sites=?', (','.join(map(str, sites)),)).fetchone()
        if restored:
            spectrum = np.load(io.BytesIO(restored[0]), allow_pickle=False)
            metrics = json.loads(restored[1])
            self.restored_evaluations = getattr(self, 'restored_evaluations', 0) + 1
        else:
            forward_clock=time.perf_counter()
            spectrum = self.problem.spectrum(candidate)
            forward_seconds=time.perf_counter()-forward_clock
            scoring_clock=time.perf_counter()
            metrics = self.problem.score_spectrum(spectrum)
            scoring_seconds=time.perf_counter()-scoring_clock
        seconds = time.perf_counter() - clock
        elapsed = time.perf_counter() - self.started
        within = elapsed <= self.plan['seconds_per_trial']
        self.cache[sites] = (spectrum, metrics)
        if within and metrics['objective'] < self.best_loss:
            self.best_loss = metrics['objective']
            self.best_sites = sites
            self.best_metrics = metrics
        self.problem._last_evaluation_metrics = metrics
        self.problem._last_evaluation_candidate = np.asarray(candidate).copy().reshape(self.problem.n_dimensions, self.n)

        def blob(array):
            stream = io.BytesIO()
            np.save(stream, array, allow_pickle=False)
            return stream.getvalue()
        self.db.execute('INSERT INTO evaluations VALUES (?,?,?,?,?,?,?)', (','.join(map(str, sites)), blob(self.codec.decode(sites)), blob(spectrum), json.dumps(metrics, allow_nan=False), seconds, elapsed, int(within)))
        self.db.commit()
        row = {'evaluation': len(self.rows) + 1, 'elapsed_seconds': elapsed, 'within_budget': within, 'phase': phase, 'sites': list(sites), 'loss': metrics['objective'], 'best_objective': self.best_loss if self.best_sites is not None else None, 'incumbent_peak_recall': self.best_metrics.get('peak_recall') if self.best_metrics else None, 'incumbent_spectrum_mse': self.best_metrics['spectrum_mse'] if self.best_metrics else None, 'objective_seconds': seconds, 'spectrum_seconds':forward_seconds if not restored else 0., 'scoring_seconds':scoring_seconds if not restored else 0., 'restored':bool(restored), 'utc': now(), 'proposal': proposal, **metrics}
        self.rows.append(row)
        self.events.write(json.dumps(row, allow_nan=False) + '\n')
        self.events.flush()
        if not within:
            raise BudgetExpired()
        return metrics['objective']

    def fastmap_step(self, phase):
        self.check()
        candidate = self.optimizer.ask()
        self.fastmap_requests += 1
        loss = self.evaluate(candidate.value, phase)
        self.optimizer.tell(candidate, loss)

    def run(self):
        status = 'complete'
        error = None
        try:
            for _ in range(self.plan['warm_start_evaluations']):
                self.fastmap_step('common_fastmap_warmstart')
            if self.method == 'fastmap':
                while True:
                    self.fastmap_step('fastmap')
            elif self.method == 'random_search':
                rng = np.random.default_rng(self.seed)
                while True:
                    self.check()
                    if len(self.cache) >= self.sampler.capacity:
                        raise StopIteration()
                    self.evaluate(self.problem.sample(int(rng.integers(2**63))), 'random_search')
            else:
                oracle = GradientOracle(self.target_positions, self.problem.physical, self.plan['proxy_stages'], mode_temperature=self.plan['mode_temperature'], mass_weight=self.plan['proxy_mass_weight']) if self.method == 'gradient_hops' else None
                cached_gradient = None
                cached_at = None
                cached_filename = None
                batch = 0
                while True:
                    self.check()
                    batch += 1
                    incumbent = self.best_sites
                    gradient = None
                    proxy_record = None
                    if oracle is not None:
                        stage = oracle.stage(min(0.999, (time.perf_counter() - self.started) / self.plan['seconds_per_trial']))
                        if cached_at != (incumbent, stage):
                            begin = time.perf_counter()
                            try:
                                cached_gradient, proxy_record = oracle.gradient(self.codec.decode(incumbent).reshape(self.problem.n_dimensions, self.n), stage)
                                self.gradient_calls += 1
                                cached_at = (incumbent, stage)
                                cached_filename = f'gradients/gradient_{self.gradient_calls:04d}.npz'
                                np.savez_compressed(self.root / cached_filename, gradient=cached_gradient, sites=incumbent, frequencies=np.linspace(0.1, 30.0, self.plan['proxy_stages'][stage]['frequency_count']), spectrum=oracle.last_spectrum, target=oracle.targets[stage].numpy(), stage=stage)
                            except (FloatingPointError, torch.linalg.LinAlgError) as failure:
                                self.gradient_failures += 1
                                cached_gradient = None
                                cached_at = None
                                cached_filename = None
                                proxy_record = {'error': str(failure), 'stage': stage, 'numerical_fallback': True}
                            self.proxy_seconds += time.perf_counter() - begin
                        else:
                            self.gradient_cache_hits += 1
                        gradient = cached_gradient
                    self.check()
                    begin = time.perf_counter()
                    candidates = ranked_hops(self.codec, self.sampler, incumbent, gradient)
                    candidates = [r for r in candidates if r['sites'] not in self.cache]
                    if self.method == 'random_hops' or gradient is None:
                        self.random.shuffle(candidates)
                    selected = candidates[:self.plan['hops_per_batch']]
                    ranking = time.perf_counter() - begin
                    self.ranking_seconds += ranking
                    proposal_log = {'utc': now(), 'elapsed_seconds': time.perf_counter() - self.started, 'batch': batch, 'incumbent_sites': list(incumbent), 'proxy': proxy_record, 'gradient_reused': oracle is not None and proxy_record is None, 'ranking_seconds': ranking, 'gradient_file': cached_filename, 'eligible_unseen_hops': len(candidates), 'selected': [{**r, 'sites': list(r['sites'])} for r in selected]}
                    self.proposals.write(json.dumps(proposal_log, allow_nan=False) + '\n')
                    self.proposals.flush()
                    for proposal in selected:
                        self.evaluate(self.codec.decode(proposal['sites']), self.method, {k: v for k, v in proposal.items() if k != 'sites'})
                    for _ in range(self.plan['fastmap_exploration_per_batch']):
                        self.fastmap_step('fastmap_exploration')
        except BudgetExpired:
            pass
        except StopIteration:
            status = 'search_exhausted'
        except KeyboardInterrupt as failure:
            status = 'interrupted'
            error = str(failure)
        except BaseException as failure:
            status = 'failed'
            error = f'{type(failure).__name__}: {failure}'
            raise
        finally:
            search_seconds = time.perf_counter() - self.started
            self.events.close()
            self.proposals.close()
            self.db.close()
            result = {'status': status, 'error': error, 'method': self.method, 'n_points': self.n, 'seed': self.seed, 'wall_budget_seconds': self.plan['seconds_per_trial'], 'search_wall_seconds': search_seconds, 'budget_overrun_seconds': max(0, search_seconds - self.plan['seconds_per_trial']), 'computed_true_evaluations': len(self.rows), 'budgeted_evaluations': sum((r['within_budget'] for r in self.rows)), 'cache_hits': self.cache_hits, 'gradient_calls': self.gradient_calls, 'gradient_cache_hits': self.gradient_cache_hits, 'gradient_numerical_failures': self.gradient_failures, 'proxy_seconds': self.proxy_seconds, 'hop_ranking_seconds': self.ranking_seconds, 'fastmap_requests': self.fastmap_requests, 'distance': self.optimizer.metric.diagnostics(), 'objective_seconds': sum((r['objective_seconds'] for r in self.rows)), 'best_objective': self.best_loss if self.best_sites else None, 'objective_metrics': self.best_metrics, 'best_sites': list(self.best_sites) if self.best_sites else None, 'selection': 'minimum configured objective among evaluations completed within the wall budget; other metrics are analysis only', 'objective_settings': self.problem.objective_settings()}
            if self.best_sites is not None:
                spectrum, metrics = self.cache[self.best_sites]
                np.savez_compressed(self.root / 'best.npz', positions=self.codec.decode(self.best_sites).reshape(self.problem.n_dimensions, self.n), frequencies=self.problem.frequencies, spectrum=spectrum, target_positions=self.target_positions, target_spectrum=self.problem.target_spectrum)
            write_json(self.root / 'results.json', result)
        if self.best_sites is not None and status != 'interrupted':
            start = time.perf_counter()
            verified = self.problem.evaluate_metrics(self.codec.decode(self.best_sites))
            np.testing.assert_allclose(verified['objective'], self.best_loss, rtol=1e-09, atol=1e-12)
            result['verification_seconds'] = time.perf_counter() - start
            result['verified_peak_loss'] = verified['objective']
            write_json(self.root / 'results.json', result)
        return result

def dimension_base(base, dimensions, distance_kind=None):
    if type(dimensions) is not int or dimensions < 1:
        raise ValueError('dimensions must be a positive integer')
    result = deepcopy(base)
    result['solver']['embedding']['dimensions'] = dimensions
    if distance_kind is not None:
        if distance_kind not in DISTANCE_KINDS:
            raise ValueError('Unsupported distance in controlled comparison')
        if result['solver'].get('distance', {}).get('type') != distance_kind:
            result['solver']['distance'] = {'type': distance_kind}
    return result

class _EmbeddingTrial(_TrialBase):
    """Reuse the audited true evaluator, deadline handling, and verification."""

    def __init__(self, plan, base, case, n, dimensions, seed, root, master, distance_kind=None):
        self.dimensions = dimensions
        self.distance_kind = distance_kind or base['solver']['distance']['type']
        super().__init__(plan, dimension_base(base, dimensions, distance_kind), case, n, plan.get('method', 'fastmap'), seed, root, master)
        clock = time.perf_counter()
        self.initialization_seconds = clock - self.started
        write_json(root / 'initial_pool.json', {'sites': [list(self.codec.encode(x)) for x in self.optimizer.candidates], 'n_points': n, 'seed': seed, 'dimensions': dimensions, 'distance_kind': self.distance_kind, 'sampling': self.solver['sampling']})
        self.initial_pool_logging_seconds = time.perf_counter() - clock
        self.embedding_snapshots = []
        self.embedding_snapshot_seconds = 0.0
        self._snapshot_round = None
        if plan.get('record_embeddings', False):
            (root / 'embeddings').mkdir()
        self.check()

    def fastmap_step(self, phase):
        if not self.plan.get('record_embeddings', False):
            return super().fastmap_step(phase)
        self.check()
        candidate = self.optimizer.ask()
        self.fastmap_requests += 1
        current = self.optimizer._round_number
        if current != self._snapshot_round:
            clock = time.perf_counter()
            points = self.optimizer._points.copy()
            indices = self.optimizer._pool_indices
            sites = np.array([self.codec.encode(self.optimizer.candidates[i]) for i in indices], dtype=np.int64)
            relative = f'embeddings/round_{current:04d}.npz'
            np.savez_compressed(self.root / relative, coordinates=points, sites=sites, candidate_indices=indices)
            tolerance = 64 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(points))))
            record = {'round': current, 'dimensions': self.dimensions, 'distance_kind': self.distance_kind, 'active_coordinates': int(np.count_nonzero(np.ptp(points, axis=0) > tolerance)), 'active_tolerance': tolerance, 'path': relative, 'elapsed_seconds': time.perf_counter() - self.started}
            with (self.root / 'embedding_observations.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            self.embedding_snapshot_seconds += time.perf_counter() - clock
            self.embedding_snapshots.append(record)
            self._snapshot_round = current
        loss = self.evaluate(candidate.value, phase)
        self.optimizer.tell(candidate, loss)

    def run(self):
        result = super().run()
        result.update(dimensions=self.dimensions, distance_kind=self.distance_kind, initial_pool_logging_seconds=self.initial_pool_logging_seconds, initialization_seconds=self.initialization_seconds, embedding_snapshot_seconds=self.embedding_snapshot_seconds, embedding_snapshots=self.embedding_snapshots, algorithm_diagnostics=self.optimizer._result_details()['diagnostics'])
        write_json(self.root / 'results.json', result)
        return result

class ExperimentTrial(_EmbeddingTrial):

    def check(self):
        super().check()
        if len(self.rows) >= self.plan['evaluation_budget']:
            raise BudgetExpired()

    def evaluate(self, candidate, phase, proposal=None):
        value = super().evaluate(candidate, phase, proposal)
        count = len(self.rows)
        elapsed = time.perf_counter() - self.started
        seconds = elapsed / count
        write_json(self.root / 'heartbeat.json', {'utc': now(), 'status': 'running', 'evaluations': count, 'evaluation_budget': self.plan['evaluation_budget'], 'elapsed_seconds': elapsed, 'seconds_per_evaluation': seconds, 'estimated_remaining_seconds': seconds * (self.plan['evaluation_budget'] - count), 'best_objective': self.best_loss, 'incumbent_peak_recall': self.best_metrics.get('peak_recall'), 'incumbent_analysis_MSE': self.best_metrics['spectrum_mse']})
        if count % 100 == 0:
            print(json.dumps({'utc': now(), 'evaluations': count, 'best_objective': self.best_loss, 'recall': self.best_metrics.get('peak_recall'), 'elapsed_seconds': elapsed}), flush=True)
        return value

    def run(self):
        config_path = self.root / 'config.json'
        config = json.loads(config_path.read_text())
        config.update(unique_evaluation_budget=self.plan['evaluation_budget'], note='External unique-evaluation limit controls this run; wall deadline is a safety cap. Cached queries do not consume fresh evaluations. Only the configured objective selects incumbents.')
        write_json(config_path, config)
        result = super().run()
        reached = sum(row['within_budget'] for row in self.rows) == self.plan['evaluation_budget']
        if result['status'] == 'complete' and (not reached):
            result['status'] = 'wall_cap_reached'
        result.update(evaluation_budget=self.plan['evaluation_budget'], termination='evaluation_budget' if reached else result['status'], selection='Minimum configured objective; all other metrics are analysis only.', started_utc=self.rows[0]['utc'] if self.rows else None, finished_utc=now())
        eligible = [row for row in self.rows if row['within_budget']]
        if eligible and 'peak_recall' in eligible[0]:
            retrospective = max(eligible, key=lambda row: (row['peak_recall'], -row['loss']))
            result['best_encountered_recall'] = retrospective['peak_recall']
            result['best_recall_evaluation'] = retrospective['evaluation']
            result['best_recall_peak_loss'] = retrospective['loss']
            spectrum, _ = self.cache[tuple(retrospective['sites'])]
            np.savez_compressed(self.root / 'best_recall_analysis_only.npz', positions=self.codec.decode(retrospective['sites']).reshape(self.problem.n_dimensions, self.n), frequencies=self.problem.frequencies, spectrum=spectrum, target_spectrum=self.problem.target_spectrum)
        np.savez_compressed(self.root / 'candidate_archive.npz', sites=np.array([self.codec.encode(x) for x in self.optimizer.candidates], dtype=np.int64) if self.method != 'random_search' else np.array(list(self.cache)))
        write_json(self.root / 'results.json', result)
        write_json(self.root / 'heartbeat.json', {'utc': now(), 'status': result['status'], 'evaluations': len(self.rows), 'evaluation_budget': self.plan['evaluation_budget'], 'elapsed_seconds': result['search_wall_seconds'], 'estimated_remaining_seconds': 0 if reached else None})
        return result

Trial=_TrialBase
DimensionTrial=_EmbeddingTrial
FixedEvaluationTrial=ExperimentTrial


