"""Opt-in FMED mutation: latent proposals, differentiable decoding, legal repair.

The inner loss matches exact bare-transition W1 distances to nearby reference
objects. It never computes a spectrum or uses a target spectrum/peak score.
"""
from dataclasses import asdict, dataclass
import math
import time

import numpy as np
import torch

from forward import _fermi_function, interaction_matrices
from mutations import SamplingBatch
from instrumentation import computation_event


@dataclass(frozen=True)
class DecoderConfig:
    type: str = 'embedding_decoder'
    objective: str = 'anchor_distances'
    fraction: float = .8
    neighbors: int = 10
    gradient_steps: int = 16
    backtracking_steps: int = 6
    step_size: float = .05
    trust_radius_steps: float = 4.
    noise_fraction: float = .03
    repair_steps: int = 2
    repair_trials: int = 8

    def __post_init__(self):
        if self.type != 'embedding_decoder':
            raise ValueError('Unknown mutation type')
        if self.objective not in ('anchor_distances', 'projection'):
            raise ValueError('Unknown decoder objective')
        for name in ('neighbors', 'gradient_steps', 'backtracking_steps', 'repair_trials'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.repair_steps) is not int or self.repair_steps < 0:
            raise ValueError('repair_steps must be a nonnegative integer')
        for name in ('fraction', 'step_size', 'trust_radius_steps', 'noise_fraction'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not 0 < self.fraction <= 1 or self.step_size <= 0 or self.trust_radius_steps <= 0:
            raise ValueError('Invalid decoder fraction, step size or trust radius')


def bare_transitions(positions, physical):
    """Exact production eligibility; differentiation is within each active set.

    Eigh eigenvalue derivatives do not require eigenvector derivatives. Hard
    eligibility and sorting are piecewise operations, rechecked at every step.
    """
    r = torch.as_tensor(positions, dtype=torch.float64)
    distances = torch.linalg.vector_norm(r.T[:, None, :] - r.T[None, :, :], dim=-1)
    h = interaction_matrices(distances, **{k: physical[k] for k in
        ('q', 'electron_charge', 'epsilon_b', 'u0')})[1]
    energies = torch.linalg.eigh(h).eigenvalues
    f = _fermi_function(energies, **{k: physical[k] for k in
        ('fermi_level', 'boltzmann_constant', 'temperature')})
    i, j = torch.triu_indices(len(energies), len(energies), offset=1)
    delta = energies[j] - energies[i]
    keep = (delta > 0) & ((f[i] - f[j]) > 0)
    values = delta[keep]
    return values.sort().values if len(values) else energies[:1] * 0


def quantile_segments(n, m):
    """Constant quantile intervals for exact uniform empirical W1."""
    edges = np.unique(np.r_[np.arange(n + 1) / n, np.arange(m + 1) / m])
    middle = (edges[1:] + edges[:-1]) / 2
    return (torch.as_tensor(np.minimum((middle * n).astype(int), n - 1)),
            torch.as_tensor(np.minimum((middle * m).astype(int), m - 1)),
            torch.as_tensor(np.diff(edges), dtype=torch.float64))


def uniform_w1(left, right, segments=None):
    left, right = left.sort().values, right.sort().values
    i, j, weights = segments if segments is not None else quantile_segments(len(left), len(right))
    return ((left[i] - right[j]).abs() * weights).sum()


class FrozenProjection:
    """Autograd equivalent of this fitted model's out-of-sample get_coord."""
    def __init__(self, model):
        self.pivots = []
        self.references = {}
        self.segments = {}
        self.pivot_tolerance = 8 * np.sqrt(np.finfo(float).eps) * max(
            1., max(pair[2] for pair in model.pivot_pairs))
        self.active = np.array([pair[2] > self.pivot_tolerance for pair in model.pivot_pairs])
        for a, b, distance, pa, pb in model.pivot_pairs:
            # Tiny pivot lengths amplify floating-point W1 differences during
            # division. Exclude these axes from the decoder, not from FastMap.
            self.pivots.append((a, b, distance if distance > self.pivot_tolerance else 0.,
                torch.tensor(pa.copy()), torch.tensor(pb.copy())))
            for index in (a, b):
                signature = model.objects[index]
                if not np.all(signature[:, 1] == signature[0, 1]):
                    raise ValueError('Projection requires uniform W1 signatures')
                self.references[index] = torch.tensor(signature[:, 0].copy(), dtype=torch.float64).sort().values

    def __call__(self, values):
        distances, coordinates = {}, []
        for k, (a, b, length, pa, pb) in enumerate(self.pivots):
            if length == 0:
                coordinates.append(values.sum() * 0)
                continue
            for index in (a, b):
                if index not in distances:
                    reference = self.references[index]
                    key = (len(values), len(reference))
                    if key not in self.segments:
                        self.segments[key] = quantile_segments(*key)
                    distances[index] = uniform_w1(values, reference, self.segments[key])
            previous = torch.stack(coordinates) if coordinates else values[:0]
            da = distances[a].square() - (pa[:k] - previous).square().sum()
            db = distances[b].square() - (pb[:k] - previous).square().sum()
            coordinates.append((da + length * length - db) / (2 * length))
        return torch.stack(coordinates)


class DecoderObjective:
    def __init__(self, physical, references, target_distances, *, projector=None,
                 target_coordinates=None, mode='anchor_distances'):
        self.physical = physical
        self.references = [torch.tensor(a[:, 0].copy(), dtype=torch.float64).sort().values for a in references]
        if any(not np.allclose(a[:, 1], a[0, 1], rtol=0, atol=0) for a in references):
            raise ValueError('Decoder currently requires uniform descriptor weights')
        self.targets = torch.as_tensor(target_distances, dtype=torch.float64)
        positive = self.targets[self.targets > 0]
        self.scale = max(float(positive.median()) if len(positive) else 1., 1e-6)
        self.segments = {}
        self.calls = 0
        self.projector = projector
        self.coordinates = None if target_coordinates is None else torch.tensor(target_coordinates, dtype=torch.float64)
        self.mode = mode
        if mode == 'projection' and (projector is None or self.coordinates is None):
            raise ValueError('Projection objective needs a frozen map and target coordinates')

    def __call__(self, positions):
        values = bare_transitions(positions, self.physical)
        self.calls += 1
        if self.mode == 'projection':
            difference = (self.projector(values) - self.coordinates) / self.scale
            return difference[self.projector.active].square().sum()
        distances = []
        for reference in self.references:
            key = (len(values), len(reference))
            if key not in self.segments:
                self.segments[key] = quantile_segments(*key)
            distances.append(uniform_w1(values, reference, self.segments[key]))
        return ((torch.stack(distances) - self.targets) / self.scale).square().mean()


def continuous_decode(initial, objective, bounds, spacing, config):
    """Projected gradient with bounded backtracking and a collision guard."""
    started = time.perf_counter()
    r = torch.tensor(np.asarray(initial).copy(), dtype=torch.float64)
    limit = config.trust_radius_steps * spacing
    upper_bound = torch.as_tensor(bounds, dtype=torch.float64)[:, None]
    lower = (r - limit).clamp_min(0)
    upper = torch.minimum(r + limit, upper_bound)
    trace = []
    with torch.no_grad():
        initial_loss = float(objective(r))
    forward_seconds = time.perf_counter() - started
    backward_seconds = backtracking_seconds = 0.
    loss = initial_loss
    if not math.isfinite(loss):
        raise FloatingPointError('Nonfinite initial decoder loss')
    for step in range(config.gradient_steps):
        r = r.detach().requires_grad_(True)
        clock = time.perf_counter()
        value = objective(r)
        forward_seconds += time.perf_counter() - clock
        clock = time.perf_counter()
        gradient = torch.autograd.grad(value, r)[0]
        backward_seconds += time.perf_counter() - clock
        norm = float(torch.linalg.vector_norm(gradient))
        if not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError('Nonfinite decoder gradient')
        accepted = False
        size = config.step_size
        attempts = 0
        if norm > 1e-14:
            direction = gradient / norm
            clock = time.perf_counter()
            for attempts in range(1, config.backtracking_steps + 1):
                candidate = torch.maximum(lower, torch.minimum(upper, r.detach() - size * direction))
                separation = torch.pdist(candidate.T)
                if len(separation) and float(separation.min()) < spacing * .2:
                    size *= .5
                    continue
                with torch.no_grad():
                    candidate_loss = float(objective(candidate))
                if math.isfinite(candidate_loss) and candidate_loss < loss - 1e-14:
                    r = candidate
                    loss = candidate_loss
                    accepted = True
                    break
                size *= .5
            backtracking_seconds += time.perf_counter() - clock
        trace.append({'step': step + 1, 'loss': loss, 'gradient_norm': norm,
            'accepted': accepted, 'step_size': size, 'backtracking_attempts': attempts})
        if not accepted:
            break
    return r.detach().numpy(), {'initial_loss': initial_loss, 'continuous_loss': loss, 'trace': trace,
        'continuous_seconds': time.perf_counter() - started, 'forward_seconds': forward_seconds,
        'backward_seconds': backward_seconds, 'backtracking_seconds': backtracking_seconds}


def snap_unique(positions, codec):
    """Minimum squared-displacement assignment to distinct legal grid sites."""
    from scipy.optimize import linear_sum_assignment
    grid = np.array(np.unravel_index(np.arange(codec.problem.n_grid_sites), codec.problem.grid_shape)).T
    grid = grid * codec.problem.grid_spacing
    cost = ((np.asarray(positions).T[:, None, :] - grid[None, :, :]) ** 2).sum(axis=-1)
    _, columns = linear_sum_assignment(cost)
    return codec.validate_sites(columns)


def repair_grid(key, objective, sampler, config):
    """Rank feasible hops by gradient, test bounded proposals with exact loss.

    Return the best *unseen* endpoint encountered; search may traverse seen keys.
    No rejected repair candidate is registered as a generated child.
    """
    codec = sampler.codec
    best_key, best_loss = None, float('inf')
    tested = 0
    visited = set()

    def score(candidate):
        nonlocal best_key, best_loss, tested
        r = torch.tensor(codec.decode(candidate).reshape(codec.problem.n_dimensions, -1), dtype=torch.float64)
        with torch.no_grad():
            value = float(objective(r))
        tested += 1
        visited.add(candidate)
        if candidate not in sampler.seen and value < best_loss:
            best_key, best_loss = candidate, value
        return value

    loss = snapped_loss = score(key)
    for _ in range(config.repair_steps):
        positions = codec.decode(key).reshape(codec.problem.n_dimensions, -1)
        r = torch.tensor(positions, dtype=torch.float64, requires_grad=True)
        gradient = torch.autograd.grad(objective(r), r)[0].detach().numpy()
        if not np.isfinite(gradient).all():
            break
        indices = {site: i for i, site in enumerate(key)}
        hops = []
        for source, destination in sampler.local_hops(key):
            candidate = tuple(sorted((set(key) - {source}) | {destination}))
            if candidate in visited:
                continue
            column = indices[source]
            new_position = np.asarray(np.unravel_index(destination, codec.problem.grid_shape)) * codec.problem.grid_spacing
            predicted = float(gradient[:, column] @ (new_position - positions[:, column]))
            hops.append((predicted, candidate))
        next_key, next_loss = key, loss
        for _, candidate in sorted(hops)[:config.repair_trials]:
            value = score(candidate)
            if value < next_loss:
                next_key, next_loss = candidate, value
        if next_key == key:
            break
        key, loss = next_key, next_loss
    return best_key, {'snapped_loss': snapped_loss,
        'repaired_loss': best_loss if best_key is not None else None, 'repair_evaluations': tested}


class EmbeddingDecoderMutation:
    def __init__(self, problem, config, seed):
        self.config = DecoderConfig(**config)
        if problem.n_points > 30:
            raise ValueError('The experimental gradient decoder is limited to N<=30')
        self.problem = problem
        self.rng = np.random.default_rng(seed + 7919)
        self.records = []
        self.seconds = 0.

    def children(self, sampler, metric, model, points, pool_indices, candidates,
                 parent_ids, probabilities, count, round_number):
        started = time.perf_counter()
        config, batch = self.config, SamplingBatch()
        local = {index: i for i, index in enumerate(pool_indices)}
        parent_sites = [sampler.codec.encode(candidates[index]) for index in parent_ids]
        sampler.register(parent_sites)
        active = np.ptp(points, axis=0) > 64 * np.finfo(float).eps * max(1., float(np.abs(points).max()))
        diameter = float(np.linalg.norm(np.ptp(points[:, active], axis=0)))
        desired = min(count, int(math.floor(config.fraction * count)))
        projector = FrozenProjection(model)
        # Share proposal support across the two decoder objectives. Never add
        # exploration noise along an axis defined only by a tiny pivot.
        active &= projector.active
        # Every target and its references belong to this one frozen fitted map.
        for attempt in range(desired):
            batch.attempts += 1
            clock = time.perf_counter()
            a = int(self.rng.choice(len(parent_ids), p=probabilities))
            b = int(self.rng.choice(len(parent_ids), p=probabilities))
            if len(parent_ids) > 1 and b == a:
                b = (a + int(self.rng.integers(1, len(parent_ids)))) % len(parent_ids)
            za, zb = points[local[parent_ids[a]]], points[local[parent_ids[b]]]
            alpha = float(self.rng.uniform(.15, .6))
            target = (1 - alpha) * za + alpha * zb
            noise = self.rng.normal(size=int(active.sum()))
            target = target.copy()
            if active.any():
                target[active] += noise * config.noise_fraction * diameter / math.sqrt(int(active.sum()))
            neighbor_local = np.argsort(np.linalg.norm(points - target, axis=1), kind='stable')[:config.neighbors]
            reference_ids = [pool_indices[int(i)] for i in neighbor_local]
            reference_sites = [sampler.codec.encode(candidates[i]) for i in reference_ids]
            references = [metric.signature_from_sites(sites) for sites in reference_sites]
            distances = np.linalg.norm(points[neighbor_local] - target, axis=1)
            seed_sites = reference_sites[0]
            initial = sampler.codec.decode(seed_sites).reshape(self.problem.n_dimensions, -1)
            objective = DecoderObjective(self.problem.physical, references, distances,
                projector=projector, target_coordinates=target, mode=config.objective)
            record = {'round': round_number, 'query': len(self.records) + 1,
                'target': target.tolist(), 'reference_indices': reference_ids, 'objective_mode': config.objective,
                'reference_sites': [list(s) for s in reference_sites],
                'target_distances': distances.tolist(), 'normalization_scale': objective.scale,
                'parent_indices': [int(parent_ids[a]), int(parent_ids[b])], 'alpha': alpha,
                'seed_sites': list(seed_sites), 'initial_positions': initial.tolist()}
            if projector is not None:
                record.update(projection_active_axes=np.flatnonzero(projector.active).tolist(),
                    pivot_tolerance=projector.pivot_tolerance)
            try:
                continuous, trace = continuous_decode(initial, objective, self.problem.bounds,
                    self.problem.grid_spacing, config)
                clock_snap = time.perf_counter()
                snapped = snap_unique(continuous, sampler.codec)
                snap_seconds = time.perf_counter() - clock_snap
                clock_repair = time.perf_counter()
                key, repair = repair_grid(snapped, objective, sampler, config)
                record.update(trace, **repair, continuous_positions=continuous.tolist(), snapped_sites=list(snapped),
                    snap_seconds=snap_seconds, repair_seconds=time.perf_counter() - clock_repair)
                if key is None:
                    record['status'] = 'no_unseen_repair'
                else:
                    signature = metric.signature_from_sites(key)
                    # Validate the differentiable kernel against production W1 at every endpoint.
                    exact = np.array([metric.between_signatures(signature, ref) for ref in references])
                    projected = model.get_coord(signature)
                    anchor_loss = float(np.mean(((exact - distances) / objective.scale) ** 2))
                    axes = projector.active
                    projection_loss = float(np.sum(((projected[axes] - target[axes]) / objective.scale) ** 2))
                    exact_loss = projection_loss if config.objective == 'projection' else anchor_loss
                    np.testing.assert_allclose(exact_loss, record['repaired_loss'], rtol=1e-8, atol=1e-10)
                    record.update(status='accepted', sites=list(key), exact_loss=exact_loss,
                        exact_anchor_loss=anchor_loss, exact_projection_loss=projection_loss,
                        achieved_coordinates=projected.tolist(),
                        latent_error=float(np.linalg.norm(projected - target)),
                        seed_latent_error=float(np.linalg.norm(points[neighbor_local[0]] - target)))
                    sampler._accept(batch, key, 'embedding_decoder', a)
            except (FloatingPointError, torch.linalg.LinAlgError, ValueError) as error:
                record.update(status='numerical_fallback', error=f'{type(error).__name__}: {error}')
            record.update(seconds=time.perf_counter() - clock, descriptor_calls=objective.calls)
            self.records.append(record)
            computation_event('embedding_decode', **record)
        # Reserve the non-decoder allocation for independent uniform restarts.
        restart_target = count - desired
        attempts = 0
        while batch.operators.count('restart') < restart_target and attempts < restart_target * sampler.config.attempts_per_child:
            attempts += 1
            batch.attempts += 1
            key = sampler._uniform()
            if key in sampler.seen:
                batch.duplicate_rejections += 1
                continue
            sampler._accept(batch, key, 'restart', None)
        sampler._finish(batch, count)  # Account once before the mixed-policy fallback.
        if len(batch.sites) < count:
            fallback = sampler.children(parent_sites, count - len(batch.sites), probabilities=probabilities)
            for name in ('sites', 'operators', 'parent_indices'):
                getattr(batch, name).extend(getattr(fallback, name))
            for name in ('attempts', 'duplicate_rejections', 'unavailable_moves'):
                setattr(batch, name, getattr(batch, name) + getattr(fallback, name))
            batch.stop_reason = fallback.stop_reason
        if len(batch.sites) == count:
            batch.stop_reason = 'requested_count_reached'
        self.seconds += time.perf_counter() - started
        return batch

    def diagnostics(self):
        return {'config': asdict(self.config), 'seconds': self.seconds,
            'queries': len(self.records), 'accepted': sum(r['status'] == 'accepted' for r in self.records),
            'records': self.records}
