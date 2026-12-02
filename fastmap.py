"""Canonical FastMap embedding and search engine. See docs/FASTMAP_PROVENANCE.md."""

from __future__ import annotations


# Source component: embedding/config.py
"""Settings that affect the FastMap embedding itself."""
from dataclasses import dataclass
import math

def positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive integer')

@dataclass(frozen=True)
class FastMapConfig:
    dimensions: int = 2
    pivot_iterations: int = 10
    threshold: float = 0.0

    def __post_init__(self) -> None:
        positive_int('embedding.dimensions', self.dimensions)
        positive_int('embedding.pivot_iterations', self.pivot_iterations)
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)) or (not math.isfinite(self.threshold)) or (self.threshold < 0):
            raise ValueError('embedding.threshold must be finite and nonnegative')


# Source component: embedding/fastmap.py
import numpy as np
import pickle
'\nFastMap() embeds a collection of labeled objects into Euclidean space via FastMap.\n'

class FastMap:
    """
    Initialize FastMapSVM() with a collection of objects and their lables and a user-specified distance function.
    objects:   A list of N objects. objects[i] is the i-th object, for i = 0, 1, 2, ..., N - 1.
    labels:    A list/array of lables of the objects above in the same order.
    dist_func: A user-specified symmetric distance function.
               It should take two input variables (objects) x1 and x2 that have the same data type as objects[i].
               It should return a non-negative real number, the distance between the two given objects x1 and x2.
    """

    def __init__(self, objects, labels, dist_func, rng=None):
        self.N = len(objects)
        self.objects = objects
        self.labels = labels
        self.dist_func = dist_func
        self.rng = rng
    '\n    Embed the objects into K-dimensional Euclidean space via FastMap.\n    K:                  A user-specified value of K.\n    max_iters:          Maximum number of iterations used for identifying pivots (farthest pair of two objects).\n    e:                  A threshold value used for detecting diminishing returns.\n    enable_grid_search: A Boolean flag indicates whether grid-search will be used for hyperparameter tuning of SVM.\n                        If there is a class having less than 5 objects, the grid-search will always be disabled.\n    '

    def fit(self, K, max_iters=10, e=0, model_name=None):
        self.fastmap(K, max_iters, e)
        if model_name:
            self.save_model(model_filename=model_name)
    '\n    Embed the objects into K-dimensional Euclidean space via FastMap.\n    K:         A user-specified value of K.\n    max_iters: Maximum number of iterations used for identifying pivots (farthest pair of two objects).\n    e:         A threshold value used for detecting diminishing returns.\n    '

    def fastmap(self, K, max_iters, e):
        self.K = K
        self.P = np.zeros((self.N, K))
        self.pivot_pairs = []
        '\n        The meaning of the name of the distance variables is explained as follows with the example of d_ai_new2.\n        For d_ai_new2, "d_ai" means the distance between objects Oa and Oi for i = 0, 1, 2, ..., N - 1,\n        "new" means the new distance in the current iteration, and "2" means square of the distance.\n        For example, d_ai_new2[j] is the square of the new distance in the current iteration between Oa and Oj.\n        '
        for k in range(K):
            Oa = np.random.randint(self.N) if self.rng is None else int(self.rng.integers(self.N))
            Ob = Oa
            for t in range(max_iters):
                d_ai = self.single_source_distances(Oa)
                d_ai_new2 = np.power(d_ai, 2) - np.sum(np.power(self.P[Oa, :k] - self.P[:, :k], 2), axis=1)
                Oc = np.argmax(d_ai_new2)
                if Oc == Ob:
                    break
                else:
                    Ob = Oa
                    Oa = Oc
                    d_ib_new2 = d_ai_new2
            d_ai = self.single_source_distances(Oa)
            d_ib = self.single_source_distances(Ob)
            d_ai_new2 = np.power(d_ai, 2) - np.sum(np.power(self.P[Oa, :k] - self.P[:, :k], 2), axis=1)
            d_ib_new2 = np.power(d_ib, 2) - np.sum(np.power(self.P[Ob, :k] - self.P[:, :k], 2), axis=1)
            d_ab_new2 = d_ai_new2[Ob]
            if d_ab_new2 <= e:
                self.P[:, k] = 0
                self.pivot_pairs.append((Oa, Ob, 0.0, self.P[Oa].copy(), self.P[Ob].copy()))
                continue
            d_ab_new = np.sqrt(d_ab_new2)
            self.P[:, k] = (d_ai_new2 + d_ab_new2 - d_ib_new2) / (2 * d_ab_new)
            self.pivot_pairs.append((Oa, Ob, d_ab_new, self.P[Oa], self.P[Ob]))
    '\n    Compute the distances between objects[Os] and objects[i] for i = 0, 1, 2, ..., N - 1.\n    Os:     Index of the given source object.\n    return: A numpy array with length N. The i-th entry of the array is the distance between objects[s] and objects[i].\n    '

    def single_source_distances(self, Os):
        d_si = np.zeros(self.N)
        for i in range(self.N):
            if i != Os:
                d_si[i] = self.dist_func(self.objects[Os], self.objects[i])
        return d_si

    def get_coord(self, object_q):
        p = np.zeros(self.K)
        for k in range(self.K):
            Oa, Ob, d_ab_cur, Pa, Pb = self.pivot_pairs[k]
            if d_ab_cur == 0:
                continue
            d_aq = self.dist_func(self.objects[Oa], object_q)
            d_qb = self.dist_func(object_q, self.objects[Ob])
            d_aq_cur2 = np.power(d_aq, 2) - np.sum(np.power(Pa[:k] - p[:k], 2))
            d_qb_cur2 = np.power(d_qb, 2) - np.sum(np.power(p[:k] - Pb[:k], 2))
            p[k] = (d_aq_cur2 + np.power(d_ab_cur, 2) - d_qb_cur2) / (2 * d_ab_cur)
        return p
    '\n    Save the model parameters to the file model_filename after executing index().\n    model_fiename: file name (including path) of the file that is used to save the model parameters.\n    '

    def save_model(self, model_filename='model.m'):
        model_parameters = {}
        model_parameters['pivot_pairs'] = self.pivot_pairs
        model_parameters['P'] = self.P
        with open(model_filename, 'wb') as model_file:
            pickle.dump(model_parameters, model_file)
    '\n    Load the model parameters from a pre-obtained model saved in the file model_filename.\n    model_fiename: file name (including path) of the pre-obtained model file.\n    '

    def load_model(self, model_filename):
        with open(model_filename, 'rb') as model_file:
            model_parameters = pickle.load(model_file)
        self.pivot_pairs = model_parameters['pivot_pairs']
        self.K = len(self.pivot_pairs[0][3])
        self.P = model_parameters['P']


# Source component: candidate.py
"""Candidate handles returned by ask() and accepted by tell()."""
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True, eq=False)
class Candidate:
    """An evaluation request. Pass this exact handle back to its optimizer."""
    index: int
    value: Any


# Source component: result.py
"""Results shared by all optimizer implementations."""
from dataclasses import dataclass, field
from typing import Any
import numpy as np

@dataclass
class OptimizationResult:
    best_index: int
    best_candidate: Any
    best_objective: float
    evaluations: int
    visited_indices: list[int]
    best_objective_history: list[float]
    embedding: np.ndarray | None = None
    total_moves: int = 0
    starts_completed: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)


# Source component: config.py
"""Typed configuration and strict, safe YAML loading."""
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
import yaml

@dataclass(frozen=True)
class RunConfig:
    seed: int = 0
    evaluation_budget: int | None = None
    cache_objectives: bool = True

    def __post_init__(self) -> None:
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('run.seed must be a nonnegative integer')
        if self.evaluation_budget is not None:
            positive_int('run.evaluation_budget', self.evaluation_budget)
        if type(self.cache_objectives) is not bool:
            raise ValueError('run.cache_objectives must be a boolean')

@dataclass(frozen=True)
class OptimizerConfig:
    optimizer: str
    search: Any
    run: RunConfig = field(default_factory=RunConfig)
    embedding: FastMapConfig = field(default_factory=FastMapConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.optimizer, str) or not self.optimizer.strip():
            raise ValueError('optimizer must be a nonempty string')
        if not isinstance(self.run, RunConfig):
            raise ValueError('run must be a RunConfig')
        if not isinstance(self.embedding, FastMapConfig):
            raise ValueError('embedding must be a FastMapConfig')

def mapping(value: Any, section: str) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f'{section} must be a mapping')
    if any((not isinstance(key, str) for key in value)):
        raise ValueError(f'{section} keys must be strings')
    return dict(value)

def check_keys(values: Mapping, allowed: set[str], section: str) -> None:
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown {section} setting(s): {', '.join(sorted(unknown))}")

def build_config(data: Mapping, search_config_type: type) -> OptimizerConfig:
    data = mapping(data, 'configuration')
    check_keys(data, {'optimizer', 'run', 'embedding', 'search'}, 'configuration')

    def section(name: str, config_type: type) -> Any:
        values = mapping(data.get(name, {}), name)
        check_keys(values, {item.name for item in fields(config_type)}, name)
        return config_type(**values)
    return OptimizerConfig(optimizer=data['optimizer'], run=section('run', RunConfig), embedding=section('embedding', FastMapConfig), search=section('search', search_config_type))

def load_yaml(path: str | Path) -> dict:
    try:
        with Path(path).open(encoding='utf-8') as stream:
            data = yaml.safe_load(stream)
    except yaml.YAMLError as error:
        raise ValueError(f'Invalid YAML configuration in {path}: {error}') from error
    return mapping(data, 'configuration')


# Source component: evaluation.py
"""Per-run loss recording, caching, and budget accounting."""
from typing import Any
import math

class EvaluationBudgetExhausted(RuntimeError):
    """Raised before an objective call would exceed the run budget."""

class EvaluationTracker:
    """Candidate indices must identify the same candidate throughout a run."""

    def __init__(self, config: RunConfig):
        self.config = config
        self.evaluations = 0
        self.cache: dict[int, float] = {}
        self.visited: dict[int, None] = {}
        self.best_index: int | None = None
        self.best_candidate: Any = None
        self.best_objective = float('inf')
        self.best_objective_history: list[float] = []

    @property
    def budget_exhausted(self) -> bool:
        budget = self.config.evaluation_budget
        return budget is not None and self.evaluations >= budget

    def record(self, candidate: Any, index: int, loss: float) -> float:
        """Record one completed evaluation; invalid losses leave state unchanged."""
        if self.budget_exhausted:
            raise EvaluationBudgetExhausted('Objective evaluation budget exhausted')
        score = float(loss)
        if math.isnan(score):
            raise ValueError(f'Loss must not be NaN for candidate {index}')
        self.evaluations += 1
        if self.config.cache_objectives:
            self.cache[index] = score
        self.visited[index] = None
        if self.best_index is None or score < self.best_objective:
            self.best_index = index
            self.best_candidate = candidate
            self.best_objective = score
        self.best_objective_history.append(self.best_objective)
        return score


# Source component: registry.py
"""Explicit optimizer registration; configuration never imports arbitrary code."""
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    pass
_OPTIMIZERS: dict[str, type['Optimizer']] = {}

def register_optimizer(name: str):

    def register(optimizer_type):
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Optimizer name must be a nonempty string')
        if name in _OPTIMIZERS:
            raise ValueError(f'Optimizer {name!r} is already registered')
        _OPTIMIZERS[name] = optimizer_type
        return optimizer_type
    return register

def get_optimizer(name: str) -> type['Optimizer']:
    if not isinstance(name, str) or name not in _OPTIMIZERS:
        available = ', '.join(sorted(_OPTIMIZERS))
        raise ValueError(f'Unknown optimizer {name!r}. Available: {available}')
    return _OPTIMIZERS[name]


# Source component: optimizer.py
"""Parent interface, optimizer factory, and incremental run lifecycle."""
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np

@dataclass
class RunContext:
    config: OptimizerConfig
    evaluator: EvaluationTracker
    search_rng: np.random.Generator
    embedding_rng: np.random.Generator
    distance_fn: Callable[[Any, Any], float]
    embedding_fn: Callable[[Any], Any] | None

    def embed(self, candidates: Sequence[Any]) -> np.ndarray:
        return self.fit_embedding(candidates).P

    def fit_embedding(self, candidates: Sequence[Any], *, representations: Sequence[Any] | None=None) -> FastMap:
        """Retain the fitted model for projecting future pools into its space."""
        objects = ([self.embedding_fn(candidate) for candidate in candidates] if self.embedding_fn is not None else candidates) if representations is None else representations
        if len(objects) != len(candidates):
            raise ValueError('representations must match the candidate count')

        def checked_distance(a, b):
            distance = float(self.distance_fn(a, b))
            if not np.isfinite(distance) or distance < 0:
                raise ValueError('distance_fn must return a finite, nonnegative distance')
            return distance
        model = FastMap(objects, [1] * len(objects), checked_distance, rng=self.embedding_rng)
        config = self.config.embedding
        model.fit(config.dimensions, max_iters=config.pivot_iterations, e=config.threshold)
        if not np.all(np.isfinite(model.P)):
            raise ValueError('FastMap produced nonfinite coordinates')
        return model

class Optimizer(ABC):
    """One stateful, sequential optimization run with one outstanding request.

    Subclasses initialize their state, select indices in _ask(), and consume
    losses in _tell(). The parent owns handles, caching, budgets, and execution.
    """
    config_type: type
    _completion_reason = 'search_completed'

    def __init__(self, config: OptimizerConfig, *, candidates: Sequence[Any], distance_fn: Callable[[Any, Any], float], embedding_fn: Callable[[Any], Any] | None=None):
        if not isinstance(config, OptimizerConfig):
            raise TypeError('config must be an OptimizerConfig')
        if not isinstance(config.search, self.config_type):
            raise TypeError(f'search must be a {self.config_type.__name__}')
        if not callable(distance_fn):
            raise TypeError('distance_fn must be callable')
        if embedding_fn is not None and (not callable(embedding_fn)):
            raise TypeError('embedding_fn must be callable or None')
        self.config = config
        self.candidates = list(candidates)
        if not self.candidates:
            raise ValueError('candidates must not be empty')
        self._validate_candidates()
        search_seed, embedding_seed = np.random.SeedSequence(config.run.seed).spawn(2)
        self.context = RunContext(config=config, evaluator=EvaluationTracker(config.run), search_rng=np.random.default_rng(search_seed), embedding_rng=np.random.default_rng(embedding_seed), distance_fn=distance_fn, embedding_fn=embedding_fn)
        self._initialized = False
        self._done = False
        self._stop_reason = 'running'
        self._next_index: int | None = None
        self._pending: Candidate | None = None
        self._num_ask = 0

    @classmethod
    def from_yaml(cls, path: str | Path, *, candidates: Sequence[Any], distance_fn: Callable[[Any, Any], float], embedding_fn: Callable[[Any], Any] | None=None) -> 'Optimizer':
        return cls.from_config(load_yaml(path), candidates=candidates, distance_fn=distance_fn, embedding_fn=embedding_fn)

    @classmethod
    def from_config(cls, config: Mapping | OptimizerConfig, *, candidates: Sequence[Any], distance_fn: Callable[[Any, Any], float], embedding_fn: Callable[[Any], Any] | None=None) -> 'Optimizer':
        if isinstance(config, OptimizerConfig):
            optimizer_type = get_optimizer(config.optimizer)
        else:
            config = mapping(config, 'configuration')
            if 'optimizer' not in config:
                raise ValueError("Configuration requires an 'optimizer' name")
            optimizer_type = get_optimizer(config['optimizer'])
            config = build_config(config, optimizer_type.config_type)
        if cls is not Optimizer and (not issubclass(optimizer_type, cls)):
            raise ValueError(f'Configuration does not select a {cls.__name__}')
        return optimizer_type(config, candidates=candidates, distance_fn=distance_fn, embedding_fn=embedding_fn)

    @property
    def num_ask(self) -> int:
        return self._num_ask

    @property
    def num_tell(self) -> int:
        return self.context.evaluator.evaluations

    @property
    def pending_candidate(self) -> Candidate | None:
        return self._pending

    @property
    def is_done(self) -> bool:
        """Initialize lazily and report whether the run has finished."""
        self._ensure_initialized()
        return self._done

    def ask(self) -> Candidate:
        """Request a fresh evaluation; cached scores are consumed internally.

        Raises StopIteration when finished and RuntimeError if a previous
        request still needs a tell().
        """
        if self._pending is not None:
            raise RuntimeError('Call tell() for the pending candidate before ask()')
        self._ensure_initialized()
        if self._done:
            raise StopIteration('Optimization has finished')
        index = self._next_index
        assert index is not None
        self._pending = Candidate(index=index, value=self.candidates[index])
        self._next_index = None
        self._num_ask += 1
        return self._pending

    def tell(self, candidate: Candidate, loss: float) -> None:
        """Accept the exact outstanding handle and its scalar objective loss."""
        if self._pending is None or candidate is not self._pending:
            raise ValueError('tell() requires the exact pending candidate returned by ask()')
        score = self.context.evaluator.record(candidate.value, candidate.index, loss)
        self._pending = None
        self._tell(candidate.index, score)
        self._prepare_next()

    def minimize(self, objective_fn: Callable[[Any], float]) -> OptimizationResult:
        """Run or continue this instance using the same public ask/tell loop."""
        if not callable(objective_fn):
            raise TypeError('objective_fn must be callable')
        if self._pending is not None:
            raise RuntimeError('Call tell() for the pending candidate before minimize()')
        while not self.is_done:
            candidate = self.ask()
            self.tell(candidate, objective_fn(candidate.value))
        return self.result()

    def provide_recommendation(self) -> Candidate:
        """Return the best observed candidate without requesting an evaluation."""
        evaluator = self.context.evaluator
        if evaluator.best_index is None:
            raise RuntimeError('No candidate has been evaluated yet')
        return Candidate(index=evaluator.best_index, value=evaluator.best_candidate)

    def result(self) -> OptimizationResult:
        """Snapshot the completed evaluations, including a partially finished run."""
        evaluator = self.context.evaluator
        recommendation = self.provide_recommendation()
        details = self._result_details()
        diagnostics = dict(details.pop('diagnostics', {}))
        diagnostics['stop_reason'] = self._stop_reason
        return OptimizationResult(best_index=recommendation.index, best_candidate=recommendation.value, best_objective=evaluator.best_objective, evaluations=evaluator.evaluations, visited_indices=list(evaluator.visited), best_objective_history=evaluator.best_objective_history.copy(), diagnostics=diagnostics, **details)

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self._initialize()
            self._initialized = True
            self._prepare_next()

    def _prepare_next(self) -> None:
        evaluator = self.context.evaluator
        while True:
            if evaluator.budget_exhausted:
                self._done = True
                self._stop_reason = 'evaluation_budget'
                return
            index = self._ask()
            if index is None:
                self._done = True
                self._stop_reason = self._completion_reason
                return
            if not isinstance(index, (int, np.integer)) or isinstance(index, bool):
                raise TypeError('_ask() must return a candidate index or None')
            index = int(index)
            if not 0 <= index < len(self.candidates):
                raise ValueError('_ask() returned an index outside the candidate collection')
            if evaluator.config.cache_objectives and index in evaluator.cache:
                self._tell(index, evaluator.cache[index])
            else:
                self._next_index = index
                return

    def _validate_candidates(self) -> None:
        """Validate algorithm-specific collection requirements before embedding."""

    def _register_candidates(self, candidates: Sequence[Any]) -> list[int]:
        """Append generated values without reassigning any existing candidate ID."""
        offset = len(self.candidates)
        self.candidates.extend(candidates)
        return list(range(offset, len(self.candidates)))

    def _result_details(self) -> dict[str, Any]:
        return {}

    @abstractmethod
    def _initialize(self) -> None:
        """Initialize the algorithm once, without evaluating the objective."""

    @abstractmethod
    def _ask(self) -> int | None:
        """Select an index; return None when the search is complete."""

    @abstractmethod
    def _tell(self, index: int, loss: float) -> None:
        """Consume a supplied or cached score and update algorithm state."""


# Source component: optimizers/_local_search.py
"""Shared incremental first-improvement descent for one embedded pool."""
import numpy as np

class LocalSearchState:
    """Pool-local indices and optional fresh-evaluation quotas per start."""

    def __init__(self, points, starts, config, rng, quotas=None):
        self.points = points
        self.starts = starts
        self.config = config
        self.rng = rng
        self.quotas = quotas
        self.start_position = 0
        self.current = None
        self.current_score = None
        self.moves = 0
        self.attempt = 0
        self.neighbor_iterator = None
        self.total_moves = 0
        self.starts_completed = 0
        self.move_history = []
        self.terminals = []
        self.start_evaluations = []
        self.start_stop_reasons = []
        self._evaluation_offset = 0

    def neighbors(self):
        distances = np.linalg.norm(self.points - self.points[self.current], axis=1)
        order = np.argsort(distances, kind='stable')
        if self.config.method == 'k_neighbors':
            count = min(len(self.points), self.config.k * 2 ** self.attempt)
            indices = order[:count]
        else:
            radius = self.config.initial_radius * 1.5 ** self.attempt
            indices = order[distances[order] <= radius]
        indices = indices[indices != self.current]
        if len(indices) > self.config.max_neighbors:
            indices = self.rng.choice(indices, size=self.config.max_neighbors, replace=False)
        return indices

    def ask(self, evaluation_count):
        while True:
            if self.current is None:
                if self.start_position == len(self.starts):
                    return None
                self.current = int(self.starts[self.start_position])
                self.start_position += 1
                self.current_score = None
                self.moves = 0
                self.attempt = 0
                self.neighbor_iterator = None
                self._evaluation_offset = evaluation_count
                return self.current
            used = evaluation_count - self._evaluation_offset
            if self.quotas is not None and used >= self.quotas[self.start_position - 1]:
                self._finish_start(used, 'evaluation_quota')
                continue
            if self.moves >= self.config.max_moves_per_start:
                self._finish_start(used, 'move_limit')
                continue
            if self.neighbor_iterator is None:
                if self.attempt >= self.config.neighbor_attempts:
                    self._finish_start(used, 'neighborhood_exhausted')
                    continue
                self.neighbor_iterator = iter(self.neighbors())
                self.attempt += 1
            index = next(self.neighbor_iterator, None)
            if index is not None:
                return int(index)
            self.neighbor_iterator = None

    def tell(self, index, loss):
        if self.current_score is None:
            self.current_score = loss
        elif loss < self.current_score:
            self.move_history.append((self.current, index))
            self.current = index
            self.current_score = loss
            self.moves += 1
            self.total_moves += 1
            self.attempt = 0
            self.neighbor_iterator = None

    def _finish_start(self, evaluations, reason):
        self.terminals.append((self.current, self.current_score))
        self.start_evaluations.append(evaluations)
        self.start_stop_reasons.append(reason)
        self.starts_completed += 1
        self.current = None


# Source component: optimizers/_sampling.py
"""Numerically stable elite selection and parent probabilities."""
import math
import numpy as np

def elite_limit(ratio: float, num_starts: int, available: int) -> int:
    if ratio >= 1:
        return available
    return min(available, max(1, math.ceil(ratio * num_starts)))

def elite_probabilities(scores, temperature: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or np.any(np.isnan(scores)):
        raise ValueError('Elite scores must be a nonempty vector without NaN')
    negative_infinity = np.isneginf(scores)
    if negative_infinity.any():
        return negative_infinity.astype(float) / negative_infinity.sum()
    finite = np.isfinite(scores)
    if not finite.any():
        return np.full(len(scores), 1.0 / len(scores))
    weights = np.zeros(len(scores))
    with np.errstate(over='ignore', under='ignore'):
        weights[finite] = np.exp(-(scores[finite] - scores[finite].min()) / temperature)
    return weights / weights.sum()


# Source component: optimizers/local_search.py
"""First-improvement local search over a single fixed FastMap embedding."""
from dataclasses import dataclass
import math
from typing import Literal
import numpy as np

@dataclass(frozen=True)
class LocalSearchConfig:
    num_starts: int = 10
    method: Literal['k_neighbors', 'radius_neighbors'] = 'k_neighbors'
    k: int = 16
    initial_radius: float = 0.1
    neighbor_attempts: int = 3
    max_neighbors: int = 150
    max_moves_per_start: int = 100

    def __post_init__(self) -> None:
        for name in ('num_starts', 'k', 'neighbor_attempts', 'max_neighbors', 'max_moves_per_start'):
            positive_int(f'search.{name}', getattr(self, name))
        if self.method not in ('k_neighbors', 'radius_neighbors'):
            raise ValueError("search.method must be 'k_neighbors' or 'radius_neighbors'")
        if isinstance(self.initial_radius, bool) or not isinstance(self.initial_radius, (int, float)) or (not math.isfinite(self.initial_radius)) or (self.initial_radius <= 0):
            raise ValueError('search.initial_radius must be finite and positive')

@register_optimizer('local_search')
class LocalSearchOptimizer(Optimizer):
    config_type = LocalSearchConfig
    _completion_reason = 'starts_completed'

    def _validate_candidates(self):
        if self.config.search.num_starts > len(self.candidates):
            raise ValueError('search.num_starts must not exceed the candidate count')

    def _initialize(self):
        self._points = self.context.embed(self.candidates)
        starts = self.context.search_rng.choice(len(self.candidates), size=self.config.search.num_starts, replace=False)
        self._state = LocalSearchState(self._points, starts, self.config.search, self.context.search_rng)

    def _ask(self):
        return self._state.ask(self.num_tell)

    def _tell(self, index, loss):
        self._state.tell(index, loss)

    def _result_details(self):
        return {'embedding': self._points.copy(), 'total_moves': self._state.total_moves, 'starts_completed': self._state.starts_completed, 'diagnostics': {'starts_attempted': self._state.start_position, 'start_indices': [int(index) for index in self._state.starts], 'move_history': self._state.move_history.copy(), 'embedding_count': 1}}


# Source component: optimizers/hierarchical_local_search.py
"""Budget-limited local-search rounds with elite-guided parameter sampling."""
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Literal
import numpy as np

def _positive_float(name, value):
    try:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and (value > 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f'search.{name} must be finite and positive')

@dataclass(frozen=True)
class HierarchicalLocalSearchConfig(LocalSearchConfig):
    round_evaluation_budget: int | None = None
    elite_count: float = 1.0
    temperature: float = 1.0
    initial_sigma: float | tuple[float, ...] = 1.0
    sigma_scale: float = 0.1
    sigma_decay: float = 0.75
    embedding_mode: Literal['reuse', 'refit'] | None = None
    pool_update: Literal['replace_all', 'retain_elites'] = 'replace_all'
    retain_global_best: bool = False

    def __post_init__(self):
        super().__post_init__()
        positive_int('search.round_evaluation_budget', self.round_evaluation_budget)
        if self.round_evaluation_budget < self.num_starts:
            raise ValueError('search.round_evaluation_budget must be at least search.num_starts')
        for name in ('elite_count', 'temperature', 'sigma_scale', 'sigma_decay'):
            _positive_float(name, getattr(self, name))
        if self.sigma_decay > 1:
            raise ValueError('search.sigma_decay must be in (0, 1]')
        try:
            raw_sigma = np.asarray(self.initial_sigma)
            if raw_sigma.dtype.kind not in 'iuf':
                raise ValueError
            sigma = raw_sigma.astype(float)
            if sigma.ndim > 1 or not sigma.size or (not np.all(np.isfinite(sigma) & (sigma > 0))):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError('search.initial_sigma must be a positive finite scalar or vector') from error
        object.__setattr__(self, 'initial_sigma', float(sigma) if sigma.ndim == 0 else tuple(sigma.tolist()))
        if self.embedding_mode not in ('reuse', 'refit'):
            raise ValueError("search.embedding_mode must be 'reuse' or 'refit'")
        if self.pool_update not in ('replace_all', 'retain_elites'):
            raise ValueError("search.pool_update must be 'replace_all' or 'retain_elites'")
        if not isinstance(self.retain_global_best, bool):
            raise ValueError('search.retain_global_best must be a boolean')
        if self.retain_global_best and self.num_starts < 2:
            raise ValueError('search.retain_global_best requires at least two starts')

@register_optimizer('hierarchical_local_search')
class HierarchicalLocalSearchOptimizer(Optimizer):
    config_type = HierarchicalLocalSearchConfig

    def _validate_candidates(self):
        config = self.config.search
        if self.config.run.evaluation_budget is None:
            raise ValueError('Hierarchical local search requires run.evaluation_budget')
        self._pool_size = len(self.candidates)
        if config.retain_global_best and self._pool_size < 2:
            raise ValueError('search.retain_global_best requires at least two candidates')
        if config.num_starts > self._pool_size:
            raise ValueError('search.num_starts must not exceed the candidate count')
        try:
            raw = np.asarray(self.candidates)
            if raw.dtype.kind not in 'iuf' or raw.ndim != 2 or raw.shape[1] == 0:
                raise ValueError
            parameters = raw.astype(float)
            if not np.all(np.isfinite(parameters)):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError('candidates must be equal-length finite real parameter vectors') from error
        self.candidates = [row.copy() for row in parameters]
        sigma = np.asarray(config.initial_sigma, dtype=float)
        if sigma.ndim == 1 and len(sigma) != parameters.shape[1]:
            raise ValueError('search.initial_sigma vector must match the parameter dimension')
        self._initial_sigma = np.broadcast_to(sigma, (parameters.shape[1],)).copy()
        with np.errstate(over='ignore'):
            self._next_sigma = self._initial_sigma * config.sigma_scale
        if not np.all(np.isfinite(self._next_sigma)):
            raise ValueError('initial_sigma * sigma_scale must be finite')

    def _initialize(self):
        self._representations = {}
        self._history = []
        self._completed_moves = 0
        self._completed_starts = 0
        self._round_number = 0
        self._embedding_count = 0
        self._model = None
        self._start_pool(list(range(self._pool_size)), [], [], None)

    def _start_pool(self, indices, children, parents, sampling_sigma):
        self._pool_indices = indices
        self._local_indices = {index: position for position, index in enumerate(indices)}
        values = [self.candidates[index] for index in indices]
        for index, value in zip(indices, values):
            if index not in self._representations:
                self._representations[index] = self.context.embedding_fn(value) if self.context.embedding_fn is not None else value
        representations = [self._representations[index] for index in indices]
        if self._model is None or self.config.search.embedding_mode == 'refit':
            self._model = self.context.fit_embedding(values, representations=representations)
            self._points = self._model.P
            self._embedding_count += 1
        else:
            self._points = np.array([self._model.get_coord(obj) for obj in representations])
            if not np.all(np.isfinite(self._points)):
                raise ValueError('FastMap projection produced nonfinite coordinates')
        config = self.config.search
        starts = self.context.search_rng.choice(self._pool_size, size=config.num_starts, replace=False)
        best_index = self.context.evaluator.best_index
        self._round_global_best_index = best_index
        self._round_global_best_objective = self.context.evaluator.best_objective if best_index is not None else None
        if config.retain_global_best and best_index is not None:
            best_local = self._local_indices[best_index]
            matches = np.flatnonzero(starts == best_local)
            if matches.size:
                starts[0], starts[matches[0]] = (starts[matches[0]], starts[0])
            else:
                starts[0] = best_local
        if children and (config.pool_update == 'retain_elites' or config.retain_global_best):
            child_positions = [self._local_indices[index] for index in children]
            if not any((position in child_positions for position in starts)):
                first_replaceable = int(config.retain_global_best and best_index is not None)
                slot = int(self.context.search_rng.integers(first_replaceable, len(starts)))
                starts[slot] = self.context.search_rng.choice(child_positions)
        base, remainder = divmod(config.round_evaluation_budget, config.num_starts)
        quotas = [base + int(position < remainder) for position in range(config.num_starts)]
        self._state = LocalSearchState(self._points, starts, config, self.context.search_rng, quotas)
        self._round_number += 1
        self._round_offset = self.num_tell
        self._round_children = children
        self._round_parents = parents
        self._sampling_sigma = sampling_sigma

    def _ask(self):
        while True:
            local_index = self._state.ask(self.num_tell)
            if local_index is not None:
                return self._pool_indices[local_index]
            self._history.append(self._round_record(completed=True))
            self._completed_moves += self._state.total_moves
            self._completed_starts += self._state.starts_completed
            self._generate_pool()

    def _tell(self, index, loss):
        self._state.tell(self._local_indices[index], loss)

    def _elite_records(self):
        distinct = {}
        for local_index, score in self._state.terminals:
            distinct[self._pool_indices[local_index]] = score
        ordered = sorted(distinct.items(), key=lambda item: (item[1], item[0]))
        count = elite_limit(self.config.search.elite_count, self.config.search.num_starts, len(ordered))
        evaluator = self.context.evaluator
        if self.config.search.retain_global_best and evaluator.best_index is not None:
            incumbent = (evaluator.best_index, evaluator.best_objective)
            return [incumbent] + [item for item in ordered if item[0] != incumbent[0]][:max(1, count) - 1]
        return ordered[:count]

    def _retained_indices(self, elites):
        """Reserve a child slot and, when requested, an incumbent slot."""
        config = self.config.search
        retained = [index for index, _ in elites] if config.pool_update == 'retain_elites' else []
        best_index = self.context.evaluator.best_index
        if config.retain_global_best and best_index is not None:
            retained = [best_index] + [index for index in retained if index != best_index]
        return retained[:self._pool_size - 1]

    def _generate_pool(self):
        config = self.config.search
        elites = self._elite_records()
        elite_indices = [index for index, _ in elites]
        probabilities = elite_probabilities([score for _, score in elites], config.temperature)
        retained = self._retained_indices(elites)
        child_count = self._pool_size - len(retained)
        parents = self.context.search_rng.choice(elite_indices, size=child_count, p=probabilities).tolist()
        sigma = self._next_sigma.copy()
        noise = self.context.search_rng.standard_normal((child_count, len(sigma)))
        with np.errstate(over='ignore', invalid='ignore'):
            children = [self.candidates[index] + sigma * row for index, row in zip(parents, noise)]
        if any((not np.all(np.isfinite(child)) for child in children)):
            raise ValueError('Parameter sampling produced nonfinite candidates')
        child_indices = self._register_candidates(children)
        self._next_sigma *= config.sigma_decay
        self._start_pool(retained + child_indices, child_indices, parents, sigma.tolist())

    def _round_record(self, completed):
        elites = self._elite_records()
        return {'round': self._round_number, 'global_best_index_at_start': self._round_global_best_index, 'global_best_objective_at_start': self._round_global_best_objective, 'global_best_index': self.context.evaluator.best_index, 'global_best_objective': self.context.evaluator.best_objective, 'completed': completed, 'pool_indices': self._pool_indices.copy(), 'start_indices': [self._pool_indices[int(index)] for index in self._state.starts], 'starts_attempted': self._state.start_position, 'starts_completed': self._state.starts_completed, 'evaluations': self.num_tell - self._round_offset, 'start_quotas': self._state.quotas.copy(), 'start_evaluations': self._state.start_evaluations.copy(), 'start_stop_reasons': self._state.start_stop_reasons.copy(), 'terminal_indices': [self._pool_indices[index] for index, _ in self._state.terminals], 'terminal_scores': [score for _, score in self._state.terminals], 'elite_indices': [index for index, _ in elites], 'elite_scores': [score for _, score in elites], 'elite_probabilities': elite_probabilities([score for _, score in elites], self.config.search.temperature).tolist() if elites else [], 'child_indices': self._round_children.copy(), 'parent_indices': self._round_parents.copy(), 'sampling_sigma': self._sampling_sigma, 'move_history': [(self._pool_indices[a], self._pool_indices[b]) for a, b in self._state.move_history]}

    def _result_details(self):
        current_completed = self._state.starts_completed == self.config.search.num_starts
        history = self._history + [self._round_record(completed=current_completed)]
        return {'embedding': self._points.copy(), 'total_moves': self._completed_moves + self._state.total_moves, 'starts_completed': self._completed_starts + self._state.starts_completed, 'diagnostics': {'rounds_started': self._round_number, 'rounds_completed': len(self._history) + int(current_completed), 'embedding_count': self._embedding_count, 'pool_indices': self._pool_indices.copy(), 'round_history': deepcopy(history)}}


# Transitional aliases for studies awaiting command retirement. All resolve to
# this module; there is no neighboring-checkout lookup.
import sys as _sys
for _name in ['fastmap_bbo','fastmap_bbo.config','fastmap_bbo.optimizer','fastmap_bbo.optimizers','fastmap_bbo.optimizers._sampling','fastmap_bbo.embedding','fastmap_bbo.embedding.config']:
    _sys.modules.setdefault(_name, _sys.modules[__name__])

