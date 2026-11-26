"""Deterministic, resumable per-configuration storage for distance studies."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from problems.plasmon import forward as forward_module
from problems.plasmon import problem as problem_module
from problems.plasmon.problem import PlasmonProblem


SCHEMA_VERSION = 1
ARRAY_KEYS = ("positions", "frequencies", "spectrum", "V", "H", "susceptibility")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fingerprint(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _source_hash():
    digest = hashlib.sha256()
    for path in (Path(forward_module.__file__), Path(problem_module.__file__), Path(__file__)):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _seed_for(master_seed, config_id):
    # Configurations are independent of generation order, interruption, and limits.
    return int(np.random.SeedSequence([master_seed, config_id]).generate_state(1, dtype=np.uint64)[0])


def normalize_config(config):
    unknown = set(config) - {"n_configurations", "seed", "torch_threads", "problem"}
    if unknown:
        raise ValueError(f"unknown dataset settings: {sorted(unknown)}")
    count, seed, threads = config["n_configurations"], config.get("seed", 42), config.get("torch_threads", 1)
    for name, value, lower in (("n_configurations", count, 1), ("seed", seed, 0), ("torch_threads", threads, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < lower:
            raise ValueError(f"{name} must be an integer >= {lower}")
    problem = PlasmonProblem.from_config(config["problem"])
    if problem.target_spectrum is not None:
        raise ValueError("a geometry dataset must not fix a target_spectrum")
    normalized = {
        "n_configurations": count, "seed": seed, "torch_threads": threads,
        "problem": problem.to_config(),
    }
    return normalized, problem


def estimate_storage(config):
    normalized, problem = normalize_config(config)
    n, k, m = problem.n_points, problem.n_dimensions, len(problem.frequencies)
    # float64 coordinates/frequencies/spectrum/V/H; complex128 chi.
    per_config = 8 * (k * n + 2 * m + 2 * n * n) + 16 * m * n * n
    return {
        "n_configurations": normalized["n_configurations"],
        "grid_sites": problem.n_grid_sites if problem.grid_spacing is not None else None,
        "bytes_per_configuration_uncompressed": per_config,
        "bytes_total_uncompressed": per_config * normalized["n_configurations"],
        "shapes": {"positions": [k, n], "frequencies": [m], "spectrum": [m],
                   "V": [n, n], "H": [n, n], "susceptibility": [m, n, n]},
    }


def _arrays(result):
    arrays = {
        "positions": result.positions.detach().numpy(),
        "frequencies": result.frequencies.detach().numpy(),
        "spectrum": np.array([item.first_eels for item in result.frequency_results], dtype=np.float64),
        "V": result.coulomb_matrix.detach().numpy(),
        "H": result.hamiltonian.detach().numpy(),
        "susceptibility": np.stack([item.susceptibility.detach().numpy() for item in result.frequency_results]),
    }
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("forward result contains nonfinite values")
    return arrays


def _validate_arrays(arrays, problem):
    n, k, m = problem.n_points, problem.n_dimensions, len(problem.frequencies)
    shapes = {"positions": (k, n), "frequencies": (m,), "spectrum": (m,),
              "V": (n, n), "H": (n, n), "susceptibility": (m, n, n)}
    for key, shape in shapes.items():
        value = arrays[key]
        expected = np.dtype("complex128" if key == "susceptibility" else "float64")
        if value.shape != shape or value.dtype != expected or not np.isfinite(value).all():
            raise ValueError(f"invalid shape, precision, or finite values for {key}")
    if not np.array_equal(arrays["frequencies"], np.asarray(problem.frequencies)):
        raise ValueError("shard frequencies disagree with manifest")
    problem.coordinates(arrays["positions"])


def _read_shard(path, problem, config_id, seed, fingerprint):
    try:
        with np.load(path, allow_pickle=False) as shard:
            arrays = {key: shard[key] for key in ARRAY_KEYS}
            if int(shard["config_id"]) != config_id or int(shard["seed"]) != seed:
                raise ValueError("configuration ID or seed mismatch")
            if str(shard["dataset_fingerprint"]) != fingerprint:
                raise ValueError("dataset fingerprint mismatch")
            _validate_arrays(arrays, problem)
        return arrays
    except (OSError, ValueError, KeyError, EOFError) as exc:
        raise ValueError(f"invalid dataset shard {path}: {exc}") from exc


def generate_dataset(config, output_dir, *, resume=False, limit=None, progress=print):
    """Generate at most `limit` new configurations; commit each complete shard.

    Numerical failures stop the run at that ID instead of silently resampling a
    different geometry, which would bias the dataset toward successful spectra.
    Only one writer should use a dataset directory at a time.
    """
    normalized, problem = normalize_config(config)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    output = Path(output_dir)
    manifest_path = output / "manifest.json"
    specification = {
        "schema_version": SCHEMA_VERSION, "config": normalized, "source_sha256": _source_hash(),
        "numerical_versions": {"numpy": np.__version__, "torch": torch.__version__},
    }
    fingerprint = _fingerprint(specification)
    if manifest_path.exists():
        if not resume:
            raise ValueError("dataset already exists; pass --resume to continue without overwriting")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("fingerprint") != fingerprint:
            raise ValueError("dataset settings or source code changed; use a new output directory")
    else:
        if resume:
            raise ValueError("cannot resume without a manifest")
        if output.exists() and any(output.iterdir()):
            raise ValueError("new dataset output directory must be empty")
        output.mkdir(parents=True, exist_ok=True)
        manifest = {
            **specification, "fingerprint": fingerprint,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
            "sampling": "uniform_without_replacement_grid_sites" if problem.grid_spacing is not None else "uniform_box",
            "boundary": "closed_box_no_periodic_wrapping",
            "array_axes": {"positions": ["coordinate", "particle"],
                           "susceptibility": ["frequency", "particle", "particle"]},
            "precision": {"real": "float64", "complex": "complex128"},
            "storage_estimate": estimate_storage(config),
            "records": [], "failures": [], "status": "in_progress",
        }
        _write_json(manifest_path, manifest)
    count = normalized["n_configurations"]
    known = {record["config_id"]: record for record in manifest["records"]}
    records, generated = [], 0
    original_threads = torch.get_num_threads()
    started = time.perf_counter()
    torch.set_num_threads(normalized["torch_threads"])
    try:
        for config_id in range(count):
            filename = f"config_{config_id:06d}.npz"
            path = output / filename
            seed = _seed_for(normalized["seed"], config_id)
            if path.exists():
                arrays = _read_shard(path, problem, config_id, seed, fingerprint)
                record = known.get(config_id)
                if record is not None and hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                    raise ValueError(f"checksum mismatch for {filename}")
                if record is None:
                    record = _record(arrays, path, config_id, seed, 0.0)
                records.append(record)
                continue
            if config_id in known:
                raise ValueError(f"manifest references missing shard {filename}")
            if limit is not None and generated >= limit:
                break
            sample_started = time.perf_counter()
            try:
                positions = problem.sample(seed)
                with torch.no_grad():
                    arrays = _arrays(problem.forward(positions))
                _validate_arrays(arrays, problem)
                temporary = path.with_suffix(".npz.tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(
                        stream, **arrays, config_id=np.int64(config_id), seed=np.uint64(seed),
                        dataset_fingerprint=np.array(fingerprint),
                    )
                temporary.replace(path)
            except (ValueError, RuntimeError, OSError) as exc:
                manifest["failures"].append({"config_id": config_id, "seed": seed, "reason": str(exc)})
                manifest.update(status="failed", records=records)
                _write_json(manifest_path, manifest)
                raise RuntimeError(f"configuration {config_id} failed; no replacement was sampled: {exc}") from exc
            record = _record(arrays, path, config_id, seed, time.perf_counter() - sample_started)
            records.append(record)
            generated += 1
            manifest.update(records=records, status="in_progress")
            _write_json(manifest_path, manifest)
            if progress is not None and (generated == 1 or (config_id + 1) % 50 == 0 or config_id + 1 == count):
                progress(f"{config_id + 1}/{count} configurations stored ({time.perf_counter() - started:.1f}s this run)")
    finally:
        torch.set_num_threads(original_threads)
    manifest.update(records=records, status="complete" if len(records) == count else "in_progress")
    manifest["completed_configurations"] = len(records)
    _write_json(manifest_path, manifest)
    return manifest


def _record(arrays, path, config_id, seed, elapsed):
    distances = torch.pdist(torch.from_numpy(arrays["positions"].T.copy()))
    return {
        "config_id": config_id, "seed": seed, "file": path.name,
        "min_pair_distance": float(distances.min()) if distances.numel() else None,
        "spectrum_max": float(arrays["spectrum"].max()),
        "bytes": path.stat().st_size, "seconds": elapsed,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


class ConfigurationDataset:
    """Read one configuration at a time; matrices stay on disk until requested."""

    def __init__(self, path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["schema_version"] != SCHEMA_VERSION:
            raise ValueError("unsupported dataset schema")
        self.problem = PlasmonProblem.from_config(self.manifest["config"]["problem"])
        self.records = sorted(self.manifest["records"], key=lambda record: record["config_id"])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        return _read_shard(
            self.path / record["file"], self.problem, record["config_id"],
            record["seed"], self.manifest["fingerprint"],
        )

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]
