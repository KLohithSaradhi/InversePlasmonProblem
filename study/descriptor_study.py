"""Reproducible offline quality, timing, and peak tests for RPA descriptors."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.stats import pearsonr, spearmanr
import torch

from distances import make_distance
from instrumentation import timing_events
from artifacts import write_json as _write_json
from descriptors import transition_system, transition_response
from problem import PlasmonProblem
from study.dataset import ConfigurationDataset


METHODS = {
    "casida": {"type": "casida"},
    "compressed_casida": {"type": "compressed_casida", "bins": 3},
    "fsum": {"type": "fsum"},
    "bare_transitions": {"type": "bare_transitions"},
    "coulomb_eigenvalues": {"type": "coulomb_eigenvalues"},
    "susceptibility": {"type": "susceptibility"},
    "spectrum10": {"type": "downsampled_spectrum", "fraction": 0.1},
    "spectrum50": {"type": "downsampled_spectrum", "fraction": 0.5},
}
ABLATIONS = {
    "casida_charge_norm": {"type": "casida", "weighting": "charge_norm"},
    "compressed_casida6": {"type": "compressed_casida", "bins": 6},
}


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class StudyLog:
    def __init__(self, output):
        self.stream = (output / "phases.jsonl").open("x", encoding="utf-8")
        self.started = time.perf_counter()

    def event(self, phase, **fields):
        row = {"phase": phase, "utc": datetime.now(timezone.utc).isoformat(),
               "elapsed_seconds": time.perf_counter() - self.started, **fields}
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.stream.flush()
        print(json.dumps(row), flush=True)

    @contextmanager
    def phase(self, name):
        clock = time.perf_counter()
        self.event(name, status="started")
        try:
            yield
        except BaseException as exc:
            self.event(name, status="failed", seconds=time.perf_counter() - clock, error=str(exc))
            raise
        else:
            self.event(name, status="complete", seconds=time.perf_counter() - clock)


def finite_correlation(x, y):
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[keep], np.asarray(y)[keep]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"pairs": len(x), "pearson": None, "spearman": None}
    return {"pairs": len(x), "pearson": float(pearsonr(x, y).statistic),
            "spearman": float(spearmanr(x, y).statistic)}


def peak_scores(observed, predicted, frequency_range):
    """Directed PDF metric and padded symmetric assignment, normalized by span.

    Both directions of unmatched peaks receive the full frequency-span cost.
    This deliberately penalizes predicting many invisible transitions.
    """
    lo, hi = frequency_range
    scale = hi - lo
    a, b = np.asarray(observed), np.asarray(predicted)
    b = b[(b >= lo) & (b <= hi)]
    directed = float(np.min(np.abs(a[:, None] - b[None, :]), axis=1).mean() / scale) if len(a) and len(b) else None
    n = max(len(a), len(b))
    if n == 0:
        assignment = 0.0
    else:
        cost = np.full((n, n), scale)
        cost[:len(a), :len(b)] = np.abs(a[:, None] - b[None, :])
        row, col = linear_sum_assignment(cost)
        assignment = float(cost[row, col].sum() / (n * scale))
    return {"observed_peak_count": len(a), "predicted_in_band_count": len(b),
            "directed_top4_error": directed, "symmetric_assignment_error": assignment}


def top_peaks(frequencies, spectrum):
    indices, properties = find_peaks(spectrum, prominence=max(float(np.max(spectrum)) * 0.05, 1e-12))
    if len(indices):
        order = np.argsort(properties["prominences"])[::-1][:4]
        indices = indices[order]
    return frequencies[indices]


def signature_study(config, output, dataset, split, log):
    specs = {**METHODS, **ABLATIONS}
    metrics = {name: make_distance(dataset.problem, spec) for name, spec in specs.items()}
    signatures = {name: [] for name in metrics}
    spectra, timings, failures, diagnostics = [], [], [], []
    signature_dir = output / "signatures"
    signature_dir.mkdir()
    with (output / "samples.jsonl").open("x", encoding="utf-8") as records:
        for index in range(len(dataset)):
            clock = time.perf_counter()
            record = dataset.records[index]
            path = dataset.path / record["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"dataset checksum mismatch: {path}")
            sample = dataset[index]
            # Recheck saved spectra against the current forward implementation
            # on fixed deterministic samples; no regeneration of the dataset.
            if index in (0, len(dataset) // 2, len(dataset) - 1):
                fresh = dataset.problem.spectrum(sample["positions"])
                np.testing.assert_allclose(fresh, sample["spectrum"], rtol=1e-9, atol=1e-10)
            spectra.append(sample["spectrum"])
            saved, info = {}, {"config_index": index, "config_id": record["config_id"],
                                  "split": split[index], "dataset_read_seconds": time.perf_counter() - clock}
            for name, metric in metrics.items():
                clock = time.perf_counter()
                try:
                    value = metric.signature(sample["positions"])
                    signatures[name].append(value)
                    saved[name] = value
                    status, reason = "complete", None
                    if hasattr(metric, "mode_diagnostics"):
                        diagnostics.append({"config_index": index, "method": name, **metric.mode_diagnostics[-1]})
                except (ValueError, RuntimeError) as exc:
                    signatures[name].append(None)
                    status, reason = "failed", str(exc)
                    failures.append({"config_index": index, "method": name, "error": reason,
                                     **getattr(exc, "diagnostics", {})})
                timings.append({"config_index": index, "method": name, "status": status,
                                "seconds": time.perf_counter() - clock, "error": reason})
            np.savez_compressed(signature_dir / f"config_{index:06d}.npz", **saved)
            records.write(json.dumps(info, allow_nan=False) + "\n")
            records.flush()
            if (index + 1) % 50 == 0 or index == 0:
                log.event("signatures", configurations=index + 1, failures=len(failures))
    write_csv(output / "signature_timings.csv", timings)
    _write_json(output / "descriptor_failures.json", failures)
    _write_json(output / "mode_diagnostics.json", diagnostics)
    _write_json(output / "distance_settings.json", {name: metric.settings() for name, metric in metrics.items()})
    _write_json(output / "signature_diagnostics.json", {name: metric.diagnostics() for name, metric in metrics.items()})
    np.savez_compressed(output / "stored_spectra.npz", spectra=np.asarray(spectra), frequencies=dataset.problem.frequencies)
    # Additional warm-cache effects are measured separately from initial timings.
    repeated = []
    for index in range(min(10, len(dataset))):
        sample = dataset[index]
        for name, spec in specs.items():
            for repeat in range(3):
                metric = make_distance(dataset.problem, spec)
                clock = time.perf_counter()
                try:
                    metric.signature(sample["positions"])
                    status = "complete"
                except (ValueError, RuntimeError):
                    status = "failed"
                repeated.append({"config_index": index, "method": name, "repeat": repeat,
                                 "seconds": time.perf_counter() - clock, "status": status})
    write_csv(output / "repeated_signature_timings.csv", repeated)
    return signatures, np.asarray(spectra), metrics, timings


def distance_study(config, output, signatures, spectra, metrics, split, log):
    rng = np.random.default_rng(config["seed"])
    results, bootstrap_rows, neighbor_rows, condition_rows = [], [], [], []
    matrices = {}
    for group in ("development", "heldout"):
        ids = np.flatnonzero(np.asarray(split) == group)
        i, j = np.triu_indices(len(ids), 1)
        if group == "development" and len(i) > config["development_pairs"]:
            select = rng.choice(len(i), config["development_pairs"], replace=False)
            i, j = i[select], j[select]
        a, b = ids[i], ids[j]
        full = np.sqrt(np.mean((spectra[a] - spectra[b]) ** 2, axis=1))
        np.savez_compressed(output / f"{group}_reference_distances.npz", left=a, right=b, full_spectrum_rmse=full)
        for name, metric in metrics.items():
            values = signatures[name]
            distance, seconds = np.full(len(a), np.nan), np.zeros(len(a))
            for k, (left, right) in enumerate(zip(a, b)):
                if values[left] is None or values[right] is None:
                    continue
                clock = time.perf_counter()
                distance[k] = metric.between_signatures(values[left], values[right])
                seconds[k] = time.perf_counter() - clock
            np.savez_compressed(output / f"{group}_{name}_distances.npz", left=a, right=b,
                                descriptor_distance=distance, seconds=seconds)
            results.append({"split": group, "method": name, **finite_correlation(distance, full),
                            "attempted_pairs": len(a), "distance_total_seconds": float(seconds.sum()),
                            "distance_mean_seconds": float(seconds[np.isfinite(distance)].mean()) if np.isfinite(distance).any() else None})
            if group == "heldout":
                matrix, reference = np.full((len(ids), len(ids)), np.nan), np.zeros((len(ids), len(ids)))
                matrix[i, j] = matrix[j, i] = distance
                reference[i, j] = reference[j, i] = full
                np.fill_diagonal(matrix, 0)
                matrices[name] = matrix
                for query in range(len(ids)):
                    valid = np.flatnonzero(np.isfinite(matrix[query]) & (np.arange(len(ids)) != query))
                    if len(valid) < 10:
                        continue
                    predicted = valid[np.argsort(matrix[query, valid])[:10]]
                    truth = valid[np.argsort(reference[query, valid])[:10]]
                    chosen = predicted[0]
                    rank = int(np.sum(reference[query, valid] < reference[query, chosen])) + 1
                    neighbor_rows.append({"method": name, "query_config_index": int(ids[query]),
                                          "available_neighbors": len(valid), "recall_at_10": len(set(predicted) & set(truth)) / 10,
                                          "chosen_neighbor_spectrum_rmse": float(reference[query, chosen]),
                                          "chosen_neighbor_true_rank": rank})
                # Resample configurations, then reconstruct their dependent pairs.
                bi, bj = np.triu_indices(len(ids), 1)
                brng = np.random.default_rng(config["seed"] + 100)
                for repeat in range(config["bootstrap_repetitions"]):
                    sampled = brng.integers(0, len(ids), len(ids))
                    li, ri = sampled[bi], sampled[bj]
                    keep = li != ri
                    corr = finite_correlation(matrix[li[keep], ri[keep]], reference[li[keep], ri[keep]])
                    bootstrap_rows.append({"method": name, "repeat": repeat, **corr})
            log.event("pairwise_distances", **results[-1])
    # Compare all methods on the same valid held-out configurations as well.
    ids = np.flatnonzero(np.asarray(split) == "heldout")
    common = np.array([all(signatures[name][index] is not None for name in METHODS) for index in ids])
    ci, cj = np.triu_indices(len(ids), 1)
    common_pair = common[ci] & common[cj]
    full = np.sqrt(np.mean((spectra[ids[ci]] - spectra[ids[cj]])**2, axis=1))
    for name, matrix in matrices.items():
        condition_rows.append({"method": name, "condition": "all_primary_methods_valid",
                               "configurations": int(common.sum()),
                               **finite_correlation(matrix[ci[common_pair], cj[common_pair]], full[common_pair])})
    # Separate definite/indefinite Coulomb regimes instead of hiding their mix.
    mode_info = json.loads((output / "mode_diagnostics.json").read_text())
    pd = {row["config_index"]: row["coulomb_positive_definite"] for row in mode_info if row["method"] == "coulomb_eigenvalues"}
    for label, keep in (("both_coulomb_positive_definite", np.array([pd[int(ids[i])] and pd[int(ids[j])] for i, j in zip(ci, cj)])),
                        ("one_or_both_coulomb_indefinite", np.array([not (pd[int(ids[i])] and pd[int(ids[j])]) for i, j in zip(ci, cj)]))):
        for name, matrix in matrices.items():
            condition_rows.append({"method": name, "condition": label,
                                   **finite_correlation(matrix[ci[keep], cj[keep]], full[keep])})
    write_csv(output / "correlations.csv", results)
    write_csv(output / "bootstrap_correlations.csv", bootstrap_rows)
    write_csv(output / "neighbors.csv", neighbor_rows)
    write_csv(output / "conditional_correlations.csv", condition_rows)
    intervals = []
    for name in metrics:
        row = {"method": name}
        for key in ("pearson", "spearman"):
            values = [x[key] for x in bootstrap_rows if x["method"] == name and x[key] is not None]
            if values:
                row.update({f"{key}_low": float(np.quantile(values, 0.025)),
                            f"{key}_high": float(np.quantile(values, 0.975))})
        intervals.append(row)
    write_csv(output / "bootstrap_intervals.csv", intervals)
    return results


def fine_validation(config, output, dataset, signatures, split, log):
    ids = np.flatnonzero(np.asarray(split) == "heldout")[:config["validation_configurations"]]
    fine_config = dataset.problem.to_config()
    fine_config["frequencies"] = np.linspace(*config["validation_frequency_range"], config["validation_frequency_count"]).tolist()
    fine_problem = PlasmonProblem.from_config(fine_config)
    f = np.asarray(fine_problem.frequencies)
    rows, checks, spectra = [], [], []
    fine_dir = output / "fine_validation"
    fine_dir.mkdir()
    for index in ids:
        sample = dataset[int(index)]
        clock = time.perf_counter()
        spectrum = fine_problem.spectrum(sample["positions"])
        elapsed = time.perf_counter() - clock
        spectra.append(spectrum)
        peaks = top_peaks(f, spectrum)
        np.savez_compressed(fine_dir / f"config_{index:06d}.npz", frequencies=f, spectrum=spectrum, peaks=peaks,
                            positions=sample["positions"], forward_seconds=elapsed)
        for name in (*METHODS, *ABLATIONS):
            value = signatures[name][index]
            if value is not None and METHODS.get(name, ABLATIONS.get(name))["type"] not in ("susceptibility", "downsampled_spectrum", "coulomb_eigenvalues"):
                rows.append({"config_index": int(index), "method": name,
                             **peak_scores(peaks, value[:, 0], config["validation_frequency_range"]),
                             "forward_seconds": elapsed})
        system = transition_system(sample["positions"], dataset.problem.physical)
        bond = system["H"] * system["rho"]
        np.fill_diagonal(bond, -bond.sum(axis=1))
        l = system["B"] @ system["B"].T
        exact = dataset.problem.forward(sample["positions"]).frequency_results[0].susceptibility.numpy()
        paired = transition_response(system, complex(dataset.problem.frequencies[0], dataset.problem.physical["gamma"]))
        checks.append({"config_index": int(index), "fsum_relative_error": float(np.linalg.norm(l-bond) / max(np.linalg.norm(l), 1e-300)),
                       "response_relative_error": float(np.linalg.norm(exact-paired) / max(np.linalg.norm(exact), 1e-300)),
                       "min_coulomb_eigenvalue": float(np.linalg.eigvalsh(system["V"]).min()),
                       "fine_forward_seconds": elapsed})
        if len(checks) % 5 == 0 or len(checks) == 1:
            write_csv(output / "peak_scores.csv", rows)
            write_csv(output / "physics_checks.csv", checks)
            log.event("fine_validation", completed=len(checks), total=len(ids), last_forward_seconds=elapsed)
    write_csv(output / "peak_scores.csv", rows)
    write_csv(output / "physics_checks.csv", checks)
    # Fine-band pairwise quality is distinct from the stored narrow-band study.
    pair_rows = []
    spectra = np.asarray(spectra)
    ai, bi = np.triu_indices(len(ids), 1)
    full = np.sqrt(np.mean((spectra[ai]-spectra[bi])**2, axis=1))
    for name in (*METHODS, *ABLATIONS):
        metric = make_distance(dataset.problem, METHODS.get(name, ABLATIONS.get(name)))
        values = np.full(len(ai), np.nan)
        for k, (a, b) in enumerate(zip(ids[ai], ids[bi])):
            if signatures[name][a] is not None and signatures[name][b] is not None:
                values[k] = metric.between_signatures(signatures[name][a], signatures[name][b])
        pair_rows.append({"method": name, **finite_correlation(values, full)})
        np.savez_compressed(output / f"fine_{name}_distances.npz", left=ids[ai], right=ids[bi],
                            descriptor_distance=values, full_spectrum_rmse=full)
    write_csv(output / "fine_band_correlations.csv", pair_rows)


def run_offline(config, output):
    output = Path(output)
    output.mkdir(exist_ok=False)
    _write_json(output / "config.json", config)
    log = StudyLog(output)
    torch.set_num_threads(1)
    dataset = ConfigurationDataset(config["dataset"])
    if dataset.manifest["status"] != "complete":
        raise ValueError("the descriptor study requires a complete dataset")
    _write_json(output / "dataset_manifest.json", dataset.manifest)
    rng = np.random.default_rng(config["seed"])
    permutation = rng.permutation(len(dataset))
    heldout_count = max(2, int(np.ceil(len(dataset) * config["heldout_fraction"])))
    heldout = set(permutation[:heldout_count].tolist())
    split = ["heldout" if i in heldout else "development" for i in range(len(dataset))]
    _write_json(output / "split.json", {"seed": config["seed"], "config_ids": [r["config_id"] for r in dataset.records],
                                       "split": split, "validation_indices": sorted(heldout)[:config["validation_configurations"]]})
    with timing_events(output / "computation_events.jsonl"):
        with log.phase("signature_construction"):
            signatures, spectra, metrics, _ = signature_study(config, output, dataset, split, log)
        with log.phase("distance_quality"):
            distance_study(config, output, signatures, spectra, metrics, split, log)
        with log.phase("fine_validation"):
            fine_validation(config, output, dataset, signatures, split, log)
    log.event("offline", status="complete")
    log.stream.close()
