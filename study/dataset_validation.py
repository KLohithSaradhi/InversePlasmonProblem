"""Audit saved geometry/matrices and independently recompute selected spectra."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from study.dataset import ConfigurationDataset


def validate_dataset(path, recompute=3):
    if isinstance(recompute, bool) or not isinstance(recompute, int) or recompute < 0:
        raise ValueError("recompute must be a nonnegative integer")
    dataset = ConfigurationDataset(path)
    ids = [record["config_id"] for record in dataset.records]
    if ids != list(range(len(dataset))):
        raise ValueError("dataset IDs are not a contiguous prefix starting at zero")
    expected = dataset.manifest["config"]["n_configurations"]
    if dataset.manifest["status"] == "complete" and len(dataset) != expected:
        raise ValueError("complete dataset has missing records")
    selected = {int(index) for index in np.linspace(0, len(dataset) - 1, min(recompute, len(dataset)), dtype=int)}
    occupancies, peak_values = set(), []
    min_distance, size_bytes, max_recomputed_error = np.inf, 0, 0.0
    original_threads = torch.get_num_threads()
    torch.set_num_threads(dataset.manifest["config"]["torch_threads"])
    try:
        for index, record in enumerate(dataset.records):
            file = dataset.path / record["file"]
            if hashlib.sha256(file.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"checksum mismatch for {file.name}")
            arrays = dataset[index]
            positions = arrays["positions"]
            occupancy = tuple(sorted(map(tuple, positions.T.tolist())))
            occupancies.add(occupancy)
            distances = torch.pdist(torch.from_numpy(positions.T.copy()))
            if distances.numel():
                min_distance = min(min_distance, float(distances.min()))
            np.testing.assert_allclose(arrays["V"], arrays["V"].T, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(arrays["H"], arrays["H"].T, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(np.diag(arrays["H"]), 0, rtol=0, atol=0)
            np.testing.assert_allclose(
                np.diag(arrays["V"]), dataset.problem.physical["u0"] / dataset.problem.physical["epsilon_b"],
                rtol=1e-12, atol=1e-12,
            )
            np.testing.assert_allclose(
                arrays["susceptibility"], arrays["susceptibility"].transpose(0, 2, 1),
                rtol=1e-10, atol=1e-11,
            )
            if index in selected:
                with torch.no_grad():
                    actual = dataset.problem.forward(positions)
                chi = np.stack([item.susceptibility.numpy() for item in actual.frequency_results])
                spectrum = np.array([item.first_eels for item in actual.frequency_results])
                for name, value in (("V", actual.coulomb_matrix.numpy()), ("H", actual.hamiltonian.numpy()),
                                    ("susceptibility", chi), ("spectrum", spectrum)):
                    np.testing.assert_allclose(arrays[name], value, rtol=1e-10, atol=1e-12)
                max_recomputed_error = max(max_recomputed_error, float(np.max(np.abs(arrays["spectrum"] - spectrum))))
            size_bytes += file.stat().st_size
            peak_values.append(float(arrays["spectrum"].max()))
    finally:
        torch.set_num_threads(original_threads)
    return {
        "dataset_status": dataset.manifest["status"], "configurations_verified": len(dataset),
        "expected_configurations": expected, "unique_occupancy_configurations": len(occupancies),
        "compressed_shard_bytes": size_bytes,
        "minimum_observed_pair_distance": float(min_distance) if np.isfinite(min_distance) else None,
        "recomputed_config_ids": sorted(selected), "max_recomputed_spectrum_error": max_recomputed_error,
        "spectrum_peak_range": [min(peak_values), max(peak_values)] if peak_values else None,
        "checks": ["checksums", "finite_arrays", "shapes_and_precision", "bounds", "grid_occupancy",
                   "V_H_symmetry_and_diagonals", "susceptibility_symmetry", "selected_forward_recomputation"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--recompute", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    summary = validate_dataset(args.dataset, args.recompute)
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
