#!/usr/bin/env python3
"""Plot target/initial/final spectra and the verified inverse iteration errors."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_inverse_result(input_path, output_path):
    result = json.loads(Path(input_path).read_text(encoding="utf-8"))
    frequencies = result["frequencies"]
    order = sorted(range(len(frequencies)), key=frequencies.__getitem__)
    ordered_frequencies = [frequencies[index] for index in order]
    def ordered(values):
        return [values[index] for index in order]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].plot(ordered_frequencies, ordered(result["target_spectrum"]), label="Target", color="black")
    axes[0].plot(ordered_frequencies, ordered(result["initial_spectrum"]), "--", label="Initial", color="tab:orange")
    axes[0].plot(
        ordered_frequencies, ordered([item["first_eels"] for item in result["frequency_results"]]),
        label="Reconstructed", color="tab:blue", linewidth=1.5,
    )
    axes[0].set(xlabel="Frequency", ylabel="FirstEELS", title="Full sampled spectrum")
    axes[0].legend()
    errors = [result["initial_rmse"]] + [math.sqrt(item["mse_after"]) for item in result["history"]]
    axes[1].plot(range(len(errors)), errors, marker="o", markersize=3)
    axes[1].set(xlabel="Reverse sweep", ylabel="Spectrum RMSE", title=f"Forward verification: {result['status']}")
    axes[1].ticklabel_format(axis="y", style="plain", useOffset=False)
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", "-o", type=Path, default=Path("results_inverse.png"))
    args = parser.parse_args()
    plot_inverse_result(args.input, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
