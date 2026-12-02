"""Frequency-sweep-free descriptors of the repository's finite-temperature RPA.

For each E_j > E_i, B[:,t] = psi_i psi_j sqrt((E_j-E_i)(f_i-f_j)).
Then chi(z) = 4 B (z^2-D^2)^-1 B.T, including z=omega+i*gamma.
The f-sum matrix is L=B B.T. With this repository's negative hopping,
L_ab = H_ab rho_ab off diagonal (the opposite sign to the supplied PDF).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from forward import _fermi_function, interaction_matrices


class UnstableDescriptorError(ValueError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def transition_system(positions, physical, *, transitions=True):
    """Build the exact transition representation using actual Fermi occupations."""
    started = time.perf_counter()
    positions = torch.as_tensor(np.asarray(positions).copy(), dtype=torch.float64)
    distances = torch.linalg.vector_norm(positions.T[:, None] - positions.T[None, :], dim=-1)
    v, h = interaction_matrices(distances, **{k: physical[k] for k in (
        "q", "electron_charge", "epsilon_b", "u0")})
    matrix_seconds = time.perf_counter() - started
    if not transitions:
        return {"V": v.numpy(), "H": h.numpy(), "B": np.empty((len(v), 0)),
                "delta": np.empty(0), "timing_seconds": {"interaction_matrices": matrix_seconds}}
    clock = time.perf_counter()
    energies, vectors = torch.linalg.eigh(h)
    occupations = _fermi_function(energies, **{k: physical[k] for k in (
        "fermi_level", "boltzmann_constant", "temperature")})
    e, psi, f = energies.numpy(), vectors.numpy(), occupations.numpy()
    i, j = np.triu_indices(len(e), 1)
    delta, df = e[j] - e[i], f[i] - f[j]
    keep = (delta > 0) & (df > 0)
    delta, df, i, j = delta[keep], df[keep], i[keep], j[keep]
    q = psi[:, i] * psi[:, j]
    b = q * np.sqrt(delta * df)
    return {
        "V": v.numpy(), "H": h.numpy(), "energies": e, "vectors": psi,
        "occupations": f, "delta": delta, "df": df, "Q": q, "B": b,
        "rho": (psi * f) @ psi.T,
        "timing_seconds": {"interaction_matrices": matrix_seconds,
                           "single_particle_and_transitions": time.perf_counter() - clock},
    }


def transition_response(system, z):
    b, d = system["B"], system["delta"]
    return 4 * (b / (z * z - d * d)) @ b.T


def compressed_oscillators(system, bins=3, rank_rtol=1e-12):
    """Moment-preserving bin oscillators, each factored in site space.

    Preserve sum B_t B_t.T exactly up to the logged rank truncation. The bin
    squared frequency is the B-norm-weighted mean Delta^2. Empty bins vanish.
    """
    b, d = system["B"], system["delta"]
    if not len(d):
        return b.copy(), d.copy()
    edges = np.linspace(d.min(), d.max(), bins + 1)
    labels = np.minimum(np.searchsorted(edges[1:], d, side="right"), bins - 1)
    factors, squared = [], []
    for k in range(bins):
        block = b[:, labels == k]
        if not block.shape[1]:
            continue
        u, s, _ = np.linalg.svd(block, full_matrices=False)
        keep = s > rank_rtol * s[0]
        factors.append(u[:, keep] * s[keep])
        weights = np.sum(block * block, axis=0)
        center = float(weights @ (d[labels == k] ** 2) / weights.sum())
        squared.extend([center] * int(keep.sum()))
    return np.concatenate(factors, axis=1), np.sqrt(squared)


def descriptor(system, kind, *, bins=3, weighting="uniform", stability_rtol=1e-10):
    """Return (frequency, mass) rows and diagnostics; never hide unstable modes.

    Coulomb eigenvalues are signed features, not claimed resonance frequencies.
    charge_norm weights are a nonnegative charge-pattern proxy, not EELS weights.
    """
    clock = time.perf_counter()
    v, b, d = system["V"], system["B"], system["delta"]
    ve = np.linalg.eigvalsh(v)
    info = {"type": kind, "transition_count": len(d), "min_coulomb_eigenvalue": float(ve.min()),
            "coulomb_positive_definite": bool(ve.min() > 0), "weighting": weighting}
    eigen_clock = time.perf_counter()
    if kind == "coulomb_eigenvalues":
        values, weights = ve, np.ones(len(ve))
        info["matrix_dimension"] = len(ve)
    elif kind == "bare_transitions":
        values = d.copy()
        weights = np.ones(len(d)) if weighting == "uniform" else np.sum(b * b, axis=0)
        info["matrix_dimension"] = 0
    else:
        if kind in ("casida", "compressed_casida"):
            if kind == "compressed_casida":
                b, d = compressed_oscillators(system, bins)
                info["bins"] = bins
                info["fsum_compression_relative_error"] = float(
                    np.linalg.norm(b @ b.T - system["B"] @ system["B"].T) /
                    max(np.linalg.norm(system["B"] @ system["B"].T), 1e-300))
            matrix = np.diag(d * d) + 4 * b.T @ v @ b
        elif kind == "fsum":
            l = b @ b.T
            le, lu = np.linalg.eigh(l)
            # L=B B.T is PSD by construction; negative roundoff is numerical.
            root = (lu * np.sqrt(np.maximum(le, 0))) @ lu.T
            matrix = 4 * root @ v @ root
        else:
            raise ValueError(f"unknown descriptor {kind!r}")
        info["matrix_dimension"] = len(matrix)
        eig, u = np.linalg.eigh((matrix + matrix.T) * 0.5)
        tol = stability_rtol * max(1.0, float(np.max(np.abs(eig), initial=0)))
        info.update(min_squared_frequency=float(eig.min()) if len(eig) else None,
                    negative_modes=int(np.sum(eig < -tol)),
                    roundoff_negative_modes=int(np.sum((eig < 0) & (eig >= -tol))))
        if np.any(eig < -tol):
            raise UnstableDescriptorError(f"{kind} has {info['negative_modes']} unstable modes", info)
        # The uniform f-sum zero mode is not a plasmon. Casida zero modes are
        # retained at zero after documented roundoff handling.
        keep = eig > tol if kind == "fsum" else np.ones(len(eig), dtype=bool)
        values = np.sqrt(np.maximum(eig[keep], 0))
        charges = (b if kind != "fsum" else root) @ u[:, keep]
        weights = np.ones(len(values)) if weighting == "uniform" else np.sum(charges * charges, axis=0)
    info["descriptor_eigensystem_seconds"] = time.perf_counter() - eigen_clock
    info["raw_mode_count"] = len(values)
    if len(values) == 0 or not np.any(weights > 0):
        # A zero-response system is represented explicitly by an atom at zero.
        values, weights = np.array([0.0]), np.array([1.0])
        info["zero_response_atom"] = True
    order = np.argsort(values)
    result = np.column_stack((values[order], weights[order]))
    info["descriptor_seconds"] = time.perf_counter() - clock
    return result, info
