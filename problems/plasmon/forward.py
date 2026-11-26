#!/usr/bin/env python3
"""Forward calculation for the plasmon problem (Algorithms 6, 8, and 9).

This module is a direct, heavily documented implementation of ``ForwardPass``
from Algorithm 6 in ``Plasmon_Problem_Pseudocode (2).pdf``.  It constructs the
Coulomb and Hamiltonian matrices for a particle geometry, evaluates the charge
susceptibility and RPA dielectric matrix at each requested frequency, and then
computes the corresponding EELS value.

The reusable entry point is :func:`forward_pass`.  The file can also be invoked
as a command-line program:

    conda run -n torch python forward.py input.json --output results.json

The position matrix in ``input.json`` follows the document's convention: it is
a K x N nested list, so each *column* is one K-dimensional particle position.
Alternatively, omit ``positions`` and request uniformly random positions with
``n_points``, ``n_dimensions``, ``bounds``, and an optional ``random_seed``.
For example:

    {
      "n_points": 3,
      "n_dimensions": 2,
      "bounds": [1.0, 1.0],
      "random_seed": 42,
      "frequency_range": [0.1, 2.0],
      "frequency_resolution": 100,
      "q": 1.0,
      "electron_charge": 1.0,
      "epsilon_b": 1.0,
      "u0": 1.0,
      "gamma": 0.01,
      "fermi_level": 0.0,
      "boltzmann_constant": 8.617333262e-5,
      "temperature": 0.0
    }

All computations use CPU float64/complex128 tensors.  Complex tensors are
written to JSON as objects containing separate ``real`` and ``imag`` arrays.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch


# Public type aliases keep the function signature readable while allowing a
# caller to pass either ordinary Python data or an existing torch tensor.
RealMatrixInput = Union[Sequence[Sequence[float]], torch.Tensor]
RealVectorInput = Union[Sequence[float], torch.Tensor]


@dataclass
class FrequencyResult:
    """All quantities produced for one frequency in Algorithm 6.

    Attributes:
        frequency: The angular frequency omega_m used for this calculation.
        susceptibility: The N x N complex charge-susceptibility matrix chi_0.
        dielectric_matrix: The N x N complex dynamic dielectric matrix
            epsilon_RPA = I - V chi_0.
        dielectric_eigenvalues: Eigenvalues delta_(m,j), sorted in
            non-increasing order of magnitude as required by Algorithm 6.
        dielectric_eigenvectors: Matrix P_m whose j-th column corresponds to
            ``dielectric_eigenvalues[j]``.
        eels_per_eigenvalue: Algorithm 8 applied separately to every dielectric
            eigenvalue.
        first_eels: Algorithm 9: the maximum value in
            ``eels_per_eigenvalue``.
    """

    frequency: float
    susceptibility: torch.Tensor
    dielectric_matrix: torch.Tensor
    dielectric_eigenvalues: torch.Tensor
    dielectric_eigenvectors: torch.Tensor
    eels_per_eigenvalue: torch.Tensor
    first_eels: float


@dataclass
class ForwardPassResult:
    """Every matrix and eigensystem produced by Algorithm 6.

    The Hamiltonian eigenvectors use the same layout as the document: each
    column is one eigenvector psi_i.  The eigenvalues and columns are sorted in
    non-increasing order of eigenvalue magnitude.
    """

    positions: torch.Tensor
    frequencies: torch.Tensor
    coulomb_matrix: torch.Tensor
    hamiltonian: torch.Tensor
    hamiltonian_eigenvalues: torch.Tensor
    hamiltonian_eigenvectors: torch.Tensor
    frequency_results: List[FrequencyResult]


def _as_float64_tensor(value: Any, name: str) -> torch.Tensor:
    """Copy user data into a finite, real, CPU float64 tensor.

    Copying is intentional: it prevents later mutation of a caller-owned tensor
    from silently changing the stored result.  Algorithm 6 is real-valued until
    chi_0 is formed, so complex inputs are rejected instead of truncated.
    """

    if isinstance(value, torch.Tensor) and torch.is_complex(value):
        raise ValueError("{} must be real-valued".format(name))

    try:
        tensor = torch.as_tensor(value, dtype=torch.float64, device="cpu").clone()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("{} must contain real numeric values".format(name)) from exc

    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("{} must contain only finite values".format(name))
    return tensor


def _validate_nonnegative(value: float, name: str) -> float:
    """Validate one finite scalar that the document declares non-negative."""

    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("{} must be a finite, non-negative number".format(name))
    return value


def _fermi_function(
    energies: torch.Tensor,
    fermi_level: float,
    boltzmann_constant: float,
    temperature: float,
) -> torch.Tensor:
    """Evaluate the Fermi function stated in Table 1 of the document.

    For positive temperature this evaluates

        f(E) = 1 / (1 + exp((E - x0) / (k_B T))).

    ``torch.sigmoid`` is algebraically identical but numerically stable for
    large exponents.  At T = 0 (or k_B = 0), direct substitution would divide
    by zero.  We therefore use the zero-temperature step-function limit named
    by the document: 1 below x0, 0 above x0, and the symmetric limiting value
    1/2 exactly at x0.
    """

    thermal_energy = boltzmann_constant * temperature
    if thermal_energy == 0.0:
        below = energies < fermi_level
        above = energies > fermi_level
        return torch.where(
            below,
            torch.ones_like(energies),
            torch.where(above, torch.zeros_like(energies), torch.full_like(energies, 0.5)),
        )

    return torch.sigmoid(-(energies - fermi_level) / thermal_energy)


def eels(complex_values: torch.Tensor) -> torch.Tensor:
    """Apply Algorithm 8 elementwise: Im(z) / (Re(z)^2 + Im(z)^2).

    EELS is undefined at z = 0 because both numerator and denominator vanish.
    Raising an explicit error makes an invalid physical state easier to diagnose
    than a quiet NaN in a large JSON result.
    """

    if not isinstance(complex_values, torch.Tensor):
        complex_values = torch.as_tensor(complex_values, dtype=torch.complex128)
    values = complex_values.to(device="cpu", dtype=torch.complex128)
    denominator = values.real.square() + values.imag.square()
    if bool((denominator == 0.0).any()):
        raise ValueError("EELS is undefined for a zero dielectric eigenvalue")
    return values.imag / denominator


def first_eels_tensor(complex_values: torch.Tensor) -> torch.Tensor:
    """Differentiable FirstEELS along the last axis (optionally batched)."""
    values = eels(complex_values)
    if values.ndim == 0 or values.numel() == 0:
        raise ValueError("FirstEELS requires at least one complex value")
    return torch.amax(values, dim=-1)


def first_eels(complex_values: torch.Tensor) -> float:
    """Apply Algorithm 9: return the maximum Algorithm-8 EELS value."""
    values = eels(complex_values)
    if values.numel() == 0:
        raise ValueError("FirstEELS requires at least one complex value")
    return float(values.max().item())


def interaction_matrices(
    distances: torch.Tensor, *, q: float, electron_charge: float,
    epsilon_b: float, u0: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct V and H from a symmetric distance matrix without detaching.

    Callers supply finite, positive off-diagonal distances. A safe diagonal
    avoids division by zero even during backward; it does not soften or clip
    any physical distance.
    """
    n = distances.shape[-1]
    mask = ~torch.eye(n, dtype=torch.bool, device=distances.device)
    if bool((distances[mask] <= 0).any()):
        raise ValueError("distinct particles must not occupy the same position")
    safe_distances = torch.where(mask, distances, torch.ones_like(distances))
    coulomb = torch.where(
        mask, electron_charge ** 2 / (4 * math.pi * epsilon_b * safe_distances),
        torch.full_like(distances, u0 / epsilon_b),
    )
    hamiltonian = torch.where(
        mask, -safe_distances.pow(-q), torch.zeros_like(distances),
    )
    return coulomb, hamiltonian


def susceptibility_from_eigensystem(
    energies: torch.Tensor, eigenvectors: torch.Tensor, frequency: float, *,
    gamma: float, fermi_level: float, boltzmann_constant: float, temperature: float,
) -> torch.Tensor:
    """Algorithm 6's response, shared by the forward and inverse solvers."""
    occupations = _fermi_function(energies, fermi_level, boltzmann_constant, temperature)
    denominator = (energies[:, None] - energies[None, :]).to(torch.complex128)
    denominator = denominator - complex(frequency, gamma)
    if bool((denominator == 0).any()):
        raise ValueError(
            "chi_0 is undefined because E_i-E_j-omega-i*gamma is zero "
            "for frequency {}".format(frequency)
        )
    response = (occupations[:, None] - occupations[None, :]).to(torch.complex128)
    response = response / denominator
    vectors = eigenvectors.to(torch.complex128)
    return 2.0 * torch.einsum(
        "ij,ai,bi,bj,aj->ab", response, vectors.conj(), vectors,
        vectors.conj(), vectors,
    )


def generate_random_positions(
    n_points: int,
    n_dimensions: int = 2,
    bounds: Optional[RealVectorInput] = None,
    random_seed: Optional[int] = None,
) -> torch.Tensor:
    """Generate a K x N position matrix uniformly within a bounding box.

    This implements the random initialization described by Algorithms 1 and 2:
    coordinate k of every point is sampled uniformly from ``[0, B_k]``.  As is
    conventional for pseudo-random floating-point sampling, the upper endpoint
    has probability zero and is normally not produced by ``torch.rand``.

    Args:
        n_points: Number of particles N.  Must be a positive integer.
        n_dimensions: Number of spatial dimensions K.  Defaults to 2.
        bounds: K bounding lengths B_1, ..., B_K.  If omitted, every dimension
            has unit length.
        random_seed: Optional non-negative integer seed.  Supplying the same
            seed and inputs produces the same position matrix without changing
            PyTorch's global random-number state.

    Returns:
        A CPU float64 tensor of shape K x N, with particles along columns.
    """

    # bool is a subclass of int in Python, but accepting True as one particle
    # would be surprising and is therefore explicitly disallowed.
    if isinstance(n_points, bool) or not isinstance(n_points, int) or n_points < 1:
        raise ValueError("n_points must be a positive integer")
    if (
        isinstance(n_dimensions, bool)
        or not isinstance(n_dimensions, int)
        or n_dimensions < 1
    ):
        raise ValueError("n_dimensions must be a positive integer")

    if bounds is None:
        bound_tensor = torch.ones(n_dimensions, dtype=torch.float64)
    else:
        bound_tensor = _as_float64_tensor(bounds, "bounds")
        if bound_tensor.ndim != 1 or bound_tensor.numel() != n_dimensions:
            raise ValueError(
                "bounds must contain exactly n_dimensions bounding lengths"
            )
        if bool((bound_tensor < 0.0).any()):
            raise ValueError("bounds must be non-negative")

    # If every dimension has zero length, multiple requested particles would
    # necessarily coincide and make Algorithm 6's divisions undefined.
    if n_points > 1 and bool((bound_tensor == 0.0).all()):
        raise ValueError(
            "at least one bound must be positive when generating multiple points"
        )

    generator: Optional[torch.Generator] = None
    if random_seed is not None:
        if (
            isinstance(random_seed, bool)
            or not isinstance(random_seed, int)
            or random_seed < 0
            or random_seed >= 2 ** 63
        ):
            raise ValueError("random_seed must be an integer in [0, 2^63)")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(random_seed)

    # torch.rand produces an N-independent K x N sample.  Multiplying each row
    # by its B_k maps the unit box to the document's requested bounding box.
    unit_positions = torch.rand(
        (n_dimensions, n_points),
        dtype=torch.float64,
        device="cpu",
        generator=generator,
    )
    return unit_positions * bound_tensor[:, None]


def generate_frequencies(
    frequency_range: RealVectorInput,
    frequency_resolution: int,
) -> torch.Tensor:
    """Generate inclusive, evenly spaced frequencies over an input range.

    Args:
        frequency_range: Two values ``[start, stop]`` with
            ``0 <= start <= stop``.
        frequency_resolution: Number of samples, including both endpoints.
            At least two samples are required so both endpoints are represented.

    Returns:
        A one-dimensional CPU float64 tensor.  For example, the range
        ``[0.0, 1.0]`` with resolution 5 gives
        ``[0.0, 0.25, 0.5, 0.75, 1.0]``.
    """

    range_tensor = _as_float64_tensor(frequency_range, "frequency_range")
    if range_tensor.ndim != 1 or range_tensor.numel() != 2:
        raise ValueError("frequency_range must contain exactly [start, stop]")

    start = float(range_tensor[0].item())
    stop = float(range_tensor[1].item())
    if start < 0.0:
        raise ValueError("frequency_range start must be non-negative")
    if stop < start:
        raise ValueError("frequency_range stop must be greater than or equal to start")
    if (
        isinstance(frequency_resolution, bool)
        or not isinstance(frequency_resolution, int)
        or frequency_resolution < 2
    ):
        raise ValueError("frequency_resolution must be an integer of at least 2")

    # torch.linspace includes start and stop and produces exactly the requested
    # number of values, which is the chosen meaning of "resolution" here.
    return torch.linspace(
        start,
        stop,
        steps=frequency_resolution,
        dtype=torch.float64,
        device="cpu",
    )


def forward_pass(
    positions: RealMatrixInput,
    frequencies: RealVectorInput,
    *,
    q: float,
    electron_charge: float,
    epsilon_b: float,
    u0: float,
    gamma: float,
    fermi_level: float,
    boltzmann_constant: float,
    temperature: float,
) -> ForwardPassResult:
    """Execute Algorithm 6 and return every forward-calculation quantity.

    Args:
        positions: K x N matrix R.  Column ``a`` is position vector r_a.
        frequencies: The M frequencies omega_1, ..., omega_M.
        q: Real exponent in the off-diagonal Hamiltonian term.
        electron_charge: Magnitude e of a single electron's charge.
        epsilon_b: Background dielectric constant epsilon_b.  It must be
            strictly positive because it appears in the denominator of V.
        u0: Onsite Coulomb interaction parameter U_0 in vacuum.
        gamma: Non-negative finite broadening constant.
        fermi_level: x0 in the document's Fermi function.
        boltzmann_constant: k_B in the document's Fermi function.  It is an
            explicit input so callers can use a unit system consistent with
            their energies and temperatures.
        temperature: T in the document's Fermi function.

    Returns:
        A :class:`ForwardPassResult` containing V, H, the Hamiltonian
        eigensystem, and every frequency-dependent intermediate and final
        result.

    Raises:
        ValueError: If shapes, physical parameters, or particle positions make
            one of the document's formulas undefined.
    """

    # ---------------------------------------------------------------------
    # Validate and normalize the document's inputs.
    # ---------------------------------------------------------------------
    position_tensor = _as_float64_tensor(positions, "positions")
    frequency_tensor = _as_float64_tensor(frequencies, "frequencies")

    if position_tensor.ndim != 2:
        raise ValueError("positions must be a K x N matrix")
    if position_tensor.shape[0] < 1 or position_tensor.shape[1] < 1:
        raise ValueError("positions must describe at least one dimension and one particle")
    if frequency_tensor.ndim != 1 or frequency_tensor.numel() < 1:
        raise ValueError("frequencies must be a non-empty one-dimensional sequence")
    if bool((frequency_tensor < 0.0).any()):
        raise ValueError("frequencies must be non-negative as specified by the document")

    q = float(q)
    fermi_level = float(fermi_level)
    if not math.isfinite(q):
        raise ValueError("q must be a finite real number")
    if not math.isfinite(fermi_level):
        raise ValueError("fermi_level must be a finite real number")

    electron_charge = _validate_nonnegative(electron_charge, "electron_charge")
    epsilon_b = _validate_nonnegative(epsilon_b, "epsilon_b")
    u0 = _validate_nonnegative(u0, "u0")
    gamma = _validate_nonnegative(gamma, "gamma")
    boltzmann_constant = _validate_nonnegative(boltzmann_constant, "boltzmann_constant")
    temperature = _validate_nonnegative(temperature, "temperature")
    if epsilon_b == 0.0:
        raise ValueError("epsilon_b must be positive because Algorithm 6 divides by it")

    number_of_particles = position_tensor.shape[1]

    # ``displacements[a, b]`` is r_b - r_a.  Since particles occupy columns of
    # R, transposing gives an N x K array that broadcasts naturally.
    particle_rows = position_tensor.transpose(0, 1)
    displacements = particle_rows.unsqueeze(0) - particle_rows.unsqueeze(1)
    distances = torch.linalg.vector_norm(displacements, dim=2)

    # Every off-diagonal formula divides by ||r_b-r_a||.  Two particles at the
    # same position would therefore make both V and H undefined.
    off_diagonal = ~torch.eye(number_of_particles, dtype=torch.bool)
    if bool((distances[off_diagonal] == 0.0).any()):
        raise ValueError("distinct particles must not occupy the same position")

    # ---------------------------------------------------------------------
    # Algorithm 6, lines 1-12: construct the Coulomb matrix V and Hamiltonian H.
    # ---------------------------------------------------------------------
    coulomb_matrix, hamiltonian = interaction_matrices(
        distances, q=q, electron_charge=electron_charge, epsilon_b=epsilon_b, u0=u0,
    )

    # ---------------------------------------------------------------------
    # Algorithm 6, line 13: eigendecompose H.  H is real symmetric, so ``eigh``
    # gives real eigenvalues and an orthonormal real eigenvector basis.  PyTorch
    # returns ascending algebraic order; the document's variable table requires
    # non-increasing order of magnitude, so reorder both eigenvalues and columns.
    # ---------------------------------------------------------------------
    hamiltonian_eigenvalues, hamiltonian_eigenvectors = torch.linalg.eigh(hamiltonian)
    h_order = torch.argsort(torch.abs(hamiltonian_eigenvalues), descending=True)
    hamiltonian_eigenvalues = hamiltonian_eigenvalues[h_order]
    hamiltonian_eigenvectors = hamiltonian_eigenvectors[:, h_order]

    identity = torch.eye(number_of_particles, dtype=torch.complex128)
    frequency_results: List[FrequencyResult] = []

    # ---------------------------------------------------------------------
    # Algorithm 6, lines 14-20: evaluate all frequency-dependent quantities.
    # ---------------------------------------------------------------------
    for omega_tensor in frequency_tensor:
        omega = float(omega_tensor.item())

        # In the document, psi_i is the i-th eigenvector and psi_(i,a) is its
        # a-th component.  Eigenvectors are columns here, hence psi_(i,a) is
        # ``P[a, i]``.  The shared susceptibility helper evaluates precisely
        #
        #   chi[a,b] = 2 sum_(i,j) response[i,j]
        #                       conj(P[a,i]) P[b,i]
        #                       conj(P[b,j]) P[a,j].
        #
        # H's eigenvectors are real, as noted in the PDF, but conjugation is
        # retained to mirror the written equation exactly.
        susceptibility = susceptibility_from_eigensystem(
            hamiltonian_eigenvalues, hamiltonian_eigenvectors, omega,
            gamma=gamma, fermi_level=fermi_level,
            boltzmann_constant=boltzmann_constant, temperature=temperature,
        )

        # Algorithm 6, line 18: epsilon_RPA(omega_m) = I - V chi_0(omega_m).
        dielectric_matrix = identity - coulomb_matrix.to(torch.complex128) @ susceptibility

        # Algorithm 6, line 19.  epsilon_RPA is generally complex and is not
        # guaranteed Hermitian, so the general ``eig`` routine is required.
        dielectric_eigenvalues, dielectric_eigenvectors = torch.linalg.eig(
            dielectric_matrix
        )
        dielectric_order = torch.argsort(
            torch.abs(dielectric_eigenvalues), descending=True
        )
        dielectric_eigenvalues = dielectric_eigenvalues[dielectric_order]
        dielectric_eigenvectors = dielectric_eigenvectors[:, dielectric_order]

        # Algorithms 8 and 9, called by Algorithm 6 line 20.
        per_eigenvalue_eels = eels(dielectric_eigenvalues)
        maximum_eels = float(torch.amax(per_eigenvalue_eels).item())

        frequency_results.append(
            FrequencyResult(
                frequency=omega,
                susceptibility=susceptibility,
                dielectric_matrix=dielectric_matrix,
                dielectric_eigenvalues=dielectric_eigenvalues,
                dielectric_eigenvectors=dielectric_eigenvectors,
                eels_per_eigenvalue=per_eigenvalue_eels,
                first_eels=maximum_eels,
            )
        )

    return ForwardPassResult(
        positions=position_tensor,
        frequencies=frequency_tensor,
        coulomb_matrix=coulomb_matrix,
        hamiltonian=hamiltonian,
        hamiltonian_eigenvalues=hamiltonian_eigenvalues,
        hamiltonian_eigenvectors=hamiltonian_eigenvectors,
        frequency_results=frequency_results,
    )


def _tensor_to_json(tensor: torch.Tensor) -> Any:
    """Convert a tensor to the explicit JSON representation used by the CLI."""

    detached = tensor.detach().cpu()
    if torch.is_complex(detached):
        return {
            "real": detached.real.tolist(),
            "imag": detached.imag.tolist(),
        }
    return detached.tolist()


def result_to_dict(result: ForwardPassResult) -> Dict[str, Any]:
    """Convert :class:`ForwardPassResult` into JSON-serializable built-ins."""

    return {
        "positions": _tensor_to_json(result.positions),
        "frequencies": _tensor_to_json(result.frequencies),
        "coulomb_matrix": _tensor_to_json(result.coulomb_matrix),
        "hamiltonian": _tensor_to_json(result.hamiltonian),
        "hamiltonian_eigenvalues": _tensor_to_json(result.hamiltonian_eigenvalues),
        "hamiltonian_eigenvectors": _tensor_to_json(result.hamiltonian_eigenvectors),
        "frequency_results": [
            {
                "frequency": item.frequency,
                "susceptibility": _tensor_to_json(item.susceptibility),
                "dielectric_matrix": _tensor_to_json(item.dielectric_matrix),
                "dielectric_eigenvalues": _tensor_to_json(
                    item.dielectric_eigenvalues
                ),
                "dielectric_eigenvectors": _tensor_to_json(
                    item.dielectric_eigenvectors
                ),
                "eels_per_eigenvalue": _tensor_to_json(item.eels_per_eigenvalue),
                "first_eels": item.first_eels,
            }
            for item in result.frequency_results
        ],
    }


def _build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line parser separately to keep ``main`` compact."""

    parser = argparse.ArgumentParser(
        description="Run Algorithm 6 (ForwardPass) from a JSON input file."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="JSON file containing geometry, frequencies, and physical parameters",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="write JSON results here; omit to print them to standard output",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point; returns a conventional process status code."""

    args = _build_argument_parser().parse_args(argv)

    with args.input.open("r", encoding="utf-8") as input_file:
        payload = json.load(input_file)

    required_keys = {
        "q",
        "electron_charge",
        "epsilon_b",
        "u0",
        "gamma",
        "fermi_level",
        "boltzmann_constant",
        "temperature",
    }
    missing_keys = sorted(required_keys.difference(payload))
    if missing_keys:
        raise ValueError("input JSON is missing: {}".format(", ".join(missing_keys)))

    # Explicit positions always take precedence, as promised by the CLI
    # contract.  Otherwise generate R using the optional random-position
    # settings.  Only n_points is mandatory in the random-generation form.
    if "positions" in payload:
        positions = payload["positions"]
    else:
        if "n_points" not in payload:
            raise ValueError(
                "input JSON must contain either positions or n_points"
            )
        positions = generate_random_positions(
            payload["n_points"],
            n_dimensions=payload.get("n_dimensions", 2),
            bounds=payload.get("bounds"),
            random_seed=payload.get("random_seed"),
        )

    # An explicit frequency list takes precedence. Otherwise generate exactly
    # frequency_resolution inclusive, evenly spaced samples over the range.
    if "frequencies" in payload:
        frequencies = payload["frequencies"]
    else:
        if "frequency_range" not in payload or "frequency_resolution" not in payload:
            raise ValueError(
                "input JSON must contain either frequencies or both "
                "frequency_range and frequency_resolution"
            )
        frequencies = generate_frequencies(
            payload["frequency_range"],
            payload["frequency_resolution"],
        )

    # Forward only the documented keys.  This catches misspelled required keys
    # above without coupling the numerical API to CLI-only configuration.
    result = forward_pass(
        positions,
        frequencies,
        q=payload["q"],
        electron_charge=payload["electron_charge"],
        epsilon_b=payload["epsilon_b"],
        u0=payload["u0"],
        gamma=payload["gamma"],
        fermi_level=payload["fermi_level"],
        boltzmann_constant=payload["boltzmann_constant"],
        temperature=payload["temperature"],
    )
    output_text = json.dumps(result_to_dict(result), indent=2, allow_nan=False)

    if args.output is None:
        print(output_text)
    else:
        args.output.write_text(output_text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
