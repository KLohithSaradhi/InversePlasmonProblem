"""Geometry symmetries and frequency-resolution study.

Migrated from study/legacy_notebooks/explore.ipynb. Spectrum calculations use the shared forward model.
"""
from pathlib import Path

def run_study(settings, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    plot_count=0
    def display(figure):
        nonlocal plot_count
        plot_count+=1
        figure.savefig(output/f'geometry_{plot_count:02d}.png',dpi=150)
        figure.savefig(output/f'geometry_{plot_count:02d}.pdf')
    # NumPy, PyTorch, Matplotlib and IPython; Study 2 uses the repository paired backend.
    import math
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from matplotlib.patches import Rectangle

    SEED = settings.get('seed', 437685)
    N_POINTS = settings.get('n_points', 10)
    TORCH_THREADS = settings.get('torch_threads', 1)
    BOX = np.asarray(settings.get("box", [1.0,1.0]), dtype=float)
    SPACING = settings.get('spacing', 0.05)
    PHYSICAL = settings.get('physical', {'q': 1.0, 'electron_charge': 1.0, 'epsilon_b': 2.0, 'u0': 1.0, 'gamma': 0.01, 'fermi_level': 0.0, 'boltzmann_constant': 8.617333262e-05, 'temperature': 300.0})

    # Wider window and finer sampling; physical broadening stays at gamma=0.01.
    FREQUENCY_RANGE = settings.get('frequency_range', (0.1, 30.0))
    FREQUENCY_COUNT = settings.get('frequency_count', 6001)
    FREQUENCIES = torch.linspace(*FREQUENCY_RANGE, FREQUENCY_COUNT, dtype=torch.float64).numpy()
    PEAK_PROMINENCE_FRACTION = settings.get('peak_prominence_fraction', 0.05)
    MIN_PEAK_SEPARATION = settings.get('min_peak_separation', 0.05)
    MAX_REFINEMENTS = settings.get('max_refinements', 3)
    PEAK_HEIGHT_RTOL = settings.get('peak_height_rtol', 0.01)
    if type(MAX_REFINEMENTS) is not int or MAX_REFINEMENTS<1:raise ValueError('max_refinements must be >= 1')
    if (BOX.shape != (2,) or not np.isfinite(BOX).all() or np.any(BOX <= 0)
            or SPACING is None or not np.isfinite(SPACING) or SPACING <= 0):
        raise ValueError('Use two positive box lengths and a positive grid spacing.')
    box_steps = np.rint(BOX/SPACING).astype(int)
    if not np.allclose(box_steps*SPACING, BOX, rtol=0, atol=1e-12):
        raise ValueError('Use box lengths that are integer multiples of grid_spacing.')
    torch.set_num_threads(TORCH_THREADS)

    def random_config(seed, n_points):
        """Uniformly choose distinct grid sites. No geometry or spectrum filtering."""
        rng = np.random.default_rng(seed)
        shape = tuple(box_steps + 1)
        sites = rng.choice(np.prod(shape), size=n_points, replace=False)
        return np.array(np.unravel_index(sites, shape)) * SPACING


    def rotate(positions, degrees, center):
        angle = np.deg2rad(degrees)
        Q = np.array([[np.cos(angle), -np.sin(angle)],
                      [np.sin(angle), np.cos(angle)]])
        Q[np.abs(Q) < 1e-15] = 0
        center = np.asarray(center)[:, None]
        return center + Q @ (positions - center)


    def spectrum(points, frequencies=None, gamma=None):
        from forward import forward_pass
        physical=dict(PHYSICAL)
        if gamma is not None:physical['gamma']=float(gamma)
        result=forward_pass(points,FREQUENCIES if frequencies is None else frequencies,**physical)
        return np.asarray([item.first_eels for item in result.frequency_results])


    def on_grid(points):
        """Box, grid intersections, and one electron per site."""
        return (np.isfinite(points).all() and np.all(points >= -1e-12)
                and np.all(points <= BOX[:, None]+1e-12)
                and np.allclose(points/SPACING, np.rint(points/SPACING), rtol=0, atol=1e-9)
                and len(np.unique(np.rint(points/SPACING).T, axis=0)) == points.shape[1])


    def plot_config_spectra(configurations, *, reference, pairs_per_row=1,
                            electron_index=None, title='Configurations and corresponding spectra'):
        """Each configuration sits beside its spectrum; return the spectra for inspection.

        All spectrum panels in a figure use the same scale. The dashed curve is
        always the unmodified reference, and every displayed RMSE uses its full
        frequency grid. Invalid grid moves raise before reaching this function.
        """
        if not configurations:
            raise ValueError('At least one configuration is required.')
        spectra = {name: spectrum(positions) for name, positions in configurations.items()}
        reference_spectrum = next((spectra[name] for name, positions in configurations.items()
                                   if np.array_equal(positions, reference)), None)
        if reference_spectrum is None:
            reference_spectrum = spectrum(reference)
        box = BOX
        positions = np.concatenate([reference, *configurations.values()], axis=1)
        lower = np.minimum(positions.min(axis=1), 0) - 0.04
        upper = np.maximum(positions.max(axis=1), box) + 0.04
        low = min(float(values.min()) for values in [reference_spectrum, *spectra.values()])
        high = max(float(values.max()) for values in [reference_spectrum, *spectra.values()])
        padding = max(high-low, abs(high), 1e-12) * 0.08
        rows = math.ceil(len(configurations) / pairs_per_row)
        fig, axes = plt.subplots(rows, 2*pairs_per_row, squeeze=False, constrained_layout=True,
                                 figsize=(11*pairs_per_row, 3.2*rows),
                                 gridspec_kw={'width_ratios': [1, 1.7]*pairs_per_row})
        colors = plt.get_cmap('tab10').colors
        for index, (name, points) in enumerate(configurations.items()):
            row, pair = divmod(index, pairs_per_row)
            config_ax, spectrum_ax = axes[row, 2*pair:2*pair+2]
            color = colors[index % len(colors)]
            config_ax.add_patch(Rectangle((0, 0), *box, fill=False, color='gray', linestyle='--'))
            config_ax.scatter(*points, s=45, color=color, edgecolors='black', linewidths=0.4)
            if electron_index is None:
                for i, point in enumerate(points.T):
                    config_ax.annotate(str(i), point, xytext=(4, 4), textcoords='offset points', fontsize=8)
            else:
                start, end = reference[:, electron_index], points[:, electron_index]
                config_ax.scatter(*start, s=100, facecolors='none', edgecolors='black', label='Original site')
                config_ax.scatter(*end, s=65, color='red', zorder=4)
                if not np.array_equal(start, end):
                    config_ax.annotate('', xy=end, xytext=start,
                                       arrowprops={'arrowstyle': '->', 'color': 'red', 'lw': 1.5})
            feasible = on_grid(points)
            config_ax.set(title=f'{name}\nGrid feasible: {feasible}', xlabel='x', ylabel='y',
                          xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
            config_ax.set_aspect('equal')
            values = spectra[name]
            if not np.array_equal(points, reference):
                spectrum_ax.plot(FREQUENCIES, reference_spectrum, '--', color='gray',
                                 linewidth=1.2, label='Original reference')
            spectrum_ax.plot(FREQUENCIES, values, color=color, linewidth=1.6, label='This config')
            rmse = np.sqrt(np.mean((values-reference_spectrum)**2))
            spectrum_ax.set(title=f'Spectrum | RMSE vs original = {rmse:.3e}', xlabel='ω', ylabel='FirstEELS',
                            ylim=(min(0, low-padding), high+padding))
            spectrum_ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
            spectrum_ax.legend(fontsize=8)
            config_ax.grid(alpha=0.2)
            spectrum_ax.grid(alpha=0.2)
        for index in range(len(configurations), rows*pairs_per_row):
            row, pair = divmod(index, pairs_per_row)
            for ax in axes[row, 2*pair:2*pair+2]:
                ax.set_visible(False)
        fig.suptitle(title + ' (common spectrum scale)', fontsize=13)
        display(fig)
        plt.close(fig)
        return spectra


    # Study 1: a purely random grid configuration, its rigid copies, and a fresh draw.
    original = random_config(SEED, N_POINTS)
    independent = random_config(SEED + 1, N_POINTS)
    reflected = original.copy()
    reflected[0] = BOX[0] - reflected[0]
    variants = {'Original random config': original,
                'Rotate 90°': rotate(original, 90, BOX/2),
                'Rotate 45°': rotate(original, 45, BOX/2),
                'Reflect vertical': reflected,
                'Independent random config': independent}
    spectra = plot_config_spectra(variants, reference=original,
                                 title='Study 1: uniform random grid configurations')
    print(f'Seed {SEED}: {N_POINTS} sites sampled uniformly without replacement.')
    print('The independent random configuration is a fresh draw, not a distance-preserving partner.')
    print('Rotations are exact, without clipping or grid snapping.')
    # Study 3: verify resolution and inspect damping for the SAME random configuration.
    from scipy.signal import find_peaks


    def detected_peaks(values, frequencies):
        step = frequencies[1] - frequencies[0]
        indices, _ = find_peaks(values, prominence=PEAK_PROMINENCE_FRACTION * values.max(),
                                distance=max(1, math.ceil(MIN_PEAK_SEPARATION / step)))
        return indices


    coarse = spectra['Original random config']
    coarse_peaks = detected_peaks(coarse, FREQUENCIES)
    base_gamma = PHYSICAL['gamma']
    if base_gamma <= 0:
        raise ValueError('Use positive gamma for the resolution/broadening comparison.')
    previous_frequencies, previous_values, previous_peaks = FREQUENCIES, coarse, coarse_peaks
    converged = False
    for refinement in range(1, MAX_REFINEMENTS + 1):
        fine_frequencies = np.linspace(FREQUENCIES[0], FREQUENCIES[-1], 2*len(previous_frequencies)-1)
        fine = spectrum(original, frequencies=fine_frequencies)
        fine_peaks = detected_peaks(fine, fine_frequencies)
        location_change = height_change = float('inf')
        if len(fine_peaks) == len(previous_peaks) and len(fine_peaks):
            location_change = np.max(np.abs(fine_frequencies[fine_peaks]-previous_frequencies[previous_peaks]))
            height_change = np.max(np.abs(fine[fine_peaks]-previous_values[previous_peaks])/fine[fine_peaks])
        converged = location_change < base_gamma/10 and height_change < PEAK_HEIGHT_RTOL
        print(f'Refinement {refinement}: {len(fine_frequencies)} frequencies, {len(fine_peaks)} peaks, '
              f'location change {location_change:.3g}, height change {height_change:.2%}')
        if converged:
            break
        previous_frequencies, previous_values, previous_peaks = fine_frequencies, fine, fine_peaks
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), constrained_layout=True)
    axes[0].plot(FREQUENCIES, coarse, color='gray', alpha=0.6, label='Original grid')
    axes[0].plot(fine_frequencies, fine, color='black', linewidth=1, label='Refined grid')
    axes[0].scatter(fine_frequencies[fine_peaks], fine[fine_peaks], color='red', s=18, label='Detected peaks')
    axes[0].set_title(f'Resolution check: {len(coarse_peaks)} → {len(fine_peaks)} peaks')
    axes[0].legend()
    for gamma in (base_gamma, 3*base_gamma, 10*base_gamma):
        values = coarse if gamma == base_gamma else spectrum(original, gamma=gamma)
        axes[1].plot(FREQUENCIES, values, linewidth=1, label=f'gamma={gamma:g}')
    axes[1].set_title('Same geometry; different physical broadening')
    axes[1].legend()
    for ax in axes:
        ax.set(xlabel='ω', ylabel='FirstEELS')
        ax.grid(alpha=0.2)
    display(fig)
    plt.close(fig)
    print(f'Peaks: {len(coarse_peaks)} initially; {len(fine_peaks)} on the final refined grid.')
    print('Refined peak frequencies:', np.round(fine_frequencies[fine_peaks], 4))
    print('Resolution criteria met:', converged)
    print('Peak-location tolerance:', base_gamma/10, '; relative peak-height tolerance:', PEAK_HEIGHT_RTOL)
    if not converged:
        print('Increase MAX_REFINEMENTS or the initial frequency count before trusting peak heights.')
