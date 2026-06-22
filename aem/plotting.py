"""
AEM-LAB plotting — independent Plotter classes for flow net visualization.

Solver classes do NOT import this module. Plotters accept solver/subdomain
objects and call their public field-evaluation methods (duck typing).

The actual plot rendering logic lives in each solver's .plot() method;
Plotters provide a clean, importable API that delegates to them.
This avoids duplicating ~700 lines of plot code while keeping the
dependency direction clean (solver → plotting is NOT required).

ponytail: plot logic stays with solvers for now; extract fully when
plotting complexity (styling, interactivity) warrants it.
"""

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Shared utilities (consolidated from 3 duplicate copies)
# ============================================================

def _round_to_nice(x_val, round_down=False):
    """
    Round a value to a "nice" number for contour level spacing.

    Uses the series [1, 1.5, 2, 2.5, 5, 10] × 10^exp.
    Previously duplicated in UnifiedAEMSolver, Subdomain, and
    MultiSubdomainSolver plot methods.
    """
    if x_val == 0:
        return 0.0
    sign = np.sign(x_val)
    x_abs = abs(x_val)
    exp = np.floor(np.log10(x_abs))
    mantissa = x_abs / 10**exp
    nice_values = np.array([1, 1.5, 2, 2.5, 5, 10])
    if round_down:
        filtered = nice_values[nice_values <= mantissa]
        nice = filtered[-1] if len(filtered) > 0 else nice_values[0]
    else:
        filtered = nice_values[nice_values >= mantissa]
        nice = filtered[0] if len(filtered) > 0 else nice_values[-1]
    return float(sign * nice * 10**exp)


def _compute_contour_levels(values, num_levels=21, step=None, percentile=(2, 98)):
    """Compute nice contour levels from a flat array of field values."""
    valid = values[np.isfinite(values)]
    if len(valid) == 0:
        return None, None, (0, 1)
    p_lo, p_hi = percentile
    p2, p98 = np.percentile(valid, [p_lo, p_hi])
    d_raw = (p98 - p2) / max(num_levels - 1, 1)
    d_nice = _round_to_nice(d_raw, round_down=False)
    spacing = step if step is not None else d_nice
    if spacing == 0:
        spacing = max(d_nice, 1e-10)
    vmin = np.floor(p2 / spacing) * spacing
    vmax = np.ceil(p98 / spacing) * spacing
    if vmax <= vmin:
        vmax = vmin + spacing
    levels = np.arange(vmin, vmax + spacing / 2, spacing)
    return levels, spacing, (vmin, vmax)


# ============================================================
# Plotter classes
# ============================================================

class UnifiedAEMPlotter:
    """
    Plot wrapper for UnifiedAEMSolver.

    Delegates to solver.plot() — the plot rendering logic lives on the
    solver. This class provides a clean, importable entry point without
    making solvers.py depend on plotting.py.

    Usage:
        plotter = UnifiedAEMPlotter(solver)
        plotter.plot(plottype=0, show=True)
    """

    def __init__(self, solver):
        self.solver = solver

    def plot(self, **kwargs):
        """Plot the solver's flow net. All kwargs forwarded to solver.plot()."""
        return self.solver.plot(**kwargs)

    def plot_convergence(self, history):
        """Plot convergence history."""
        return self.solver.plot_convergence(history)


class SubdomainPlotter:
    """
    Plot wrapper for a single Subdomain.

    Delegates to subdomain.plot().
    """

    def __init__(self, subdomain):
        self.sd = subdomain

    def plot(self, **kwargs):
        """Plot this subdomain. All kwargs forwarded to subdomain.plot()."""
        return self.sd.plot(**kwargs)


class MultiSubdomainPlotter:
    """
    Plot wrapper for MultiSubdomainSolver.

    Coordinates per-subdomain plots with global contour levels.
    Delegates to coordinator.plot().
    """

    def __init__(self, coordinator):
        self.coord = coordinator

    def plot(self, **kwargs):
        """Plot all subdomains. All kwargs forwarded to coordinator.plot()."""
        return self.coord.plot(**kwargs)
