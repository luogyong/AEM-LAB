# AEM-LAB

Analytic Element Method laboratory for groundwater flow simulation.

Based on Strack (2003), Bandilla et al. (2007), and Fitts (2010).

## Install

```bash
pip install -e .
```

## Quick Start

```python
from aem import UnifiedAEMSolver

s = UnifiedAEMSolver(uniform_flow_Q0=0.1)
s.add_elliptic_lake(0+0j, 150, 100, 0.3, head=10, order=10)
s.set_reference_head(10)
s.solve()
s.plot(plottype=0)
```

## CLI

```bash
# Run examples
python cli.py 0a         # Single circular lake
python cli.py 0k         # Line doublet (all wall modes)
python cli.py 6          # Multi-domain isotropic
python cli.py all -p 0   # Run all, plot type 0
```

## Examples

All examples are runnable via `python cli.py <key>` and save output to `examples/results/`.

### 1. Area Elements — Lakes, inhomogeneities, ponds

| Key | Description | Flow Net |
|-----|-------------|----------|
| `0a` | **Single circular lake** in uniform flow — the simplest AEM element (§8.16) | ![0a](examples/results/0a_circular_lake.png) |
| `0b` | **Single elliptic lake** — Joukowski conformal mapping (§8.21) | ![0b](examples/results/0b_elliptic_lake.png) |
| `0c` | **Five circular lakes** — multi-element interaction (§8.16) | ![0c](examples/results/0c_five_circular_lakes.png) |
| `1` | **Three elliptic lakes** — multi-ellipse system (§8.21) | ![1](examples/results/1_three_elliptic_lakes.png) |
| `5` | **Ten elliptic lakes** — large random system (Fig. 8.37) | ![5](examples/results/5_ten_elliptic_lakes.png) |
| `0f` | **Elliptical pond** — prescribed infiltration, no unknown coefficients (§8.22) | ![0f](examples/results/0f_elliptical_pond.png) |
| `0j` | **Polygon area-sink** — arbitrary-shape recharge zone (§8.26) | ![0j](examples/results/0j_polygon_area_sink.png) |
| `0d` | **Single elliptical inhomogeneity** — conductivity jump k_in/k_out=10 (§8.21.4) | ![0d](examples/results/0d_single_inhomogeneity.png) |
| `3` | **Three inhomogeneities** — k_in/k_out = 100, 0.01, 5 | ![3](examples/results/3_three_inhomogeneities.png) |
| `2` | **Impermeable ellipses** — flow deflection around barriers (§8.21.2) | ![2](examples/results/2_impermeable_ellipses.png) |
| `0l` | **Flux-specified lakes** — self-consistency: solve for head → use Q → verify h matches. Mixed head+flux, Q=0 equipotential. | ![0l](examples/results/0l-A_self_consistent.png) |
| `0m` | **Lake→Dipole limit** — as b→0, EllipticLake (Q=0) ≈ LineDipole equipotential | ![0m](examples/results/0m_lake_vs_dipole.png) |

### 2. Point Elements — Wells

| Key | Description | Flow Net |
|-----|-------------|----------|
| `0e` | **Head-specified wells** — wellbore head given, Q solved by the linear system | ![0e](examples/results/0e_head_wells.png) |

### 3. Line Elements — Sinks, dipoles, doublets

| Key | Description | Flow Net |
|-----|-------------|----------|
| `0g` | **Line-sink: four modes** — strength / head / resistance / partial penetration (§8.23) | ![0g](examples/results/0g_line_sink_modes.png) |
| `0h` | **Line-sink string** — meandering river with head + resistance segments | ![0h](examples/results/0h_line_sink_string.png) |
| `0i` | **Line-dipole string** — equipotential fracture, μ-continuous nodes (§8.24–8.25) | ![0i](examples/results/0i_line_dipole_string.png) |
| `0k` | **Line-doublet** — impermeable wall, permeable wall, inhomogeneity, and specified-head L-shape (high-order vs low-order comparison) | ![0k](examples/results/0k-B_impermeable_rect.png) |

### 4. Multi-Domain & Multi-Layer — Fitts (2010) subdomains

| Key | Description | Flow Net |
|-----|-------------|----------|
| `6` | **Two-domain isotropic** — Subdomain vs single-domain overlay, RMSE=0.078 | ![6](examples/results/6_isotropic_overlay.png) |
| `6a` | **Two-domain anisotropic** — K1=10·K2, β=30° (left) vs isotropic (right) | ![6a](examples/results/6a_anisotropic_overlay.png) |
| `7` | **Two-layer RBF leakage** — spatially-variable inter-layer leakage via multi-quadric area sinks | ![7](examples/results/7_top_layer_leakage.png) |

### 5. High-Order LineSink — Accuracy validation

| Key | Description | Flow Net |
|-----|-------------|----------|
| `8` | **High-order LineSink** — RMSE drops from 10⁻¹ (order 4) to 10⁻³ (order 16). Pure head, uniform flow, and well+flow scenarios. | ![8](examples/results/8_high_order_linesink.png) |

### 6. All-in-One — Kitchen sink

| Key | Description | Flow Net |
|-----|-------------|----------|
| `4` | **Mixed all types** — 2 elliptic lakes + circular lake + impermeable ellipse + inhomogeneity + pond + area-sink + 2 wells + head-well + line-sink string + line-doublet wall + velocity quiver + streamlines | ![4](examples/results/4_mixed_all_types.png) |

## References

- Strack, O. D. L. (2003). Theory and applications of the Analytic Element Method. *Reviews of Geophysics*, 41(2).
- Strack, O. D. L. (2017). *Analytical Groundwater Mechanics*. Cambridge University Press.
- Bandilla, K. W., et al. (2007). A new iterative method for solving groundwater flow equations with the analytic element method. *Ground Water*, 45(6).
- Fitts, C. R. (2010). Modeling aquifer systems with analytic elements and subdomains. *Water Resources Research*, 46(7).
