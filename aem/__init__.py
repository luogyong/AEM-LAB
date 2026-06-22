"""
AEM-LAB: Analytic Element Method Laboratory for groundwater flow simulation.

Based on Strack (2003), Bandilla et al. (2007), and Fitts (2010).

Quick start:
    from aem import UnifiedAEMSolver
    s = UnifiedAEMSolver(uniform_flow_Q0=0.1)
    s.add_elliptic_lake(0+0j, 150, 100, 0.3, head=10, order=10)
    s.set_reference_head(10)
    s.solve()
    s.plot(plottype=0)
"""

# ── Matplotlib runtime configuration ─────────────────
import warnings
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'sans-serif']

# ── Geometry ────────────────────────────────────────
from aem.geometry import JoukowskiMapping, AnisotropyTransform

# ── Elements ────────────────────────────────────────
from aem.elements.area import (
    CircularLake, EllipticLake, ImpermeableEllipse,
    EllipticalInhomogeneity, EllipticalPond,
    PolygonAreaSink, MultiQuadricAreaSink,
)
from aem.elements.line import (
    LineSink, LineSinkString, LineDipole, LineDoublet,
    LineDipoleString, LineDoubletString,
    I_j, dI_j_dZ,
)
from aem.elements.point import (
    Well, HeadSpecifiedWell, AnisotropicWell, AnisotropicHeadWell,
)

# ── Solvers ─────────────────────────────────────────
from aem.solvers import (
    UnifiedAEMSolver, Subdomain, MultiSubdomainSolver, MultiLayerSolver,
)

# ── Plotting ────────────────────────────────────────
from aem.plotting import (
    UnifiedAEMPlotter, SubdomainPlotter, MultiSubdomainPlotter,
)

__version__ = "0.1.0"
