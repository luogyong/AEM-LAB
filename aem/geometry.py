"""
Geometry and coordinate mapping utilities for AEM-LAB.

JoukowskiMapping — ellipse ↔ unit circle conformal mapping (Strack §8.21)
AnisotropyTransform — anisotropic → equivalent isotropic (Fitts 2010 §2)
_check_* — geometry intersection detection for area elements
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import Normalize
from scipy.linalg import lstsq
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'sans-serif'] 


# ============================================================
# Part 1: Joukowski 保形映射 — 椭圆 ⇔ 单位圆
# ============================================================
class JoukowskiMapping:
    """
    椭圆外部 → 单位圆外部的 Joukowski 保形映射。

        z_local / R = χ + m / χ

    z_local = (z - z_c) e^{-iφ}     R = (a + b) / 2
    m = (a - b) / (a + b)           ν = √m

    椭圆边界 |χ| = 1 对应 z(θ) = z_c + e^{iφ} (a cos θ + i b sin θ)
    """

    def __init__(self, z_c, a, b, phi=0.0):
        """
        Parameters
        ----------
        z_c : complex — 椭圆中心
        a   : float   — 半长轴 (major semi-axis)
        b   : float   — 半短轴 (minor semi-axis)
        phi : float   — 长轴与 x 轴夹角 (radians)
        """
        self.z_c = complex(z_c)
        self.a = float(a)
        self.b = float(b)
        self.phi = float(phi)
        self.R = (a + b) / 2
        self.m = (a - b) / (a + b)          # 模数 0 ≤ m < 1
        self.nu = np.sqrt(self.m)            # 焦点段 χ-半径
        self.c = np.sqrt(a**2 - b**2)        # 半焦距
        self.rot = np.exp(1j * phi)          # e^{iφ}
        self.rot_inv = np.exp(-1j * phi)     # e^{-iφ}

    def z_to_chi(self, z):
        """
        z → χ 映射。选取 |χ| ≥ 1 的分支（椭圆外部）。
        对于椭圆内部点，返回分支中模较大者。
        """
        z = np.asarray(z, dtype=complex)
        z_local = (z - self.z_c) * self.rot_inv
        zeta = z_local / self.c
        chi = self.nu * (zeta + np.sqrt(zeta+1) * np.sqrt(zeta-1))
        # disc = zeta**2 - 4 * self.m
        # sqrt_disc = np.sqrt(disc)

        # chi1 = (zeta + sqrt_disc) / 2
        # chi2 = (zeta - sqrt_disc) / 2

        # mask = np.abs(chi1) >= np.abs(chi2)
        # chi = np.where(mask, chi1, chi2)

        return chi.item() if chi.ndim == 0 else chi

    def chi_to_z(self, chi):
        """χ → z 逆映射。"""
        chi = np.asarray(chi, dtype=complex)
        z_local = 0.5 * (chi/self.nu + self.nu / chi)

        return self.z_c + z_local * self.c * self.rot

    def boundary_points(self, n_pts=60):
        """
        椭圆边界控制点（在 χ-平面等间距分布）。

        Returns
        -------
        z_bnd : ndarray — 物理平面边界点坐标
        theta : ndarray — χ = e^{iθ} 的 θ 值
        """
        theta = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        chi_bnd = np.exp(1j * theta)
        z_bnd = self.chi_to_z(chi_bnd)
        return z_bnd, theta

    def is_outside(self, z, tol=1e-12):
        """判断点 z 是否在椭圆外部 (|χ| ≥ 1 - tol)。"""
        chi = self.z_to_chi(z)
        return np.abs(chi) >= 1 - tol


# ============================================================
# Part 1b: 各向异性坐标变换 (Fitts 2010, Sec 2)
# ============================================================

class AnisotropyTransform:
    """
    各向异性子域的坐标变换 (Fitts 2010, Eq 1-2)。

    将物理平面 z = x + iy 变换为等效各向同性平面 z_hat，
    使得各向异性 Laplace 方程 div(K·grad(h)) = 0 变为
    各向同性 Laplace 方程 ∇²h = 0。

    变换步骤:
        z_rot  = z * e^{-i*beta}           (旋转到主轴方向)
        z_hat  = Re(z_rot) + i * Im(z_rot) * sqrt(K1/K2)  (拉伸次轴)

    等效各向同性渗透系数: K_hat = sqrt(K1 * K2)

    Parameters
    ----------
    K1 : float — 主轴渗透系数 (major principal conductivity)
    K2 : float — 次轴渗透系数 (minor principal conductivity)
    beta : float — 主轴方向角 (从 x 轴到 K1 方向，弧度)
    """

    def __init__(self, K1=1.0, K2=1.0, beta=0.0):
        self.K1 = float(K1)
        self.K2 = float(K2)
        self.beta = float(beta)
        self.K_hat = np.sqrt(K1 * K2)
        self.ratio = np.sqrt(K1 / K2)   # 拉伸比
        self.rot = np.exp(-1j * beta)    # e^{-i*beta}
        self.rot_inv = np.exp(1j * beta) # e^{i*beta}

    def z_to_hat(self, z):
        """物理 z → 等效各向同性 z_hat (Fitts Eq 1-2)。"""
        z = np.asarray(z, dtype=complex)
        w = z * self.rot
        z_hat = w.real + 1j * w.imag * self.ratio
        return z_hat.item() if z_hat.ndim == 0 else z_hat

    def hat_to_z(self, z_hat):
        """等效各向同性 z_hat → 物理 z (逆变换)。"""
        z_hat = np.asarray(z_hat, dtype=complex)
        w = z_hat.real + 1j * z_hat.imag / self.ratio
        z = w * self.rot_inv
        return z.item() if z.ndim == 0 else z

    def is_isotropic(self):
        """是否各向同性 (K1 ≈ K2)。"""
        return abs(self.K1 - self.K2) < 1e-14


# ============================================================
# Part 1c: 面积元几何相交检测
# ============================================================

def _check_circle_circle(z1, r1, z2, r2, clearance=1e-8):
    """两圆是否相交（含重叠余量）。"""
    return np.abs(z1 - z2) < r1 + r2 - clearance


def _check_point_ellipse(z, ell_map):
    """点是否在椭圆内部（|χ| < 1）。"""
    return not ell_map.is_outside(np.atleast_1d(z))


def _check_circle_ellipse(z_c, r, ell_map, n_pts=180, clearance=1e-8):
    """
    圆与椭圆相交检测。

    三步法：
      1) 圆心在椭圆内 → 相交
      2) 椭圆中心在圆内 → 相交
      3) 椭圆边界点距圆心 < r → 相交
    """
    # 圆心在椭圆内？
    if _check_point_ellipse(z_c, ell_map):
        return True

    # 椭圆中心在圆内？
    if np.abs(ell_map.z_c - z_c) < r - clearance:
        return True

    # 边界采样
    z_bnd, _ = ell_map.boundary_points(n_pts)
    if np.any(np.abs(z_bnd - z_c) < r - clearance):
        return True

    return False


def _check_ellipse_ellipse(map1, map2, n_pts=180):
    """
    两椭圆相交检测。

    四步法：
      1) 椭圆1中心在椭圆2内 → 相交
      2) 椭圆2中心在椭圆1内 → 相交
      3) 椭圆1边界有落入椭圆2内部 → 相交
      4) 椭圆2边界有落入椭圆1内部 → 相交
    """
    # 中心包含
    if _check_point_ellipse(map2.z_c, map1):
        return True
    if _check_point_ellipse(map1.z_c, map2):
        return True

    # 边界穿越
    bnd1, _ = map1.boundary_points(n_pts)
    if np.any(~map2.is_outside(bnd1)):
        return True

    bnd2, _ = map2.boundary_points(n_pts)
    if np.any(~map1.is_outside(bnd2)):
        return True

    return False


def _check_point_in_polygon(z, vertices):
    """射线法判断点 z 是否在多边形内（顶点为复数列表）。"""
    x, y = z.real, z.imag
    n = len(vertices)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = vertices[i].real, vertices[i].imag
        xj, yj = vertices[j].real, vertices[j].imag
        if ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi):
            inside = not inside
        j = i
    return inside


def _segments_cross(p1, p2, p3, p4):
    """两线段 p1p2 与 p3p4 是否相交（含端点接触视为相交）。"""
    def cross(a, b, c):
        return ((b.real - a.real) * (c.imag - a.imag)
                - (b.imag - a.imag) * (c.real - a.real))
    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
       ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    return False


def _check_circle_polygon(z_c, r, vertices, n_pts=180, clearance=1e-8):
    """圆与多边形相交检测。"""
    # 圆心在多边形内？
    if _check_point_in_polygon(z_c, vertices):
        return True
    # 多边形任一顶点在圆内？
    for v in vertices:
        if np.abs(v - z_c) < r - clearance:
            return True
    # 多边形边到圆心的最近距离 < r？(采样圆周点是否在多边形内同样可以)
    theta = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    bnd = z_c + r * np.exp(1j * theta)
    for zb in bnd:
        if _check_point_in_polygon(zb, vertices):
            return True
    return False


def _check_ellipse_polygon(ell_map, vertices, n_pts=180):
    """椭圆与多边形相交检测。"""
    # 椭圆中心在多边形内？
    if _check_point_in_polygon(ell_map.z_c, vertices):
        return True
    # 多边形任一顶点在椭圆内？
    for v in vertices:
        if _check_point_ellipse(v, ell_map):
            return True
    # 椭圆边界采样点是否落入多边形？
    bnd, _ = ell_map.boundary_points(n_pts)
    for zb in bnd:
        if _check_point_in_polygon(zb, vertices):
            return True
    return False


def _check_polygon_polygon(verts_a, verts_b):
    """两多边形相交检测：顶点包含 + 边-边相交。"""
    # A 任一顶点在 B 内？
    for v in verts_a:
        if _check_point_in_polygon(v, verts_b):
            return True
    # B 任一顶点在 A 内？
    for v in verts_b:
        if _check_point_in_polygon(v, verts_a):
            return True
    # 边-边相交
    na, nb = len(verts_a), len(verts_b)
    for i in range(na):
        a1, a2 = verts_a[i], verts_a[(i + 1) % na]
        for j in range(nb):
            b1, b2 = verts_b[j], verts_b[(j + 1) % nb]
            if _segments_cross(a1, a2, b1, b2):
                return True
    return False
