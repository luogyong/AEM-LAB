"""Area elements for AEM-LAB: lakes, impermeable boundaries, inhomogeneities, ponds, area sinks."""

import numpy as np
from scipy.linalg import lstsq
from aem.geometry import JoukowskiMapping

# ============================================================
# Part 2: 圆形湖泊 (§8.16) — 兼容原程序
# ============================================================
class CircularLake:
    """
    圆形湖泊解析元素 (§8.16.1)。

    支持两种边界条件模式：
      - bc_type='head'（默认）：定水头，Q 未知，由求解器求解
      - bc_type='flux'         ：定流量，水头未知，收敛后计算
    """

    def __init__(self, x, y, radius, head=None, Q=None, order=10, n_ctrl=None):
        """
        Parameters
        ----------
        x, y : float — 圆心坐标
        radius : float — 半径
        head : float or None — 定水头模式下的目标水头（与 Q 互斥）
        Q : float or None — 定流量模式下的给定流量（与 head 互斥）
        order : int — 级数截断阶数
        n_ctrl : int or None — 边界控制点数
        """
        if head is not None and Q is None:
            self.bc_type = 'head'
            self.head = float(head)
            self.Q = 0.0            # 待求解
        elif Q is not None and head is None:
            self.bc_type = 'flux'
            self.Q = float(Q)
            self.head = None        # 待收敛后计算
        else:
            raise ValueError(
                "CircularLake: 必须且仅指定 head 或 Q 之一。"
                f" 当前 head={head}, Q={Q}")

        self.z0 = complex(x, y)
        self.R = radius
        self.N = order
        self.n_ctrl = n_ctrl or 3 * order
        self.alpha = np.zeros(order, dtype=complex)
        self.theta_ctrl = np.linspace(0, 2 * np.pi, self.n_ctrl, endpoint=False)
        self.z_ctrl = self.z0 + self.R * np.exp(1j * self.theta_ctrl)

    def Z(self, z):
        return (z - self.z0) / self.R

    def omega_outside(self, z, z_ref):
        Zm = self.Z(z)
        series = np.zeros_like(z, dtype=complex)
        for n in range(1, self.N + 1):
            series += self.alpha[n - 1] * Zm ** (-n)
        log_term = (self.Q / (2 * np.pi)) * np.log(
            (z - self.z0) / (z_ref - self.z0))
        return series + log_term

    def update_coefficients(self, a_mn):
        self.alpha = -np.conj(a_mn[:self.N])


# ============================================================
# Part 3: 椭圆湖 (§8.21 基本情形)
# ============================================================
class EllipticLake:
    """
    椭圆湖解析元素。

    复势 (|χ| ≥ 1)：
        Ω_m(χ) = Σ_{j=1}^{N} α_j χ^{-j} + Q_m/(2π) ln(χ / χ_0)

    边界条件：ℜΩ = Φ_m = const （等势面）
    系数关系：α_j = -conj(a_j)  (§8.414)

    支持两种边界条件模式：
      - bc_type='head'（默认）：定水头，Q 未知，由求解器求解
      - bc_type='flux'         ：定流量，水头未知，收敛后计算
    """

    def __init__(self, z_c, a, b, phi, head=None, Q=None, order=10, n_ctrl=None):
        """
        Parameters
        ----------
        z_c : complex — 椭圆中心
        a, b : float — 半长轴 / 半短轴
        phi : float — 长轴与 x 轴夹角 (radians)
        head : float or None — 定水头模式下的目标水头（与 Q 互斥）
        Q : float or None — 定流量模式下的给定流量（与 head 互斥）
        order : int — 级数截断阶数
        n_ctrl : int or None — 边界控制点数
        """
        if head is not None and Q is None:
            self.bc_type = 'head'
            self.head = float(head)
            self.Q = 0.0            # 待求解
        elif Q is not None and head is None:
            self.bc_type = 'flux'
            self.Q = float(Q)
            self.head = None        # 待收敛后计算
        else:
            raise ValueError(
                "EllipticLake: 必须且仅指定 head 或 Q 之一。"
                f" 当前 head={head}, Q={Q}")

        self.map = JoukowskiMapping(z_c, a, b, phi)
        self.N = order
        self.n_ctrl = n_ctrl or max(3 * order, 60)
        self.alpha = np.zeros(order, dtype=complex)
        self.z_ctrl, self.theta_ctrl = self.map.boundary_points(self.n_ctrl)

    def chi(self, z):
        return self.map.z_to_chi(z)

    def omega_outside(self, z, z_ref):
        chi_m = self.map.z_to_chi(z)
        chi_0 = self.map.z_to_chi(z_ref)

        series = np.zeros_like(z, dtype=complex)
        for j in range(1, self.N + 1):
            series += self.alpha[j - 1] * chi_m ** (-j)

        log_term = (self.Q / (2 * np.pi)) * np.log(chi_m / chi_0)
        return series + log_term

    def update_coefficients(self, a_mn):
        self.alpha = -np.conj(a_mn[:self.N])


# ============================================================
# Part 4: 不透水椭圆 (§8.21.3 / ch8.21 §3)
# ============================================================
class ImpermeableEllipse:
    """
    不透水椭圆解析元素。

    复势 (|χ| ≥ 1, 无力源项)：
        Ω_m(χ) = Σ_{j=1}^{N} α_j χ^{-j}

    边界条件：ℑΩ = const （流函数常数）
    系数关系：α_j = -conj(a_j)  (§8.421)
    其中 a_j 由虚部 Cauchy 积分求得 (§8.420)：
        a_j = (i/π) ∫_0^{2π} e^{-ijθ} ℑ[Ω_{≠m}] dθ
    """

    def __init__(self, z_c, a, b, phi, order=10, n_ctrl=None):
        self.map = JoukowskiMapping(z_c, a, b, phi)
        self.N = order
        self.n_ctrl = n_ctrl or max(3 * order, 60)
        self.alpha = np.zeros(order, dtype=complex)
        self.z_ctrl, self.theta_ctrl = self.map.boundary_points(self.n_ctrl)

    def chi(self, z):
        return self.map.z_to_chi(z)

    def omega_outside(self, z, z_ref):
        chi_m = self.map.z_to_chi(z)
        series = np.zeros_like(z, dtype=complex)
        for j in range(1, self.N + 1):
            series += self.alpha[j - 1] * chi_m ** (-j)
        return series

    def update_coefficients(self, a_mn):
        self.alpha = -np.conj(a_mn[:self.N])


# ============================================================
# Part 5: 椭圆不均匀体 (§8.21.4 / ch8.21 §4)
# ============================================================
class EllipticalInhomogeneity:
    """
    椭圆形导水率不均匀体。

    内部 (|χ| < 1) — Laurent 级数 (§8.426)：
        Ω_in = α_0 + Σ_{m=1}^{N} α_m (χ^m + ν^{2m} χ^{-m})

    外部 (|χ| ≥ 1) — 渐近级数 (§8.431)：
        Ω_out = Σ_{m=1}^{N} (α_m ν^{2m} - conj(α_m)) χ^{-m}

    导水率比：μ = (k_in - k_out) / k_out  (§8.434)
    系数由 (§8.436, §8.437) 联合确定。
    """

    def __init__(self, z_c, a, b, phi, k_in, k_out, order=10, n_ctrl=None):
        self.map = JoukowskiMapping(z_c, a, b, phi)
        self.k_in = k_in
        self.k_out = k_out
        self.mu = (k_in - k_out) / k_out
        self.nu = self.map.nu
        self.N = order
        self.n_ctrl = n_ctrl or max(3 * order, 60)

        # α_0 + α_m (m=1..N)
        self.alpha_0 = 0.0 + 0.0j
        self.alpha = np.zeros(order, dtype=complex)

        self.z_ctrl, self.theta_ctrl = self.map.boundary_points(self.n_ctrl)

    def chi(self, z):
        return self.map.z_to_chi(z)

    def omega(self, z, z_ref=None):
        """自动选择内外复势。"""
        z = np.asarray(z, dtype=complex)
        chi = self.map.z_to_chi(z)
        chi_mag = np.abs(chi)

        omega = np.zeros_like(z, dtype=complex)

        # 外部 (|χ| ≥ 1)
        mask_out = chi_mag >= 1 - 1e-12
        if np.any(mask_out):
            chi_out = np.where(mask_out, chi, 1.0 + 0j)
            omega_out = np.zeros_like(chi_out, dtype=complex)
            for m in range(1, self.N + 1):
                nu_2m = self.nu ** (2 * m)
                beta_m = self.alpha[m - 1] * nu_2m - np.conj(self.alpha[m - 1])
                omega_out += beta_m * chi_out ** (-m)
            omega = np.where(mask_out, omega_out, omega)

        # 内部 (|χ| < 1)
        mask_in = ~mask_out
        if np.any(mask_in):
            chi_in = np.where(mask_in, chi, 0.5 + 0j)
            # 数值稳定：|χ| < ν 时改用 ν²/χ̄
            chi_alt = self.nu**2 / np.conj(chi_in)
            use_alt = np.abs(chi_in) < self.nu
            chi_eval = np.where(use_alt, chi_alt, chi_in)

            omega_in = np.full_like(chi_eval, self.alpha_0, dtype=complex)
            for m in range(1, self.N + 1):
                nu_2m = self.nu ** (2 * m)
                omega_in += self.alpha[m - 1] * (
                    chi_eval ** m + nu_2m * chi_eval ** (-m))
            omega = np.where(mask_in, omega_in, omega)

        return omega.item() if omega.ndim == 0 else omega

    def update_coefficients(self, a0, a_mn):
        """
        更新 Laurent 系数。

        α_m 由 (§8.436)：
            α_m = (1/(2μ)) · [(1+1/(2μ)) a_m + (1/(2μ)) ν^{2m} ā_m] /
                  [(1+1/(2μ))² - (1/(2μ))² ν^{4m}]

        α_0 由 (§8.437)：
            α_0 = (a_0 + ā_0) / (4μ) = Re(a_0) / (2μ)
        """
        if np.abs(self.mu) < 1e-14:
            return

        inv_2mu = 0.5 * self.mu           # λ = μ/2
        one_plus = 1.0 + inv_2mu          # 1 + μ/2
        one_plus_mu = 1.0 + self.mu       # 1 + μ

        for m_idx in range(self.N):
            m = m_idx + 1
            nu_2m = self.nu ** (2 * m)
            nu_4m = nu_2m ** 2

            denom = one_plus**2 - inv_2mu**2 * nu_4m
            if np.abs(denom) < 1e-16:
                continue

            numer = one_plus * a_mn[m_idx] + inv_2mu * nu_2m * np.conj(a_mn[m_idx])
            self.alpha[m_idx] = inv_2mu * numer / denom

        # α_0 为实数 (§8.430')
        self.alpha_0 = self.mu * np.real(a0)


# ============================================================
# Part 5b: 椭圆形池塘 (§8.22)
# ============================================================
class EllipticalPond:
    """
    椭圆形池塘解析元素（给定入渗量）— Strack §8.22。

    椭圆内部有均匀入渗强度 N，总入渗量 Q = π·a·b·N（已知，不迭代）。
    本元素独立满足边界连续条件，不含待定系数。

    外部 (|χ| ≥ 1) 复势 (式 8.442)：
        Ω = -Q/(2π) · (ln χ + ν²/(2χ²))

    内部 (|χ| < 1) 实势 (式 8.443 χ 坐标)：
        Φ = -c²N/16 · [ T₁ - (ν²/2)T₂ - (1/ν²+ν²) ]
        T₁ = (χ/ν+ν/χ)(χ̄/ν+ν/χ̄)
        T₂ = χ²/ν²+ν²/χ²+χ̄²/ν²+ν²/χ̄²
    其中 c = 半焦距。内部流函数无定义（Poisson 源），约定 Ψ=0。

    注：书中 (8.445) Z-坐标形式常数项有误，这里用 (8.443) 直接计算。
    """

    def __init__(self, z_c, a, b, phi=0.0, N=0.0):
        """
        Parameters
        ----------
        z_c : complex — 椭圆中心
        a, b : float — 半长轴 / 半短轴
        phi : float — 长轴与 x 轴夹角 (radians)
        N : float — 入渗强度（正值为补给，单位 m/d）
        """
        self.map = JoukowskiMapping(z_c, a, b, phi)
        self.N = float(N)
        self.Q = np.pi * a * b * self.N

    def chi(self, z):
        return self.map.z_to_chi(z)

    def omega(self, z, z_ref=None):
        """
        复势（自动区分内外）：
            外部 |χ|≥1 : Ω = Φ + iΨ
            内部 |χ|<1 : Φ + 0j（仅等势线）
        """
        z = np.asarray(z, dtype=complex)
        chi = self.map.z_to_chi(z)
        nu = self.map.nu
        c = self.map.c

        omega = np.zeros_like(z, dtype=complex)
        mask_out = np.abs(chi) >= 1 - 1e-12

        # 外部 (eq 8.442)
        if np.any(mask_out):
            chi_o = np.where(mask_out, chi, 2.0 + 0j)
            omega_o = -self.Q / (2 * np.pi) * (
                np.log(chi_o) + 0.5 * nu**2 / chi_o**2)
            omega = np.where(mask_out, omega_o, omega)

        # 内部 (eq 8.443)
        mask_in = ~mask_out
        if np.any(mask_in):
            chi_i = np.where(mask_in, chi, 0.5 + 0j)
            chib = chi_i.conj()
            T1 = ((chi_i/nu + nu/chi_i) * (chib/nu + nu/chib)).real
            T2 = (chi_i**2/nu**2 + nu**2/chi_i**2
                  + chib**2/nu**2 + nu**2/chib**2).real
            bracket = T1 - (nu**2 / 2) * T2 - (1/nu**2 + nu**2)
            phi_in = -c**2 * self.N / 16 * bracket
            omega = np.where(mask_in, phi_in.astype(complex), omega)

        return omega.item() if omega.ndim == 0 else omega

    def update_coefficients(self, *args, **kwargs):
        """椭圆形池塘无待定系数 — 空实现，保持接口一致。"""
        pass


# ============================================================
# Part 5b2: 多边形面汇 (§8.26 Area-Sink in Polygon)
# ============================================================
class PolygonAreaSink:
    """
    多边形区域内的均匀入渗 / 蒸发面汇 (Strack §8.26 Area-Sink)。

    多边形内部抽取率为常数 γ₀（γ₀>0 抽取，γ₀<0 补给/入渗）；
    外部 γ=0。势函数满足
        ∇²Φ = γ₀, z∈D⁺ ；  ∇²Φ = 0, z∈D⁻       (§8.554)

    本类已知 γ₀，**无待定系数**（类似 EllipticalPond），可直接叠加。

    内部势函数 (§8.581)：
        Φ = -γ₀/(32π) · Σ_j Y_j·L_j² · [F(Z_j)+F(Z̄_j)]
        F(Z_j) = (Z_j-1)ln(Z_j-1) - (Z_j+1)ln(Z_j+1)
                 + 2 - 2 ln[½(z_{j+1}-z_j)]
    外部复势 (§8.26.3)：
        Ω = -γ₀/(32πi) · Σ_j L_j² · (Z_j-Z̄_j) · H(Z_j)
            + (γ₀ A)/(2π) · ln(z-z₁)
        H(Z_j) = (Z_j+1) ln((Z_j-1)/(Z_j+1))
                 + 2 Σ_{m=j+1}^n ln((Z_m-1)/(Z_m+1)) + 2
    其中：
        Z_j = (2z - z_j - z_{j+1}) / (z_{j+1} - z_j)
        L_j = |z_{j+1} - z_j|
        A   = 鞋带公式面积（自动取绝对值，并对顺时针顶点自动反转）

    远场行为 (§8.26.2)：
        Φ_far ~ (γ₀A)/(2π) · ln r        （等效井 Q = γ₀A）
    """

    def __init__(self, vertices, gamma=0.0):
        """
        Parameters
        ----------
        vertices : sequence of complex — 顶点 [z₁, z₂, …, z_n]，**逆时针**排列
            （内部应位于每条边的左侧，§8.550）；若给定为顺时针，构造时自动反转。
        gamma : float — 区域内常数抽取率 γ₀ （正 = 抽水，负 = 入渗补给）
        """
        verts = [complex(v) for v in vertices]
        if len(verts) < 3:
            raise ValueError("PolygonAreaSink 至少需要 3 个顶点")

        # 鞋带公式面积，若顺时针则反转顶点保证逆时针
        A_signed = 0.0
        for j in range(len(verts)):
            x1, y1 = verts[j].real, verts[j].imag
            x2, y2 = (verts[(j + 1) % len(verts)].real,
                      verts[(j + 1) % len(verts)].imag)
            A_signed += x1 * y2 - x2 * y1
        A_signed *= 0.5
        if A_signed < 0:
            verts = verts[::-1]
            A_signed = -A_signed

        self.vertices = verts
        self.n = len(verts)
        self.gamma = float(gamma)
        self.A = float(A_signed)
        self.Q = self.gamma * self.A                       # 等效井总流量
        self.edge_vec = np.array(
            [verts[(j + 1) % self.n] - verts[j] for j in range(self.n)])
        self.L = np.abs(self.edge_vec)                     # 各边长度

    # ── 几何工具 ────────────────────────────────────────────
    def _Z(self, z, j):
        """局部无量纲坐标 Z_j（§8.26 中 (8.563) 前定义）。"""
        z1 = self.vertices[j]
        z2 = self.vertices[(j + 1) % self.n]
        return (2.0 * np.asarray(z, dtype=complex) - z1 - z2) / (z2 - z1)

    def is_inside(self, z):
        """利用角度和判断点是否在多边形内 (§8.553)；返回布尔数组。

        多边形内：Σ_j arg((Z_j-1)/(Z_j+1)) ≈ ±2π
        多边形外：Σ_j arg((Z_j-1)/(Z_j+1)) ≈ 0
        """
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        s = np.zeros_like(z, dtype=float)
        for j in range(self.n):
            Zj = self._Z(z, j)
            s += np.angle((Zj - 1.0) / (Zj + 1.0))
        # 内部 |s| ≈ 2π；外部 |s| ≈ 0
        return np.abs(s) > np.pi

    # ── 内部势函数 Φ（§8.581）──────────────────────────────
    def _phi_inside_scalar(self, z):
        z = complex(z)
        Phi = 0.0
        for j in range(self.n):
            z1 = self.vertices[j]
            z2 = self.vertices[(j + 1) % self.n]
            L_j = self.L[j]
            Zj = (2.0 * z - z1 - z2) / (z2 - z1)
            Y_j = Zj.imag
            Cj = -2.0 * np.log(0.5 * (z2 - z1))
            FZ = ((Zj - 1.0) * np.log(Zj - 1.0)
                  - (Zj + 1.0) * np.log(Zj + 1.0)
                  + 2.0 + Cj)
            Zb = np.conj(Zj)
            Fb = ((Zb - 1.0) * np.log(Zb - 1.0)
                  - (Zb + 1.0) * np.log(Zb + 1.0)
                  + 2.0 + np.conj(Cj))
            Phi += -self.gamma / (32.0 * np.pi) * Y_j * L_j ** 2 * (FZ + Fb)
        return float(np.real(Phi))

    # ── 外部复势 Ω（§8.26.3，O(n) 后缀和实现） ─────────────
    def _omega_outside(self, z):
        """对 z（标量或数组）返回外部复势 Ω；要求点全部在多边形外。"""
        z = np.asarray(z, dtype=complex)
        # 每条边的局部坐标与对数项
        Z_list = [self._Z(z, j) for j in range(self.n)]
        ell = [np.log((Zj - 1.0) / (Zj + 1.0)) for Zj in Z_list]
        # 后缀和 S_{j+1} = Σ_{m=j+1}^{n} ell_m
        S = [None] * (self.n + 1)
        S[self.n] = np.zeros_like(z, dtype=complex)
        for j in range(self.n - 1, -1, -1):
            S[j] = S[j + 1] + ell[j]
        # 外部复势
        z1 = self.vertices[0]
        Omega = self.gamma * self.A / (2.0 * np.pi) * np.log(z - z1)
        for j in range(self.n):
            Zj = Z_list[j]
            Hj = (Zj + 1.0) * ell[j] + 2.0 * S[j + 1] + 2.0
            Omega += (-self.gamma / (32.0 * np.pi * 1j)
                      * self.L[j] ** 2 * (Zj - np.conj(Zj)) * Hj)
        return Omega

    # ── 统一接口：自动区分内外 ───────────────────────────
    def omega(self, z, z_ref=None):
        """复势（自动区分内外）。内部仅返回 Φ + 0j（流函数无定义，约定 Ψ=0）。"""
        z_arr = np.atleast_1d(np.asarray(z, dtype=complex))
        out = np.zeros_like(z_arr, dtype=complex)

        inside = self.is_inside(z_arr)
        mask_out = ~inside
        if np.any(mask_out):
            out[mask_out] = self._omega_outside(z_arr[mask_out])
        if np.any(inside):
            for k in np.where(inside)[0]:
                out[k] = complex(self._phi_inside_scalar(z_arr[k]), 0.0)

        if np.ndim(z) == 0:
            return out[0]
        return out.reshape(np.shape(z))

    def update_coefficients(self, *args, **kwargs):
        """多边形面汇无待定系数 — 空实现，保持接口一致。"""
        pass


# ============================================================
# Part 5b2: 多二次曲面面积汇 (Strack & Janković 1999)
# ============================================================
class MultiQuadricAreaSink:
    """多二次曲面面积汇 — 多边形内变强度抽取率 (Strack & Janković 1999)。

    抽取率用 Hardy (1971) 多二次曲面基函数插值：
        γ(x,y) = Σ a_m·r_m(x,y) + γ₀
        r_m = √[(x-x_m)² + (y-y_m)²]

    约束 Σ a_m = 0 保证远场不发散。

    特解（∇²Φ = γ）：
        Φ_E(x,y) = Σ a_m·r_m³/9 + γ₀·[(x-x₀)²+(y-y₀)²]/4

    用途：Fitts (2010) 多层越流模拟中的空间变化越流项。

    Parameters
    ----------
    polygon_vertices : list of complex — 多边形顶点（逆时针）
    basis_points : list of (x,y) tuples — RBF 基函数中心位置
    """

    def __init__(self, polygon_vertices, basis_points):
        verts = [(v.real, v.imag) if hasattr(v, 'real') else (v[0], v[1])
                 for v in polygon_vertices]
        # 自动确保逆时针
        A_signed = 0.0
        for j in range(len(verts)):
            x1, y1 = verts[j]
            x2, y2 = verts[(j + 1) % len(verts)]
            A_signed += x1 * y2 - x2 * y1
        if A_signed < 0:
            verts = verts[::-1]
            A_signed = -A_signed
        self.polygon = np.array(verts)
        self.A = float(A_signed * 0.5)

        self.basis = np.array([(p[0], p[1]) if hasattr(p, '__len__')
                                else (p.real, p.imag) for p in basis_points])
        self.M = len(self.basis)
        self.a = np.zeros(self.M)
        self.gamma0 = 0.0
        # 参考中心：多边形重心
        self.x0, self.y0 = np.mean(self.polygon, axis=0)

        from matplotlib.path import Path
        self._path = Path(self.polygon)

    def is_inside(self, x, y):
        """判断点是否在多边形内。"""
        pts = np.column_stack([np.atleast_1d(np.asarray(x, dtype=float)),
                               np.atleast_1d(np.asarray(y, dtype=float))])
        return self._path.contains_points(pts)

    def extraction_rate(self, x, y):
        """计算 (x,y) 处的抽取率 γ [1/T]（内部有定义，外部 γ≈0 但线性项可能残留）。"""
        xa = np.atleast_1d(np.asarray(x, dtype=float))
        ya = np.atleast_1d(np.asarray(y, dtype=float))
        result = np.full_like(xa, 0.0)
        inside = self.is_inside(xa, ya)
        if not np.any(inside):
            return result.item() if result.size == 1 else result
        xi, yi = xa[inside], ya[inside]
        dx = xi[:, None] - self.basis[None, :, 0]
        dy = yi[:, None] - self.basis[None, :, 1]
        r = np.sqrt(dx**2 + dy**2)
        gam = np.dot(r, self.a) + self.gamma0
        result[inside] = gam
        return result.item() if result.size == 1 else result

    def potential(self, x, y):
        """计算 (x,y) 处的特解势函数 Φ_E [L³/T]（内部有定义，外部返回 0）。

        Strack & Janković 1999 完整公式：
            Φ_E = Σ a_m·r_m³/9 + γ₀·r₀²/4

        ponytail: 多层耦合中 γ₀ 项会在大域产生 O(γ·L²) 量级势能。
        用小 ω 欠松弛 + 降低系数来控制反馈强度。
        """
        xa = np.atleast_1d(np.asarray(x, dtype=float))
        ya = np.atleast_1d(np.asarray(y, dtype=float))
        result = np.zeros_like(xa)
        inside = self.is_inside(xa, ya)
        if not np.any(inside):
            return result.item() if result.size == 1 else result
        xi, yi = xa[inside], ya[inside]
        dx = xi[:, None] - self.basis[None, :, 0]
        dy = yi[:, None] - self.basis[None, :, 1]
        r = np.sqrt(np.maximum(dx**2 + dy**2, 1e-30))
        phi = np.dot(r**3 / 9.0, self.a)
        # γ₀·r²/4 项：参考点用重心以保持对称性
        r0_sq = (xi - self.x0)**2 + (yi - self.y0)**2
        phi += self.gamma0 * r0_sq / 4.0
        result[inside] = phi
        return result.item() if result.size == 1 else result

    @property
    def Q(self):
        """等效总流量 = ∫γ dA。远场等效于点井 Q_total。"""
        # 数值积分：用重心 + 顶点平均值近似
        gamma_at_verts = np.array([
            self.extraction_rate(vx, vy)
            for vx, vy in self.polygon])
        gamma_avg = np.mean(gamma_at_verts)
        return gamma_avg * self.A

    def fit(self, target_gamma):
        """从目标抽取率值拟合 RBF 系数。

        M 个基函数点处的方程 + Σ a_m = 0 约束 → lstsq。

        Parameters
        ----------
        target_gamma : array-like, length M — 各基函数点处的目标抽取率

        Returns
        -------
        self — 支持链式调用
        """
        target = np.asarray(target_gamma, dtype=float)
        if len(target) != self.M:
            raise ValueError(f"target_gamma 长度 ({len(target)}) ≠ 基函数点数 ({self.M})")
        M = self.M
        A = np.zeros((M + 1, M + 1))
        b = np.zeros(M + 1)

        for i in range(M):
            xi, yi = self.basis[i]
            dx = xi - self.basis[:, 0]
            dy = yi - self.basis[:, 1]
            r = np.sqrt(dx**2 + dy**2)
            A[i, :M] = r
            A[i, M] = 1.0
            b[i] = target[i]

        A[M, :M] = 1.0  # Σ a_m = 0
        b[M] = 0.0

        sol, _, _, _ = lstsq(A, b)
        self.a = sol[:M]
        self.gamma0 = sol[M]
        return self
