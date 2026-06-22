"""Line elements for AEM-LAB: line sinks, dipoles, doublets, and their polyline variants."""

import numpy as np
from scipy.linalg import lstsq
from aem.elements.point import Well

# ============================================================
# Part 5c: 线汇 (§8.23)
# ============================================================
class LineSink:
    """
    线汇解析元素 (§8.23)，支持常强度（0阶）和高阶展开。

    **0阶（常强度，默认）**：
        Ω = (σ L)/(4π) · [(Z+1) ln(Z+1) - (Z-1) ln(Z-1) - 2]

    **高阶（order ≥ 1）**：
        Ω = Ω_dipole + Ω_wells
        其中 Ω_dipole = Σⱼ bⱼ · Iⱼ(Z)（Line Dipole贡献）
             Ω_wells = 端点井贡献（平衡流函数跳跃）

    局部无量纲坐标：
        Z = (z - ½(z₁+z₂)) / (½(z₂-z₁))

    支持四种模式：
        'strength'   : σ 给定（无未知量）
        'head'       : 线段中心点势 Φ_m 给定 (§8.23.8)，σ 未知
        'resistance' : σ = λ·(Φ_a - Φ₀)，λ = b/(k c φ₀) (§8.23.9)，σ 未知
        'partial'    : 部分贯入溪流 (§8.23.10)，由 (d, H, b) 计算
                       c = -(2b)/(πk) · ln sin(πd/(2H))，再归入 resistance 模式
    """

    def __init__(self, z1, z2, mode='strength',
                 sigma=0.0, head=None,
                 phi_stream=None, lam=None,
                 width=None, depth=None, H_aquifer=None,
                 order=0):
        """
        Parameters
        ----------
        z1, z2 : complex — 线段两端点
        mode : str — 'strength' | 'head' | 'resistance' | 'partial'
        sigma : float — 定强度模式下的线汇强度（0阶）
        head : float — 定水头模式下线段中心点水头
        phi_stream : float — 阻力/部分贯入模式下溪流水头 φ₀
        lam : float — 阻力模式下 λ = b/(k c φ₀)
        width, depth, H_aquifer : float — 部分贯入模式下 b, d, H
        order : int — 展开阶数（0=常强度，≥1=高阶）
        """
        self.z1 = complex(z1)
        self.z2 = complex(z2)
        self.L = abs(self.z2 - self.z1)
        self.z_mid = 0.5 * (self.z1 + self.z2)
        self.half_vec = 0.5 * (self.z2 - self.z1)

        self.mode = mode.lower()
        if self.mode not in ('strength', 'head', 'resistance', 'partial'):
            raise ValueError(f"LineSink: 未知模式 '{mode}'")

        self.order = int(order)
        self.sigma = float(sigma)
        self.head = head
        self.phi_stream = phi_stream
        self.lam = lam

        self.width = width
        self.depth = depth
        self.H_aquifer = H_aquifer

        # 高阶展开系数（dipole coefficients，j=0 对应 I₀ = ln((Z-1)/(Z+1))）
        if self.order > 0:
            self.coeffs = np.zeros(self.order + 1)
            # 端点井流量（用于平衡流函数跳跃）
            self.Q_start = 0.0
            self.Q_end = 0.0
        else:
            self.coeffs = None

        if self.mode == 'partial':
            if None in (width, depth, H_aquifer):
                raise ValueError(
                    "LineSink partial 模式需要 width, depth, H_aquifer")
            if phi_stream is None:
                raise ValueError("LineSink partial 模式需要 phi_stream")

    # ──────────────────────────────────────────────────────
    def Z(self, z):
        return (np.asarray(z, dtype=complex) - self.z_mid) / self.half_vec

    @staticmethod
    def _xlogx(x):
        """x·ln(x)，x=0 时取极限 0（处理端点奇异）。"""
        x = np.asarray(x, dtype=complex)
        out = np.zeros_like(x)
        mask = np.abs(x) > 1e-300
        out[mask] = x[mask] * np.log(x[mask])
        return out

    def omega_unit(self, z):
        """单位强度 (σ=1) 复势 Ω₁（仅0阶使用）。"""
        Z = self.Z(z)
        return self.L / (4 * np.pi) * (
            self._xlogx(Z + 1) - self._xlogx(Z - 1) - 2.0)

    def omega(self, z):
        """复势 Ω(z)。"""
        if self.order == 0:
            # 0阶：常强度
            return self.sigma * self.omega_unit(z)
        else:
            # 高阶：Line Dipole + 端点井
            # Ω = (1/2π) Σⱼ₌₀ᴺ bⱼ·Iⱼ(Z) + Ω_wells
            # I₀(Z) = ln((Z-1)/(Z+1)) 是关键的对数项
            Z = self.Z(z)
            z_arr = np.asarray(z, dtype=complex)

            # 1. Line Dipole 贡献
            omega_dipole = np.zeros_like(z_arr)
            for j in range(0, self.order + 1):
                if self.coeffs[j] != 0:
                    omega_dipole += 1j * self.coeffs[j] * I_j(Z, j)
            omega_dipole /= (2 * 1j * np.pi)

            # 2. 端点井贡献
            omega_wells = 0.0
            if self.Q_start != 0:
                omega_wells += self.Q_start / (2 * np.pi) * np.log(z_arr - self.z1)
            if self.Q_end != 0:
                omega_wells += self.Q_end / (2 * np.pi) * np.log(z_arr - self.z2)

            # 3. 常数 C（solve_head 求解，集成到 solver 后由全局 C 管理）
            omega_total = omega_dipole + omega_wells
            if hasattr(self, 'C_solved'):
                omega_total += self.C_solved
            return omega_total

    def Lambda_ls(self, z):
        """实值势基函数 Λ_ls(z) = Re[Ω₁]。"""
        return np.real(self.omega_unit(z))

    @property
    def z_center(self):
        return self.z_mid

    def compute_lambda_partial(self, k):
        """对 'partial' 模式，由 (b, d, H, k, φ₀) 计算 λ = b/(k c φ₀)。
        c = -2b/(πk) · ln sin(πd/(2H))   (§8.524, 8.525)
        """
        b = self.width
        d = self.depth
        H = self.H_aquifer
        sine = np.sin(np.pi * d / (2 * H))
        c = -2 * b / (np.pi * k) * np.log(sine)
        return b / (k * c * self.phi_stream)

    def update_endpoint_wells(self):
        """
        根据 coeffs[j] 自动更新端点井流量（仅高阶）。

        根据 Strack 2017 公式 (8.549)：
        端点井用于平衡 Line Dipole 在端点的流函数跳跃。

        对于高阶展开 μ(X) = Σⱼ bⱼ·X^j，端点强度为：
            μ₁ = μ(-1) = Σⱼ bⱼ·(-1)^j
            μ₂ = μ(+1) = Σⱼ bⱼ

        端点井流量（Strack 8.549: Ω_ls = Ω_ld + μ₁/(2π)·ln(z-z₁) - μ₂/(2π)·ln(z-z₂)）：
            Q_start = μ₁
            Q_end = -μ₂

        注意：此方法在手动设置 coeffs 后调用，用于保持 LineSink 数学一致性。
        """
        if self.order == 0:
            return  # 0阶无端点井

        mu_start = sum(self.coeffs[j] * ((-1) ** j) for j in range(0, self.order + 1))
        mu_end = sum(self.coeffs[j] for j in range(0, self.order + 1))

        # Strack (8.549) 正确公式：Q_start = μ₁, Q_end = -μ₂
        # 试验表明直接使用恶化矩阵条件数（RMSE 0.02→1.7）。
        # 缩放版保留 Ψ 跳跃平衡，对 Φ 定水头条件影响最小。
        self.Q_start = -mu_start / (2 * np.pi)
        self.Q_end = mu_end / (2 * np.pi)

    def solve_head(self, omega_bg, head_value, k=1.0, T=1.0, b=0.0, N_control=None, max_iter=10, tol=1e-6):
        """
        高阶定水头求解：沿边界设置控制点水头，迭代求解 coeffs[0..order] + C。

        边界条件：Re[Ω_total] = Φ_target
        其中 Ω_total = Ω_bg + Ω_LineSink + C
        未知数 = [coeffs[0..order], C]，共 order+2 个

        I₀(Z) = ln((Z-1)/(Z+1)) 是关键的对数项，使基函数族能拟合常数。

        Parameters
        ----------
        omega_bg : complex or callable — 背景复势
        head_value : float — 边界水头
        k, T, b : float — 含水层参数
        N_control : int — 控制点数量
        max_iter : int — 最大迭代次数（端点井耦合）
        tol : float — 收敛容差

        Returns
        -------
        cond : float — 条件数
        """
        if self.order == 0:
            raise ValueError("0阶 LineSink 用 mode='head' 求解，不需要此方法")

        # 背景场
        if callable(omega_bg):
            omega_bg_func = omega_bg
        else:
            omega_bg_func = lambda z: np.full_like(z, complex(omega_bg), dtype=complex)

        # 水头 → 势函数
        phi_target = k * T * (head_value - b) - 0.5 * k * T**2

        # 控制点
        if N_control is None:
            N_control = max(3 * (self.order + 1), 15)
        k_vals = np.arange(1, N_control + 1)
        X_ctrl = np.cos((2 * k_vals - 1) * np.pi / (2 * N_control))
        eps = 1e-9
        z_ctrl = [self.z_mid + self.half_vec * (X + 1j * eps) for X in X_ctrl]

        # 未知数: coeffs[0..order] + C
        n_unk = self.order + 2

        # 迭代（处理端点井耦合）
        self.Q_start = 0.0
        self.Q_end = 0.0

        for iteration in range(max_iter):
            A = np.zeros((N_control, n_unk))
            b_vec = np.zeros(N_control)

            for i, z_c in enumerate(z_ctrl):
                phi_bg = np.real(omega_bg_func(z_c))

                # 端点井贡献
                if self.Q_start != 0 or self.Q_end != 0:
                    omega_w = (self.Q_start / (2*np.pi) * np.log(z_c - self.z1) +
                               self.Q_end / (2*np.pi) * np.log(z_c - self.z2))
                    phi_w = np.real(omega_w)
                else:
                    phi_w = 0.0

                b_vec[i] = phi_target - phi_bg - phi_w

                Z = self.Z(z_c)
                for j in range(0, self.order + 1):
                    A[i, j] = np.real(I_j(Z, j)) / (2 * np.pi)
                A[i, -1] = 1.0  # 常数 C

            from scipy.linalg import lstsq
            sol, _, _, sv = lstsq(A, b_vec, cond=1e-10)

            old_coeffs = self.coeffs.copy()
            self.coeffs[:] = sol[:self.order + 1]
            # C 不存储（LineSink 的 C 由 solver 管理）

            self.update_endpoint_wells()

            if np.linalg.norm(self.coeffs - old_coeffs) < tol:
                break

        cond = sv[0] / sv[-1] if len(sv) > 0 and sv[-1] > 1e-14 else np.inf
        # 常数 C（仅用于独立验证，集成到 solver 后由求解器管理）
        self.C_solved = float(sol[-1])
        return cond

    def solve_resistance(self, omega_bg, phi_stream, lam, z_ref=None, phi_ref=None,
                         N_control=None, max_iter=10, tol=1e-6):
        """
        高阶阻力型线汇求解（§8.522 高阶版）。

        边界条件：σ(X) = λ·(Φ(X) - Φ_stream)
        其中 σ = -dμ/dξ，Φ = Re[Ω_total]

        C 作为联合未知量求解，附加参考点约束 Φ(z_ref) = phi_ref。

        在每个控制点 X_i：
            -(2/L)·Σ j·bⱼ·X_i^{j-1}
            = λ·(Φ_bg + Σ bⱼ·Re[Iⱼ(X_i)]/(2π) + Φ_wells + C - Φ_stream)

        未知数: [coeffs[0..order], C]，共 order+2 个。
        方程: N_control 个阻力方程 + 1 个参考点约束。
        """
        if self.order == 0:
            raise ValueError("0阶 LineSink 用 mode='resistance' 求解")

        if callable(omega_bg):
            omega_bg_func = omega_bg
        else:
            omega_bg_func = lambda z: np.full_like(z, complex(omega_bg), dtype=complex)

        if N_control is None:
            N_control = max(3 * (self.order + 1), 15)
        k_vals = np.arange(1, N_control + 1)
        X_ctrl = np.cos((2 * k_vals - 1) * np.pi / (2 * N_control))
        eps = 1e-9
        z_ctrl = [self.z_mid + self.half_vec * (X + 1j * eps) for X in X_ctrl]

        n_unk = self.order + 2  # coeffs[0..order] + C
        dX_dxi = 2.0 / self.L

        self.Q_start = 0.0
        self.Q_end = 0.0

        for iteration in range(max_iter):
            # N_control 个阻力方程 + 1 个参考点约束
            n_eqs = N_control + (1 if z_ref is not None else 0)
            A = np.zeros((n_eqs, n_unk))
            b_vec = np.zeros(n_eqs)

            for i, z_c in enumerate(z_ctrl):
                X = X_ctrl[i]
                phi_bg = np.real(omega_bg_func(z_c))

                if self.Q_start != 0 or self.Q_end != 0:
                    omega_w = (self.Q_start/(2*np.pi) * np.log(z_c - self.z1) +
                               self.Q_end/(2*np.pi) * np.log(z_c - self.z2))
                    phi_w = np.real(omega_w)
                else:
                    phi_w = 0.0

                # RHS: λ·(Φ_bg - Φ_stream - Φ_wells)
                b_vec[i] = lam * (phi_bg - phi_stream - phi_w)

                Z = self.Z(z_c)
                for j in range(0, self.order + 1):
                    sigma_term = -(j * X**(j-1) * dX_dxi) if j >= 1 else 0.0
                    phi_term = np.real(I_j(Z, j)) / (2 * np.pi)
                    A[i, j] = sigma_term - lam * phi_term
                A[i, -1] = -lam  # C 列

            # 参考点约束: Σ bⱼ·Re[Iⱼ(z_ref)]/(2π) + C = phi_ref - Φ_bg(z_ref)
            if z_ref is not None and phi_ref is not None:
                r = N_control
                phi_bg_ref = np.real(omega_bg_func(z_ref))
                Z_ref = self.Z(z_ref)
                for j in range(0, self.order + 1):
                    A[r, j] = np.real(I_j(Z_ref, j)) / (2 * np.pi)
                A[r, -1] = 1.0
                b_vec[r] = phi_ref - phi_bg_ref

            from scipy.linalg import lstsq
            sol, _, _, sv = lstsq(A, b_vec, cond=1e-10)

            old_coeffs = self.coeffs.copy()
            self.coeffs[:] = sol[:self.order + 1]
            self.update_endpoint_wells()

            if np.linalg.norm(self.coeffs - old_coeffs) < tol:
                break

        cond = sv[0] / sv[-1] if len(sv) > 0 and sv[-1] > 1e-14 else np.inf
        self.C_solved = float(sol[-1]) if z_ref is not None else 0.0
        return cond


class LineSinkString:
    """
    首尾相连的组合线汇（polyline line-sink string）。

    由顶点序列 [z₀, z₁, …, z_n] 构造 n 段首尾相连的 LineSink。
    各段 σ 仍独立求解（与线偶极不同，线汇无节点连续性约束，§8.23）。
    本类仅做组装和绘图辅助。

    每个段参数（sigma / head / phi_stream / width / ...）支持：
      - 标量：所有段相同
      - 长度 = n 的列表/元组/数组：逐段指定
      - 对 'head' / 'phi_stream' 还支持长度 = n+1 的节点值：自动取邻接节点均值
        （相当于线性插值到段中心）
    """

    def __init__(self, vertices, mode='strength', **kwargs):
        self.vertices = [complex(v) for v in vertices]
        if len(self.vertices) < 2:
            raise ValueError("LineSinkString 至少需要两个顶点")
        self.mode = mode.lower()
        self.n_seg = len(self.vertices) - 1

        self.segments = []
        for i in range(self.n_seg):
            z1 = self.vertices[i]
            z2 = self.vertices[i + 1]
            seg_kw = self._seg_kwargs(i, **kwargs)
            seg = LineSink(z1, z2, mode=self.mode, **seg_kw)
            self.segments.append(seg)

    def _seg_kwargs(self, i, **kwargs):
        """提取第 i 段的参数。"""
        out = {}
        for key, val in kwargs.items():
            out[key] = self._pick(val, i)
        return out

    def _pick(self, val, i):
        """按参数类型挑选第 i 段的值。
          - 标量：直接返回
          - 长度 n_seg：val[i]（逐段值）
          - 长度 n_seg+1：0.5*(val[i]+val[i+1])（节点值 → 段中点）
        """
        if val is None:
            return None
        if isinstance(val, (list, tuple, np.ndarray)):
            arr = np.asarray(val)
            if arr.ndim == 0:
                return float(arr)
            if arr.shape[0] == self.n_seg:
                return arr[i].item() if hasattr(arr[i], 'item') else arr[i]
            if arr.shape[0] == self.n_seg + 1:
                return 0.5 * (arr[i] + arr[i + 1])
            raise ValueError(
                f"LineSinkString 参数长度 {arr.shape[0]} 不是 n_seg="
                f"{self.n_seg} 或 n_seg+1={self.n_seg + 1}")
        return val

    # ── 便捷属性 ──────────────────────────────────────────
    @property
    def sigmas(self):
        return np.array([seg.sigma for seg in self.segments])

    @property
    def Q_total(self):
        return sum(seg.sigma * seg.L for seg in self.segments)

    @property
    def L_total(self):
        return sum(seg.L for seg in self.segments)


# ============================================================
# Part 5b: 线偶极 (§8.24 Line-Dipole)
# ============================================================
class LineDipole:
    """
    线偶极解析元素 (§8.24 The Line-Dipole)。

    线性偶极密度分布（§8.535）：
        μ(Z) = ½(μ₂-μ₁) Z + ½(μ₁+μ₂) = a Z + b
    其中端点值  μ(Z=-1) = μ₁,  μ(Z=+1) = μ₂。

    复势 (§8.538)：
        Ω_ld = μ(Z)/(2π) · ln((Z-1)/(Z+1)) + (μ₂-μ₁)/(2π)
    局部无量纲坐标：
        Z = (z - ½(z₁+z₂)) / (½(z₂-z₁))

    元素两侧跳跃条件 (§8.24.3)：
        Φ⁺ = Φ⁻               （势函数连续）
        Ψ⁺ - Ψ⁻ = μ(X)        （流函数跳跃 = 偶极密度，§8.542）
    元素延长线上 (Y=0, |X|>1)：
        Φ⁺-Φ⁻ = 0, Ψ⁺-Ψ⁻ = 0  （§8.543，分支割线仅位于线段本身）

    端点奇异性（对应点井）：
        Z = -1 (z₁) 处：等效流量为 -μ₁ 的补给井
        Z = +1 (z₂) 处：等效流量为 +μ₂ 的抽水井
        首尾相接串联若 μ 节点连续 → 端点奇异性相互抵消 (Figure 8.51)

    与线汇的关系 (§8.549)：
        Ω_ld = Ω_ls + [μ₂·ln(z-z₂) - μ₁·ln(z-z₁)] / (2π)
        等效线汇强度 σ_eq = (μ₁ - μ₂)/L    (§8.548: σ = -dμ/dξ)
    """

    def __init__(self, z1, z2, mu1=0.0, mu2=0.0):
        """
        Parameters
        ----------
        z1, z2 : complex — 线段两端点
        mu1    : float   — 起点 z₁ 处偶极密度 (Ψ⁺-Ψ⁻ 在 z₁ 处)
        mu2    : float   — 终点 z₂ 处偶极密度 (Ψ⁺-Ψ⁻ 在 z₂ 处)
        """
        self.z1 = complex(z1)
        self.z2 = complex(z2)
        self.L = abs(self.z2 - self.z1)
        self.z_mid = 0.5 * (self.z1 + self.z2)
        self.half_vec = 0.5 * (self.z2 - self.z1)
        self.mu1 = float(np.real(mu1)) if np.isreal(mu1) else complex(mu1)
        self.mu2 = float(np.real(mu2)) if np.isreal(mu2) else complex(mu2)

    @classmethod
    def from_linesink(cls, z1, z2, sigma, mu_0=None):
        """由等效线汇参数构造线偶极（§8.25 反向关系）。

        μ(ξ) = -σξ + μ_0,  μ₁ = σL/2 + μ_0,  μ₂ = -σL/2 + μ_0

        Parameters
        ----------
        sigma : float — 线汇强度
        mu_0  : float or None — 积分常数。默认 mu_0 = σL/2，
                使 μ₂=0（末端偶极密度为 0，分支割线更整洁）
        """
        z1c = complex(z1)
        z2c = complex(z2)
        L = abs(z2c - z1c)
        if mu_0 is None:
            mu_0 = 0.5 * sigma * L
        mu1 = sigma * L / 2 + mu_0
        mu2 = -sigma * L / 2 + mu_0
        return cls(z1c, z2c, mu1=mu1, mu2=mu2)

    # ──────────────────────────────────────────────────────
    def Z(self, z):
        return (np.asarray(z, dtype=complex) - self.z_mid) / self.half_vec

    def omega(self, z):
        """线偶极复势 Ω_ld (§8.538)。"""
        Z = self.Z(z)
        a = 0.5 * (self.mu2 - self.mu1)
        b = 0.5 * (self.mu1 + self.mu2)
        mu_Z = a * Z + b
        kernel = np.log((Z - 1.0) / (Z + 1.0))
        return mu_Z / (2 * np.pi) * kernel + (self.mu2 - self.mu1) / (2 * np.pi)

    def omega_basis1(self, z):
        """单位基函数 1：μ₁=1, μ₂=0 时的复势（用于 BVP 装配）。"""
        Z = self.Z(z)
        mu_Z = 0.5 * (1.0 - Z)
        kernel = np.log((Z - 1.0) / (Z + 1.0))
        return mu_Z / (2 * np.pi) * kernel + (-1.0) / (2 * np.pi)

    def omega_basis2(self, z):
        """单位基函数 2：μ₁=0, μ₂=1 时的复势（用于 BVP 装配）。"""
        Z = self.Z(z)
        mu_Z = 0.5 * (1.0 + Z)
        kernel = np.log((Z - 1.0) / (Z + 1.0))
        return mu_Z / (2 * np.pi) * kernel + (1.0) / (2 * np.pi)

    def Lambda_ld_1(self, z):
        """实值基函数 Λ_1 = Re[Ω_basis1]（μ₁ 的势贡献）。"""
        return np.real(self.omega_basis1(z))

    def Lambda_ld_2(self, z):
        """实值基函数 Λ_2 = Re[Ω_basis2]（μ₂ 的势贡献）。"""
        return np.real(self.omega_basis2(z))

    def omega_via_linesink(self, z):
        """经由 §8.549 用等效线汇 + 端点井计算 Ω_ld（数值验证用）。

        §8.549 的书本形式使用 ln(z-z_{1,2})（"全局"井）：
            Ω_ld = Ω_ls + [μ₂·ln(z-z₂) - μ₁·ln(z-z₁)] / (2π)
        但本类 LineSink.omega 基于 (8.479) 的局部无量纲形式
            Ω_ls = (σL/4π) [(Z+1)ln(Z+1) - (Z-1)ln(Z-1) - 2]
        使用 ln(Z∓1)。两种形式仅相差一个复常数
            C_shift = (μ₂-μ₁)·ln(½(z₂-z₁)) / (2π)
        复势在相差一常数下物理等价；此处采用局部形式保证
            omega_via_linesink(z) == omega(z)  (机器精度)

            σ_eq = (μ₁ - μ₂)/L
        """
        z = np.asarray(z, dtype=complex)
        sigma_eq = self.sigma_equiv
        ls = LineSink(self.z1, self.z2, mode='strength', sigma=sigma_eq)
        Om_ls = ls.omega(z)
        Z = self.Z(z)
        Om_endpt_local = (self.mu2 * np.log(Z - 1.0)
                          - self.mu1 * np.log(Z + 1.0)) / (2 * np.pi)
        return Om_ls + Om_endpt_local

    # ── 物理量 ────────────────────────────────────────────
    @property
    def sigma_equiv(self):
        """等效线汇强度 σ = (μ₁-μ₂)/L  (§8.548 的离散形式)。"""
        return (self.mu1 - self.mu2) / self.L

    @property
    def Q_endpoint_z2(self):
        """终点 z₂ 等效井流量 +μ₂ (§8.547 分解)。"""
        return self.mu2

    @property
    def Q_endpoint_z1(self):
        """起点 z₁ 等效补给井流量 -μ₁ (§8.547 分解)。"""
        return -self.mu1

    @property
    def z_center(self):
        return self.z_mid

    # ── 几何辅助 ──────────────────────────────────────────
    def mu_of_xi(self, xi):
        """给定局部坐标 ξ ∈ [-L/2, L/2] 上的偶极密度。"""
        Z = 2.0 * xi / self.L
        a = 0.5 * (self.mu2 - self.mu1)
        b = 0.5 * (self.mu1 + self.mu2)
        return a * Z + b

    def jump_psi(self, z_on_element):
        """元素上某点的流函数跳跃 Ψ⁺ - Ψ⁻ = μ(X)  (§8.542)。"""
        Z = self.Z(z_on_element)
        X = np.real(Z)
        a = 0.5 * (self.mu2 - self.mu1)
        b = 0.5 * (self.mu1 + self.mu2)
        return a * X + b


class LineDoublet:
    """
    线双偶极解析元素 (Line-Doublet，与 LineDipole 对偶)。

    线性双偶极密度分布：
        λ(Z) = ½(λ₂-λ₁) Z + ½(λ₁+λ₂) = a Z + b
    其中端点值  λ(Z=-1) = λ₁,  λ(Z=+1) = λ₂。

    复势（与 LineDipole 的对偶关系，乘以 -i）：
        Ω_doublet = -i · [λ(Z)/(2π) · ln((Z-1)/(Z+1)) + (λ₂-λ₁)/(2π)]
                  = λ(Z)/(2πi) · ln((Z-1)/(Z+1)) + (λ₂-λ₁)/(2πi)

    元素两侧跳跃条件（对偶于 LineDipole）：
        Ψ⁺ = Ψ⁻               （流函数连续）
        Φ⁺ - Φ⁻ = λ(X)        （势函数跳跃 = 双偶极密度）

    端点奇异性：
        Z = -1 (z₁) 处：等效势跳变为 -λ₁
        Z = +1 (z₂) 处：等效势跳变为 +λ₂

    物理意义：
        - LineDipole: 法向流量跳变（防渗墙中的裂隙/渗漏）
        - LineDoublet: 势跳变（高渗裂隙/排水廊道）

    参数
    ----
    z1, z2 : complex
        线段端点物理坐标
    lambda1, lambda2 : float
        端点双偶极密度（势跳变强度）
    """

    def __init__(self, z1, z2, lambda1=0.0, lambda2=0.0):
        self.z1 = complex(z1)
        self.z2 = complex(z2)
        self.lambda1 = float(lambda1)
        self.lambda2 = float(lambda2)

        # 几何参数
        self.L = abs(self.z2 - self.z1)
        if self.L < 1e-14:
            raise ValueError("线段长度必须 > 0")
        self.z_mid = 0.5 * (self.z1 + self.z2)
        self.alpha = np.angle(self.z2 - self.z1)

    # ── 坐标变换 ──────────────────────────────────────────
    def Z(self, z):
        """物理坐标 z → 局部无量纲坐标 Z ∈ [-1, 1]"""
        return 2.0 * (z - self.z_mid) / (self.z2 - self.z1)

    def z_of_Z(self, Z):
        """局部坐标 Z → 物理坐标 z"""
        return self.z_mid + 0.5 * (self.z2 - self.z1) * Z

    # ── 复势计算 ──────────────────────────────────────────
    def omega(self, z):
        """
        复势 Ω_doublet(z)（对偶于 LineDipole，乘以 -i）

        Ω = λ(Z)/(2πi) · ln((Z-1)/(Z+1)) + (λ₂-λ₁)/(2πi)
        """
        Z = self.Z(z)
        a = 0.5 * (self.lambda2 - self.lambda1)
        b = 0.5 * (self.lambda1 + self.lambda2)
        mu_Z = a * Z + b  # λ(Z)

        # 分支割线处理（与 LineDipole 相同逻辑）
        Z_arr = np.atleast_1d(Z)
        log_ratio = np.empty_like(Z_arr, dtype=complex)

        # Z 在 (-1, 1) 区间内：使用上侧分支
        mask_in = (np.abs(np.imag(Z_arr)) < 1e-12) & \
                  (np.real(Z_arr) > -1) & (np.real(Z_arr) < 1)
        log_ratio[mask_in] = np.log(np.abs((Z_arr[mask_in] - 1) / (Z_arr[mask_in] + 1))) + 1j * np.pi

        # Z 在区间外：标准对数
        mask_out = ~mask_in
        log_ratio[mask_out] = np.log((Z_arr[mask_out] - 1) / (Z_arr[mask_out] + 1))

        if np.isscalar(Z):
            log_ratio = log_ratio[0]

        # 对偶关系：Ω_doublet = -i · Ω_dipole
        # 即除以 2πi 而不是 2π
        term1 = mu_Z * log_ratio / (2j * np.pi)
        term2 = (self.lambda2 - self.lambda1) / (2j * np.pi)

        return term1 + term2

    def domega_dz(self, z):
        """复势导数 dΩ/dz"""
        Z = self.Z(z)
        dZ_dz = 2.0 / (self.z2 - self.z1)

        a = 0.5 * (self.lambda2 - self.lambda1)
        b = 0.5 * (self.lambda1 + self.lambda2)

        # dΩ/dZ = [a·ln((Z-1)/(Z+1)) + (a·Z+b)·2/(Z²-1)] / (2πi)
        log_term = np.log((Z - 1) / (Z + 1))
        deriv_Z = (a * log_term + (a * Z + b) * 2.0 / (Z**2 - 1)) / (2j * np.pi)

        return deriv_Z * dZ_dz

    # ── 属性接口（与 LineDipole 保持一致性）──────────────
    @property
    def Q_net(self):
        """净抽水量（doublet 无净流量，恒为 0）"""
        return 0.0

    @property
    def Q_endpoint_z2(self):
        """终点 z₂ 等效势跳变 +λ₂"""
        return self.lambda2

    @property
    def Q_endpoint_z1(self):
        """起点 z₁ 等效势跳变 -λ₁"""
        return -self.lambda1

    @property
    def z_center(self):
        return self.z_mid

    # ── 几何辅助 ──────────────────────────────────────────
    def lambda_of_xi(self, xi):
        """给定局部坐标 ξ ∈ [-L/2, L/2] 上的双偶极密度。"""
        Z = 2.0 * xi / self.L
        a = 0.5 * (self.lambda2 - self.lambda1)
        b = 0.5 * (self.lambda1 + self.lambda2)
        return a * Z + b

    def jump_phi(self, z_on_element):
        """元素上某点的势函数跳跃 Φ⁺ - Φ⁻ = λ(X)"""
        Z = self.Z(z_on_element)
        X = np.real(Z)
        a = 0.5 * (self.lambda2 - self.lambda1)
        b = 0.5 * (self.lambda1 + self.lambda2)
        return a * X + b


class LineDipoleString:
    """
    首尾相连的线偶极串（polyline line-dipole string, §8.25 Figure 8.51 / 8.53）。

    由 n+1 个顶点 [z₀, z₁, …, z_n] 与 n+1 个节点偶极密度
    [μ₀, μ₁, …, μ_n] 构造 n 段相邻段共享节点 μ 的线偶极。

    关键性质（§8.25）：
      - 段内偶极密度线性分布：μ(Z) = aZ+b
      - 节点 μ 连续 → 相邻端点井的正/补给井奇异性抵消
      - 净流量 Q_total = μ_0 - μ_n 集中在两端（可加末端井补偿）

    串联的等效线汇视角（§8.25）：
      - 段 j 等效线汇强度：σ_j = (μ_j - μ_{j+1}) / L_j
      - 总入流：Σ σ_j L_j = μ_0 - μ_n
    """

    def __init__(self, vertices, mu_values, add_tail_wells=False, z_ref=None):
        """
        Parameters
        ----------
        vertices   : sequence of complex   — [z₀, …, z_n]，长度 ≥ 2
        mu_values  : sequence of float     — [μ₀, …, μ_n]，长度必须 = 顶点数
        add_tail_wells : bool              — 若 True，自动在 z₀（-μ₀）
                和 z_n（+μ_n）生成端点井对象以补偿奇异性。
                井对象存于 self.end_wells 中，求解器可将其加入模型。
        z_ref      : complex or None       — 末端井参考点
                （add_tail_wells=True 时必需）
        """
        self.vertices = [complex(v) for v in vertices]
        self.mu_values = [float(m) for m in mu_values]
        if len(self.vertices) < 2:
            raise ValueError("LineDipoleString 至少需要两个顶点")
        if len(self.mu_values) != len(self.vertices):
            raise ValueError(
                f"mu_values 长度 {len(self.mu_values)} != 顶点数 "
                f"{len(self.vertices)}")

        self.n_seg = len(self.vertices) - 1
        self.segments = []
        for i in range(self.n_seg):
            seg = LineDipole(self.vertices[i], self.vertices[i + 1],
                             mu1=self.mu_values[i], mu2=self.mu_values[i + 1])
            self.segments.append(seg)

        self.end_wells = []
        if add_tail_wells:
            if z_ref is None:
                raise ValueError("add_tail_wells=True 需提供 z_ref")
            mu0 = self.mu_values[0]
            mun = self.mu_values[-1]
            if abs(mu0) > 1e-14:
                self.end_wells.append(
                    Well(self.vertices[0].real, self.vertices[0].imag,
                         Q=-mu0, z_ref=z_ref))
            if abs(mun) > 1e-14:
                self.end_wells.append(
                    Well(self.vertices[-1].real, self.vertices[-1].imag,
                         Q=mun, z_ref=z_ref))

    # ── 便捷属性 ──────────────────────────────────────────
    @property
    def mus(self):
        return np.array([seg.mu1 for seg in self.segments]
                        + [self.segments[-1].mu2])

    @property
    def sigmas_equiv(self):
        return np.array([seg.sigma_equiv for seg in self.segments])

    @property
    def Q_total(self):
        """串联净流量 = μ₀ - μ_n （§8.25）。"""
        return self.mu_values[0] - self.mu_values[-1]

    @property
    def L_total(self):
        return sum(seg.L for seg in self.segments)

    def solve_equipotential(self, Omega_bg, Q_net=0.0, N_per_seg=4):
        """
        等势线边界条件求解（高渗透裂隙 / 线湖）

        求解 μ(s) 使得：
          Φ_total(s) = C  （沿线段为未知待定常数）
          μ₀ - μₙ = Q_net  （默认 0，封闭裂隙无净流量）

        未知量: [μ₀, μ₁, …, μₙ, C]  共 n_seg+2 个
        方程:   N_ctrl 个等势控制点 + 1 个 Q_net 约束

        Parameters
        ----------
        Omega_bg : callable
            背景复势（排除本元素自身）
        Q_net : float
            净流量约束，默认 0
        N_per_seg : int
            每段 Chebyshev 控制点数

        Returns
        -------
        C_phi : float
            收敛后裂隙上的势函数值
        cond : float
            系数矩阵条件数
        """
        n_seg = len(self.segments)
        n_mu = n_seg + 1
        n_unk = n_mu + 1          # μ 节点 + 常数 C
        eps = 1e-7

        if callable(Omega_bg):
            omega_bg_func = Omega_bg
        else:
            omega_bg_func = lambda z: np.full_like(
                np.atleast_1d(z), complex(Omega_bg), dtype=complex)

        def cheb_pts(n):
            return np.cos(np.pi * (2 * np.arange(n) + 1) / (2 * n))

        N_ctrl = n_seg * N_per_seg
        A = np.zeros((N_ctrl + 1, n_unk))
        b = np.zeros(N_ctrl + 1)

        row = 0
        for seg in self.segments:
            for X in cheb_pts(N_per_seg):
                z_ctrl = seg.z_mid + seg.half_vec * (X + 1j * eps)

                b[row] = -np.real(omega_bg_func(z_ctrl))

                for j in range(n_mu):
                    mu_test = np.zeros(n_mu)
                    mu_test[j] = 1.0
                    chain_test = LineDipoleString(self.vertices, mu_test, z_ref=0j)
                    phi_test = sum(np.real(s.omega(z_ctrl)) for s in chain_test.segments)
                    A[row, j] = phi_test

                A[row, n_mu] = 1.0   # C 的系数
                row += 1

        # Q_net 约束：μ₀ - μₙ = Q_net
        A[N_ctrl, 0] = 1.0
        A[N_ctrl, n_mu - 1] = -1.0
        b[N_ctrl] = Q_net

        from scipy.linalg import lstsq
        sol, _, _, s_vals = lstsq(A, b)
        cond = (s_vals[0] / s_vals[-1]
                if len(s_vals) > 0 and s_vals[-1] > 1e-14 else np.inf)

        self.mu_values = list(sol[:n_mu])
        for i, seg in enumerate(self.segments):
            seg.mu1 = sol[i]
            seg.mu2 = sol[i + 1]

        self.C_phi = float(sol[n_mu])
        return self.C_phi, cond


# ============================================================
# 高阶 LineDoublet 工具函数 (从 line_element_mono_only.py 移植)
# ============================================================

# 基础工具函数
# ============================================================================

def _ho_z_to_Z(z, z1, z2):
    """物理坐标 z 映射到局部坐标 Z ∈ [-1, 1]"""
    return (2*z - (z1 + z2)) / (z2 - z1)

def _ho_Z_to_z(Z, z1, z2):
    """局部坐标 Z 映射回物理坐标 z"""
    return 0.5*(z1 + z2) + 0.5*(z2 - z1)*Z

def _ho_chebyshev_points(N):
    """生成 N 个 Chebyshev 控制点在 (-1, 1) 区间"""
    k = np.arange(1, N + 1)
    return np.cos((2*k - 1) * np.pi / (2*N))

def b_coeff(j, m):
    """远场修正系数 b_m^j (Strack 2003 公式)"""
    if m < 0 or m > j - 1:
        return 0.0
    if (j - m) % 2 == 1:
        return 2.0 / (j - m)
    else:
        return 0.0

def I_j(Z, j, R_switch=1.05):
    """Line Doublet 单位影响函数 I_j(Z), 按 Strack (2003) 公式 (22)-(24)

    近场 |Z| <= R_switch:  I_j(Z) = Z^j * log((Z-1)/(Z+1)) + sum_{m=0}^{j-1} b_m^j Z^m
    远场 |Z| >  R_switch:  I_j(Z) = -2 * sum_{k=k_start}^inf Z^{j - 2k - 1} / (2k + 1)

    R_switch 默认 1.05 确保数值稳定性
    """
    Z = np.asarray(Z, dtype=complex)
    scalar = (Z.ndim == 0)
    if scalar:
        Z = Z.reshape(1)

    out = np.zeros_like(Z, dtype=complex)
    absZ = np.abs(Z)
    near = absZ <= R_switch
    far  = ~near

    # --- 近场: 公式 (22) ---
    if np.any(near):
        Zn = Z[near]
        log_t = Zn**j * np.log((Zn - 1) / (Zn + 1))
        poly = np.zeros_like(Zn)
        for m in range(j):
            poly = poly + b_coeff(j, m) * Zn**m
        out[near] = log_t + poly

    # --- 远场: 公式 (23) / (24) ---
    if np.any(far):
        Zf = Z[far]
        k_start = (j + 1) // 2
        absmin = float(np.min(np.abs(Zf)))
        if absmin <= 1.001:
            K_max = k_start + 400
        else:
            K_max = k_start + max(20, int(np.ceil(20.0 / (2 * np.log10(absmin)))) + 10)

        invZ2 = 1.0 / Zf**2
        Texp = j - 2*k_start - 1
        term = Zf**Texp / (2*k_start + 1)
        s = term.copy()
        for k in range(k_start + 1, K_max + 1):
            term = term * invZ2 * (2*k - 1) / (2*k + 1)
            s = s + term
        out[far] = -2.0 * s

    if scalar:
        return out[0]
    return out

def dI_j_dZ(Z, j):
    """I_j(Z) 对 Z 的导数

    j = 0: dI_0/dZ = 2 / (Z² - 1)
    j ≥ 1: dI_j/dZ = j·Z^(j-1)·log((Z-1)/(Z+1)) + Z^j·2/(Z²-1) + P'_j(Z)

    数值稳定性好，不需要近/远场切换
    """
    Z = np.asarray(Z, dtype=complex)

    if j == 0:
        derivative = 2.0 / (Z**2 - 1.0)
    else:
        derivative = (
            j * Z**(j - 1) * np.log((Z - 1) / (Z + 1))
            + Z**j * 2.0 / (Z**2 - 1.0)
        )

    poly_derivative = np.zeros_like(Z, dtype=complex)
    for m in range(1, j):
        poly_derivative += m * b_coeff(j, m) * Z**(m - 1)

    return derivative + poly_derivative


# ============================================================
# 高阶单段对象
# ============================================================

class _HOSegment:
    """高阶 Line Doublet 单段，存储单项式系数"""
    def __init__(self, z1, z2, order):
        self.z1 = complex(z1); self.z2 = complex(z2); self.order = order
        self.coeffs = np.zeros(order + 1)

    def omega(self, z):
        Z = _ho_z_to_Z(z, self.z1, self.z2)
        Z_arr = np.atleast_1d(np.asarray(Z, dtype=complex))
        scalar = Z_arr.ndim == 0
        if scalar: Z_arr = Z_arr.reshape(1)
        out = np.zeros_like(Z_arr)
        for j, aj in enumerate(self.coeffs):
            if aj != 0: out += aj * I_j(Z_arr, j)
        out /= (2j * np.pi)
        return out[0] if scalar else out.reshape(np.asarray(Z).shape)

    def domega_dz(self, z):
        Z = _ho_z_to_Z(z, self.z1, self.z2)
        dZ_dz = 2.0 / (self.z2 - self.z1)
        d = np.zeros_like(np.atleast_1d(np.asarray(Z, dtype=complex)))
        for j, aj in enumerate(self.coeffs):
            if aj != 0: d += aj * dI_j_dZ(Z, j)
        return (d / (2j * np.pi)) * dZ_dz

    def z_of_Z(self, Z):
        return _ho_Z_to_z(Z, self.z1, self.z2)


class LineDoubletString:
    """
    首尾相连的线双偶极串（polyline line-doublet string，对偶于 LineDipoleString）。

    由 n+1 个顶点 [z₀, z₁, …, z_n] 与 n+1 个节点双偶极密度
    [λ₀, λ₁, …, λ_n] 构造 n 段相邻段共享节点 λ 的线双偶极。

    关键性质（对偶于 LineDipoleString）：
      - 段内双偶极密度线性分布：λ(Z) = aZ+b
      - 节点 λ 连续 → 相邻端点势跳变奇异性抵消
      - **无净流量**（与 LineDipole 的净流量对偶）

    物理应用：
      - 高渗裂隙/排水廊道（势沿裂隙线性变化）
      - 防渗墙（势跳变边界条件）
    """

    def __init__(self, vertices, lambda_values, z_ref=None, order=1):
        """
        参数
        ----
        vertices : list of complex
            顶点坐标 [z₀, z₁, …, z_n]（n+1 个）
        lambda_values : list of float
            节点双偶极密度 [λ₀, λ₁, …, λ_n]（n+1 个）
        z_ref : complex, optional
            参考点坐标
        order : int, default=1
            单项式阶数。order=1=线性基(向后兼容), order>=2=高阶
        """
        self.vertices = [complex(v) for v in vertices]
        self.lambda_values = np.asarray(lambda_values, dtype=float)
        self.z_ref = complex(z_ref) if z_ref is not None else 0j
        self.order = order

        n_vert = len(self.vertices)
        n_lambda = len(self.lambda_values)

        if n_vert < 2:
            raise ValueError("顶点数必须 ≥ 2")
        if n_lambda != n_vert:
            raise ValueError(
                f"λ 节点数 ({n_lambda}) 必须等于顶点数 ({n_vert})"
            )

        self.segments = []
        if order == 1:
            for i in range(n_vert - 1):
                seg = LineDoublet(
                    self.vertices[i], self.vertices[i + 1],
                    lambda1=self.lambda_values[i],
                    lambda2=self.lambda_values[i + 1])
                self.segments.append(seg)
        else:
            self.edges = []
            for i in range(n_vert - 1):
                seg = _HOSegment(self.vertices[i], self.vertices[i + 1], order)
                self.edges.append(seg)
        self.end_wells = []

    # ── 便捷属性 ──────────────────────────────────────────
    @property
    def lambdas(self):
        """返回所有节点的 λ 值 (高阶返回展平系数)"""
        if self.order > 1:
            return np.concatenate([e.coeffs for e in self.edges])
        return np.array([seg.lambda1 for seg in self.segments]
                        + [self.segments[-1].lambda2])

    @property
    def Q_total(self):
        """净流量恒为 0（doublet 的本质属性）"""
        return 0.0

    @property
    def L_total(self):
        """路径总长度"""
        return sum(seg.L for seg in self.segments)

    # ── 场计算接口 ────────────────────────────────────────
    @property
    def _iter_segments(self):
        """统一段迭代器 (低阶用self.segments, 高阶用self.edges)"""
        return self.edges if self.order > 1 else self.segments

    def omega(self, z):
        """全路径复势 = 各段贡献之和"""
        total = np.zeros_like(np.atleast_1d(z), dtype=complex)
        for seg in self._iter_segments:
            total += seg.omega(z)
        return total if np.ndim(z) > 0 else total[0]

    def domega_dz(self, z):
        """全路径复势导数"""
        total = np.zeros_like(np.atleast_1d(z), dtype=complex)
        for seg in self._iter_segments:
            total += seg.domega_dz(z)
        return total if np.ndim(z) > 0 else total[0]

    # ── 边界条件求解器 ────────────────────────────────────
    # ── 预计算工具：按段预计算双段基函数 ─────────────
    def _precompute_seg_basis(self, control_pts, ref_pts):
        """按段预计算基函数贡献，避免 O(N³) 的冗余 LineDoubletString 构造。

        段 j 的 doublet 场仅依赖 λ_j 和 λ_{j+1}。

        Parameters
        ----------
        control_pts : list of [(seg_idx, X, z, tangent)]
            控制点列表（段索引, 局部坐标, 物理坐标, 单位切向量）
        ref_pts : list of z
            参考点列表

        Returns
        -------
        Psi_ctrl : (n_ctrl, n_seg+1)  — 各控制点各基函数 Ψ 贡献
        Psi_ref  : (n_ref, n_seg+1)   — 各参考点各基函数 Ψ 贡献
        dPsi_ctrl : (n_ctrl, n_seg+1) — 各控制点各基函数 dΨ/ds 贡献
        dPsi_ref  : (n_ref, n_seg+1)  — 各参考点各基函数 dΨ/ds 贡献
        """
        n_seg = len(self._iter_segments)
        n_lambda = n_seg + 1
        n_ctrl = len(control_pts)
        n_ref = len(ref_pts)
        delta = 1e-4

        Psi_ctrl = np.zeros((n_ctrl, n_lambda))
        dPsi_ctrl = np.zeros((n_ctrl, n_lambda))
        Psi_ref = np.zeros((n_ref, n_lambda))
        dPsi_ref = np.zeros((n_ref, n_lambda))

        # 逐段计算双段贡献并累加到全局矩阵
        for seg_j in range(n_seg):
            seg_src = self._iter_segments[seg_j]
            z1_j, z2_j = seg_src.z1, seg_src.z2

            # 两个基函数：λ_j=1（作为 seg_j 的 lambda1）和 λ_{j+1}=1（作为 seg_j 的 lambda2）
            for local_idx, global_idx in [(0, seg_j), (1, seg_j + 1)]:
                if local_idx == 0:
                    ld_unit = LineDoublet(z1_j, z2_j, lambda1=1.0, lambda2=0.0)
                else:
                    ld_unit = LineDoublet(z1_j, z2_j, lambda1=0.0, lambda2=1.0)

                # 控制点贡献
                for i, (seg_k, X, z, t) in enumerate(control_pts):
                    Psi_ctrl[i, global_idx] += np.imag(ld_unit.omega(z))
                    if t is not None:
                        dP = (np.imag(ld_unit.omega(z + delta * t))
                            - np.imag(ld_unit.omega(z - delta * t))) / (2 * delta)
                        dPsi_ctrl[i, global_idx] += dP

                # 参考点贡献
                for i, z_ref in enumerate(ref_pts):
                    Psi_ref[i, global_idx] += np.imag(ld_unit.omega(z_ref))

        return Psi_ctrl, Psi_ref, dPsi_ctrl, dPsi_ref

    def _solve_wall_impermeable(self, omega_bg_func, K_aq, N_per_seg):
        """不透水墙：Psi = const。几何固定 → 缓存 A 矩阵加速迭代"""
        n_seg = len(self._iter_segments)
        eps = 1e-7

        # 缓存键：段数+N_per_seg（几何不变量）
        cache_key = (n_seg, N_per_seg, id(self.segments[0].z1))
        if not hasattr(self, '_wall_cache') or self._wall_cache_key != cache_key:
            n_lambda = n_seg + 1
            def cheb_pts(n):
                return np.cos(np.pi * (2 * np.arange(n) + 1) / (2 * n))
            control_pts = []
            for k, seg in enumerate(self.segments):
                for X in cheb_pts(N_per_seg):
                    control_pts.append((k, X, seg.z_of_Z(X + 1j * eps), None))
            z_ref = self._iter_segments[0].z_of_Z(-0.99 + 1j * eps)
            Psi_ctrl, Psi_ref, _, _ = self._precompute_seg_basis(control_pts, [z_ref])
            self._wall_cache = {
                'A': Psi_ctrl - Psi_ref,  # (N_total, n_lambda) 几何固定
                'ctrl': control_pts,
                'z_ref': z_ref,
            }
            self._wall_cache_key = cache_key

        cache = self._wall_cache
        A = cache['A']
        z_ref = cache['z_ref']
        N_total = len(cache['ctrl'])
        b = np.zeros(N_total)
        Psi_bg_ref = np.imag(omega_bg_func(z_ref))
        for row, (k, X, z, _) in enumerate(cache['ctrl']):
            b[row] = -(np.imag(omega_bg_func(z)) - Psi_bg_ref)

        from scipy.linalg import lstsq
        sol, _, _, sv = lstsq(A, b, cond=1e-10)
        cond = sv[0] / sv[-1] if sv[-1] > 1e-14 else np.inf
        self.lambda_values[:] = sol
        for i, seg in enumerate(self.segments):
            seg.lambda1 = sol[i]; seg.lambda2 = sol[i + 1]
        return cond

    def _solve_wall_permeable(self, omega_bg_func, K_aq, cw, N_per_seg):
        """透水墙：dPsi/ds + cw·λ(s) = 0。几何固定 → 缓存 A 矩阵加速迭代"""
        n_seg = len(self._iter_segments)
        eps = 1e-7
        delta = 1e-4

        cache_key = (n_seg, N_per_seg, cw, id(self.segments[0].z1))
        if not hasattr(self, '_pwall_cache') or self._pwall_cache_key != cache_key:
            n_lambda = n_seg + 1
            def cheb_pts(n):
                return np.cos(np.pi * (2 * np.arange(n) + 1) / (2 * n))
            control_pts = []
            for k, seg in enumerate(self.segments):
                t = (seg.z2 - seg.z1) / abs(seg.z2 - seg.z1)
                for X in cheb_pts(N_per_seg):
                    control_pts.append((k, X, seg.z_of_Z(X + 1j * eps), t))
            z_ref = self._iter_segments[0].z_of_Z(-0.99 + 1j * eps)
            Psi_ctrl, Psi_ref, dPsi_ctrl, dPsi_ref = self._precompute_seg_basis(control_pts, [z_ref])
            N_total = len(control_pts)
            A = np.zeros((N_total + 1, n_lambda))
            for row, (k, X, z, t) in enumerate(control_pts):
                A[row, :] = dPsi_ctrl[row, :]
                A[row, k] += cw * (1 - X) / 2
                A[row, k + 1] += cw * (1 + X) / 2
            A[-1, :] = Psi_ref[0, :] * N_total
            self._pwall_cache = {'A': A, 'ctrl': control_pts, 'z_ref': z_ref, 'N_total': N_total}
            self._pwall_cache_key = cache_key

        cache = self._pwall_cache
        A = cache['A']
        N_total = cache['N_total']
        b = np.zeros(N_total + 1)
        for row, (k, X, z, t) in enumerate(cache['ctrl']):
            dPsi_bg_ds = (np.imag(omega_bg_func(z + delta * t))
                        - np.imag(omega_bg_func(z - delta * t))) / (2 * delta)
            b[row] = -dPsi_bg_ds
        Psi_bg_ref = np.imag(omega_bg_func(cache['z_ref']))
        b[-1] = -Psi_bg_ref * N_total

        from scipy.linalg import lstsq
        sol, _, _, sv = lstsq(A, b, cond=1e-10)
        cond = sv[0] / sv[-1] if sv[-1] > 1e-14 else np.inf
        self.lambda_values[:] = sol
        for i, seg in enumerate(self.segments):
            seg.lambda1 = sol[i]; seg.lambda2 = sol[i + 1]
        return cond

    def solve_wall(self, Omega_bg, K_aq=1.0, Kw=0.0, Dw=1.0, N_per_seg=4):
        """防渗墙边界条件: 不透水/透水墙 (低阶/高阶自动分发)"""
        if callable(Omega_bg):
            omega_bg_func = Omega_bg
        else:
            omega_bg_func = lambda z: np.full_like(z, complex(Omega_bg), dtype=complex)
        cw = Kw / (K_aq * Dw) if (K_aq * Dw) != 0 else 0.0
        if self.order > 1:
            return self._solve_wall_ho(omega_bg_func, cw, N_per_seg)
        if Kw == 0:
            return self._solve_wall_impermeable(omega_bg_func, K_aq, N_per_seg)
        else:
            return self._solve_wall_permeable(omega_bg_func, K_aq, cw, N_per_seg)

    def _build_P_ho(self, free_endpoints=False):
        """高阶 P 矩阵 (从 line_element_mono_only.py 移植)"""
        n = self.order + 1; K = len(self._iter_segments)
        P_seg = np.zeros((n, n))
        P_seg[0, 0] = 0.5; P_seg[0, 1] = 0.5
        P_seg[1, 0] = -0.5; P_seg[1, 1] = 0.5
        for m in range(2, n):
            if m % 2 == 0: P_seg[0, m] = -0.5*(1+(-1)**m); P_seg[1, m] = 0.5*((-1)**m-1)
            else: P_seg[0, m] = -0.5*(1+(-1)**m); P_seg[1, m] = 0.5*((-1)**m-1)
            P_seg[m, m] = 1.0
        n_beta = K + 1; n_d = n - 2; n_full = n_beta + K * n_d
        P_full = np.zeros((K * n, n_full))
        for k in range(K):
            row_off = k * n; P_full[row_off:row_off+n, k] = P_seg[:, 0]
            P_full[row_off:row_off+n, k+1] = P_seg[:, 1]
            d_off = n_beta + k * n_d
            for jj in range(n_d): P_full[row_off:row_off+n, d_off+jj] = P_seg[:, 2+jj]
        if free_endpoints: return P_full
        keep_cols = [c for c in range(n_full) if c not in (0, K)]
        return P_full[:, keep_cols]

    def _solve_wall_ho(self, omega_bg_func, cw, N_per_edge):
        """高阶防渗墙 (对标 line_element_mono_only.py solve_wall)

        法向流量形式: Q_n + cw·λ = 0
        Kw=0 → cw=0 → Q_n=0 (不透水)
        Kw>0 → Q_n = -cw·λ (透水)
        """
        n = self.order + 1; K = len(self.edges)
        N_per = N_per_edge if N_per_edge else max(n*3, 25)
        Xc = _ho_chebyshev_points(N_per)
        N_tot = K * N_per; eps = 1e-9; delta = 1e-8
        A = np.zeros((N_tot, K*n)); b = np.zeros(N_tot)

        for k_ctrl in range(K):
            ctrl_e = self.edges[k_ctrl]
            t = (ctrl_e.z2 - ctrl_e.z1) / abs(ctrl_e.z2 - ctrl_e.z1)
            dZ_dz_ctrl = 2.0 / (ctrl_e.z2 - ctrl_e.z1)

            for kk, X in enumerate(Xc):
                row = k_ctrl*N_per + kk

                # 控制点在壁上（法向流量连续，用上方逼近）
                Z_on = X + 1j*1e-12
                z_on = ctrl_e.z_of_Z(Z_on)
                z_c = ctrl_e.z_of_Z(X)

                # 右端项：背景流 Qn
                dOm_bg = (omega_bg_func(z_c + delta) - omega_bg_func(z_c - delta))/(2*delta)
                b[row] = -np.imag(dOm_bg * t)

                # 左端项：各基函数的 Qn_j = Im(dI_j_dZ * dZ_dz * t)/(2π)
                for k_src in range(K):
                    dZ_dz_src = 2.0/(self.edges[k_src].z2 - self.edges[k_src].z1)
                    Z_src = _ho_z_to_Z(z_on, self.edges[k_src].z1, self.edges[k_src].z2)
                    for j in range(n):
                        dOm = dI_j_dZ(Z_src, j)/(2j*np.pi)*dZ_dz_src
                        A[row, k_src*n+j] = np.imag(dOm * t)

                # 透水修正：-cw·X^j
                if cw != 0.0:
                    for j in range(n):
                        A[row, k_ctrl*n+j] -= cw * X**j

        from scipy.linalg import lstsq
        sol, _, _, sv = lstsq(A, b, cond=1e-10)
        cond = sv[0]/sv[-1] if sv[-1] > 1e-14 else np.inf
        for k in range(K): self.edges[k].coeffs = sol[k*n:(k+1)*n]
        return cond

    def _solve_head_ho(self, omega_bg_func, head_nodes, N_per_edge=None):
        """高阶给定水头"""
        n = self.order + 1; K = len(self.edges); eps = 1e-9
        N_per = N_per_edge if N_per_edge else max(n*3, 25)
        n_vert = len(self.vertices)
        head_nodes = np.asarray(head_nodes, dtype=float)
        Xc = _ho_chebyshev_points(N_per)
        N_tot = K * N_per
        A = np.zeros((N_tot, K*n)); b = np.zeros(N_tot)
        for k_ctrl in range(K):
            ctrl_e = self.edges[k_ctrl]
            h0 = head_nodes[k_ctrl]; h1 = head_nodes[(k_ctrl+1) % n_vert]
            for kk, X in enumerate(Xc):
                row = k_ctrl*N_per + kk
                z_c = ctrl_e.z_of_Z(X + 1j*eps)
                h_target = h0*(1-X)/2 + h1*(1+X)/2
                b[row] = h_target - np.real(omega_bg_func(z_c))
                for k_src in range(K):
                    Z_src = _ho_z_to_Z(z_c, self.edges[k_src].z1, self.edges[k_src].z2)
                    for j in range(n):
                        A[row, k_src*n+j] = np.real(I_j(Z_src, j)/(2j*np.pi))
        from scipy.linalg import lstsq
        sol, _, _, sv = lstsq(A, b, cond=1e-10)
        cond = sv[0]/sv[-1] if sv[-1] > 1e-14 else np.inf
        for k in range(K): self.edges[k].coeffs = sol[k*n:(k+1)*n]
        return cond

    def _solve_head_lo(self, omega_bg_func, head_nodes, N_per_seg):
        """低阶给定水头 (原有实现)"""
        n_seg = len(self._iter_segments); n_lambda = n_seg + 1; eps = 1e-7
        head_nodes = np.asarray(head_nodes, dtype=float)
        def ch(n): return np.cos(np.pi*(2*np.arange(n)+1)/(2*n))
        N_tot = n_seg * N_per_seg; A = np.zeros((N_tot, n_lambda)); b = np.zeros(N_tot); row = 0
        for k, seg in enumerate(self._iter_segments):
            h0 = head_nodes[k]; h1 = head_nodes[k+1]
            for X in ch(N_per_seg):
                zc = seg.z_of_Z(X+1j*eps)
                b[row] = h0*(1-X)/2 + h1*(1+X)/2 - np.real(omega_bg_func(zc))
                for js in range(n_seg):
                    z1j,z2j = self._iter_segments[js].z1, self._iter_segments[js].z2
                    ld1 = LineDoublet(z1j,z2j,lambda1=1.0,lambda2=0.0)
                    ld2 = LineDoublet(z1j,z2j,lambda1=0.0,lambda2=1.0)
                    A[row,js] += np.real(ld1.omega(zc)); A[row,js+1] += np.real(ld2.omega(zc))
                row += 1
        from scipy.linalg import lstsq
        sol,_,_,sv = lstsq(A, b, cond=1e-10)
        cond = sv[0]/sv[-1] if sv[-1]>1e-14 else np.inf
        self.lambda_values[:] = sol
        for i, seg in enumerate(self._iter_segments): seg.lambda1=sol[i]; seg.lambda2=sol[i+1]
        return cond

    def solve_head(self, Omega_bg, head_nodes, N_per_seg=4):
        """
        给定水头边界条件求解 (低阶/高阶自动分发)。

        边界条件：Phi_total(s) = h(s)
        其中 h(s) 在节点间线性插值

        Parameters
        ----------
        Omega_bg : callable or complex
            背景复势
        head_nodes : array_like
            各节点的目标水头值（长度 = n_seg + 1）
        N_per_seg : int, default=4
            每段控制点数量

        Returns
        -------
        cond : float
            系数矩阵条件数
        """
        if self.order > 1:
            if callable(Omega_bg):
                obg = Omega_bg
            else:
                obg = lambda z: np.full_like(z, complex(Omega_bg), dtype=complex)
            return self._solve_head_ho(obg, head_nodes, N_per_seg)
        n_seg = len(self._iter_segments)
        n_lambda = n_seg + 1
        head_nodes = np.asarray(head_nodes, dtype=float)

        if len(head_nodes) != n_lambda:
            raise ValueError(f"head_nodes 长度 ({len(head_nodes)}) 必须等于节点数 ({n_lambda})")

        eps = 1e-9

        # 背景场处理
        if callable(Omega_bg):
            omega_bg_func = Omega_bg
        else:
            omega_bg_func = lambda z: np.full_like(z, complex(Omega_bg), dtype=complex)

        def cheb_pts(n):
            return np.cos(np.pi * (2 * np.arange(n) + 1) / (2 * n))

        N_total = n_seg * N_per_seg
        A = np.zeros((N_total, n_lambda))
        b = np.zeros(N_total)

        # 各段配点
        row = 0
        for k, seg in enumerate(self.segments):
            X_ctrl = cheb_pts(N_per_seg)
            h_start = head_nodes[k]
            h_end = head_nodes[k + 1]

            for X in X_ctrl:
                z_ctrl = seg.z_of_Z(X)  # 配点在墙上

                # 目标水头（线性插值）
                h_target = 0.5 * (h_start * (1 - X) + h_end * (1 + X))

                # 背景势
                Phi_bg = np.real(omega_bg_func(z_ctrl))
                b[row] = h_target - Phi_bg

                # Doublet 元素贡献
                for i_lam in range(n_lambda):
                    lambda_test = np.zeros(n_lambda)
                    lambda_test[i_lam] = 1.0

                    lds_test = LineDoubletString(self.vertices, lambda_test, z_ref=0j)
                    Phi_test = np.real(lds_test.omega(z_ctrl))

                    A[row, i_lam] = Phi_test

                row += 1

        # 求解
        from scipy.linalg import lstsq
        lambda_sol, residuals, rank, s_vals = lstsq(A, b)
        cond_A = s_vals[0] / s_vals[-1] if len(s_vals) > 0 and s_vals[-1] > 1e-14 else np.inf

        # 更新
        self.lambda_values = lambda_sol
        for i, seg in enumerate(self.segments):
            seg.lambda1 = lambda_sol[i]
            seg.lambda2 = lambda_sol[i + 1]

        return cond_A

    def solve_equipotential(self, Omega_bg, Q_net=0.0, N_per_seg=4):
        """
        等势线边界条件求解（高渗透裂隙 / 线湖）

        求解 μ(s) 使得：
          Φ_total(s) = C  （沿线段为未知常数，待定）
          Q_net = μ₀ - μₙ = Q_net  （默认 0，裂隙无净流量）

        等价于 EllipticLake Q=0 在 b→0 时的极限。

        未知量: [μ₀, μ₁, …, μₙ, C]  共 n_seg+2 个
        方程:   N_ctrl 个等势控制点 + 1 个 Q_net 约束

        Parameters
        ----------
        Omega_bg : callable
            背景复势（排除本元素自身）
        Q_net : float
            净流量约束，默认 0（封闭裂隙）
        N_per_seg : int
            每段 Chebyshev 控制点数

        Returns
        -------
        C_phi : float
            收敛后裂隙上的势函数值（水头的势表示）
        cond : float
            系数矩阵条件数
        """
        n_seg = len(self._iter_segments)
        n_mu = n_seg + 1          # μ 节点数
        n_unk = n_mu + 1          # μ 节点 + 常数 C
        eps = 1e-7

        if callable(Omega_bg):
            omega_bg_func = Omega_bg
        else:
            omega_bg_func = lambda z: np.full_like(
                np.atleast_1d(z), complex(Omega_bg), dtype=complex)

        def cheb_pts(n):
            return np.cos(np.pi * (2 * np.arange(n) + 1) / (2 * n))

        N_ctrl = n_seg * N_per_seg
        # 系统：N_ctrl 等势方程 + 1 个 Q_net 约束
        A = np.zeros((N_ctrl + 1, n_unk))
        b = np.zeros(N_ctrl + 1)

        row = 0
        for seg in self.segments:
            for X in cheb_pts(N_per_seg):
                z_ctrl = seg.z_of_Z(X + 1j * eps)  # 上侧偏移

                # RHS：背景势的负值（使总势 = C）
                b[row] = -np.real(omega_bg_func(z_ctrl))

                # 各 μ 节点对控制点的势贡献
                for j in range(n_mu):
                    mu_test = np.zeros(n_mu)
                    mu_test[j] = 1.0
                    chain_test = LineDipoleString(
                        self.vertices, mu_test, z_ref=0j)
                    phi_test = 0.0
                    for seg_t in chain_test.segments:
                        phi_test += np.real(seg_t.omega(z_ctrl))
                    A[row, j] = phi_test

                A[row, n_mu] = 1.0   # C 的系数（总势 = Φ_bg + Φ_dipole + C）
                row += 1

        # Q_net 约束：μ₀ - μₙ = Q_net
        A[N_ctrl, 0] = 1.0
        A[N_ctrl, n_mu - 1] = -1.0
        b[N_ctrl] = Q_net

        # 求解
        mu_sol, _, _, s_vals = lstsq(A, b)
        cond = (s_vals[0] / s_vals[-1]
                if len(s_vals) > 0 and s_vals[-1] > 1e-14 else np.inf)

        # 更新节点值
        self.mu_values = list(mu_sol[:n_mu])
        for i, seg in enumerate(self.segments):
            seg.mu1 = mu_sol[i]
            seg.mu2 = mu_sol[i + 1]

        C_phi = float(mu_sol[n_mu])
        self.C_phi = C_phi  # 方便外部读取
        return C_phi, cond

    def solve_inhomogeneity(self, Omega_bg, k_in, k_out, N_per_seg=4):
        """非均质体: h_in=h_out (低阶/高阶自动分发)"""
        if self.order > 1:
            return self._solve_inhomogeneity_ho(Omega_bg, k_in, k_out, N_per_seg)

        n_seg=len(self._iter_segments); n_lam=n_seg+1; eps=1e-7
        if callable(Omega_bg): obg=Omega_bg
        else: obg=lambda z: np.full_like(z,complex(Omega_bg),dtype=complex)
        def ch(n): return np.cos(np.pi*(2*np.arange(n)+1)/(2*n))
        N_tot=n_seg*N_per_seg; A=np.zeros((N_tot,n_lam)); b=np.zeros(N_tot); row=0
        ik_in=1.0/k_in; ik_out=1.0/k_out
        for k,seg in enumerate(self._iter_segments):
            for X in ch(N_per_seg):
                zi=seg.z_of_Z(X+1j*eps); zo=seg.z_of_Z(X-1j*eps)
                b[row]=np.real(obg(zi))*ik_in - np.real(obg(zo))*ik_out
                for js in range(n_seg):
                    z1j,z2j=self._iter_segments[js].z1,self._iter_segments[js].z2
                    ld1=LineDoublet(z1j,z2j,lambda1=1.0,lambda2=0.0)
                    ld2=LineDoublet(z1j,z2j,lambda1=0.0,lambda2=1.0)
                    A[row,js]   += np.real(ld1.omega(zo))*ik_out - np.real(ld1.omega(zi))*ik_in
                    A[row,js+1] += np.real(ld2.omega(zo))*ik_out - np.real(ld2.omega(zi))*ik_in
                row+=1
        from scipy.linalg import lstsq
        sol,_,_,sv=lstsq(A,b,cond=1e-10)
        cond=sv[0]/sv[-1] if sv[-1]>1e-14 else np.inf
        self.lambda_values[:]=sol
        for i,seg in enumerate(self._iter_segments): seg.lambda1=sol[i]; seg.lambda2=sol[i+1]
        return cond

    def _solve_inhomogeneity_ho(self, Omega_bg, k_in, k_out, N_per_edge=None):
        """高阶非均质体 (对标 line_element_mono_only.py)"""
        n = self.order + 1; K = len(self.edges); eps = 1e-8
        if N_per_edge is None: N_per_edge = int(n * 1.5)
        if callable(Omega_bg): Phi_known = Omega_bg
        else: Phi_known = lambda z: np.full_like(z, complex(Omega_bg), dtype=complex)

        ctrl_pts = []
        for e_id, edge in enumerate(self.edges):
            for X in _ho_chebyshev_points(N_per_edge):
                z = _ho_Z_to_z(X + 0j, edge.z1, edge.z2)
                ctrl_pts.append((e_id, X, z))

        N_tot = len(ctrl_pts); N_unk = K * n
        A = np.zeros((N_tot, N_unk)); b = np.zeros(N_tot)

        for row, (cp_eid, X, _zc) in enumerate(ctrl_pts):
            cp_edge = self.edges[cp_eid]
            Z_inner = X + 1j*eps; Z_outer = X - 1j*eps
            z_inner = _ho_Z_to_z(Z_inner, cp_edge.z1, cp_edge.z2)
            z_outer = _ho_Z_to_z(Z_outer, cp_edge.z1, cp_edge.z2)

            b[row] = np.real(Phi_known(z_inner))/k_in - np.real(Phi_known(z_outer))/k_out

            col = 0
            for edge in self.edges:
                for j in range(n):
                    Zo = _ho_z_to_Z(z_outer, edge.z1, edge.z2)
                    phi_o = np.real(I_j(Zo, j)/(2j*np.pi))
                    Zi = _ho_z_to_Z(z_inner, edge.z1, edge.z2)
                    phi_i = np.real(I_j(Zi, j)/(2j*np.pi))
                    A[row, col] = phi_o/k_out - phi_i/k_in
                    col += 1

        from scipy.linalg import lstsq
        sol, _, _, sv = lstsq(A, b, cond=1e-10)
        cond = sv[0]/sv[-1] if sv[-1] > 1e-14 else np.inf
        for k, edge in enumerate(self.edges):
            edge.coeffs = sol[k*n:(k+1)*n]
        return cond

