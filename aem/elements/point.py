"""Point elements for AEM-LAB: wells and head-specified wells."""

import numpy as np
from aem.geometry import AnisotropyTransform

class Well:
    """点汇 / 点源"""

    def __init__(self, x, y, Q, z_ref):
        self.z0 = complex(x, y)
        self.Q = Q
        self.z_ref = z_ref

    def omega(self, z):
        return -self.Q / (2 * np.pi) * np.log(
            (z - self.z0) / (self.z_ref - self.z0))


# ============================================================
# Part 6b: 定水头井 (specified-head well)
# ============================================================
class HeadSpecifiedWell:
    """
    定水头井：井壁 r_w 处水头 = head（指定），Q 未知，由全局线性系统求解。

    复势 (与普通 Well 相同)：
        Ω = -Q/(2π) ln((z - z₀)/(z_ref - z₀))

    边界条件：
        Φ(z₀ + r_w) = head_to_phi(head)
    """

    def __init__(self, x, y, head, r_w, z_ref):
        self.z0 = complex(x, y)
        self.head = head
        self.r_w = r_w
        self.Q = 0.0
        self.z_ref = z_ref
        # 控制点：井壁圆周采样（用于平均匹配）
        n_pts = 16
        theta = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        self.z_ctrl = self.z0 + r_w * np.exp(1j * theta)

    def omega(self, z):
        return -self.Q / (2 * np.pi) * np.log(
            (z - self.z0) / (self.z_ref - self.z0))


# ============================================================
# Part 6c: 各向异性井 (Fitts 2006) — 精确近井解
# ============================================================

class AnisotropicWell:
    """
    Fitts (2006) 各向异性域井流的精确解析解。

    朴素做法（坐标变换 + 标准 Well）在远场正确，但井壁为圆时
    不满足定水头条件——物理圆的井壁在 z_hat 空间中变成椭圆。

    本类使用 Joukowski 保形映射将椭圆井壁映射到单位圆，
    再施加标准对数势，从而在物理井壁上精确满足定水头条件。

    复势（z_hat 空间）：
        ζ = (z - z_w) * e^{-iβ}                       旋转到主轴
        ζ_hat = Re(ζ) + i*Im(ζ)*α                    拉伸为等效各向同性
        χ = (ζ_hat + √(ζ_hat² - c²)) / (r_w·(α+1))   Joukowski 映射
        Ω = Q/(2π) · ln(χ / χ_ref)                    标准井流复势

    其中 α = √(K1/K2)，c² = r_w²·(α²-1)。
    远场 (|ζ_hat| >> r_w): χ ≈ ζ_hat/(r_w·(α+1))，退化为朴素解。

    Parameters
    ----------
    x, y : float — 井中心物理坐标
    Q : float — 井流量（正=抽水）
    r_w : float — 井半径（物理圆）
    transform : AnisotropyTransform — 子域各向异性变换
    z_ref : complex — 参考点（z_hat 空间）
    """

    def __init__(self, x, y, Q, r_w, transform, z_ref):
        self.z_phys = complex(x, y)
        self.Q = float(Q)
        self.r_w = float(r_w)
        self.transform = transform
        self.z_ref_hat = transform.z_to_hat(complex(z_ref))
        # 在 z_hat 空间预计算
        self.z_hat_w = transform.z_to_hat(self.z_phys)
        self.alpha = transform.ratio              # √(K1/K2)
        self.scale = r_w * (self.alpha + 1.0)     # a_major + b_minor
        self.c2_foci = r_w**2 * abs(self.alpha**2 - 1.0)  # 焦距² (正值)
        # α>1: 椭圆沿虚轴拉长 → 焦点在虚轴 → √(d² + c²)
        # α<1: 椭圆沿实轴拉长 → 焦点在实轴 → √(d² - c²)
        self._alpha_gt_1 = self.alpha >= 1.0
        # 参考点
        d_ref = self.z_ref_hat - self.z_hat_w
        self.chi_ref = self._chi(d_ref)
        # 退化检测
        self._isotropic = transform.is_isotropic()
        # 兼容绘图（物理坐标）
        self.z0 = self.z_phys

    def _chi(self, d):
        """Joukowski 映射: 从 z_hat 空间（相对井中心）到单位圆外部。

        α≥1 (焦点在虚轴): χ = (d + √(d² + c²)) / scale
        α<1 (焦点在实轴): χ = (d + √(d² - c²)) / scale

        修正: 选取使 |χ| ≥ 1 的平方根分支（外域映射）。
        """
        if self._alpha_gt_1:
            s = np.sqrt(d**2 + self.c2_foci)
        else:
            s = np.sqrt(d**2 - self.c2_foci)
        chi_plus = (d + s) / self.scale
        chi_minus = (d - s) / self.scale
        # 外域映射要求 |χ| ≥ 1；选取满足条件的根
        if np.ndim(chi_plus) == 0:
            return chi_plus if abs(chi_plus) >= abs(chi_minus) else chi_minus
        mask = np.abs(chi_plus) >= np.abs(chi_minus)
        return np.where(mask, chi_plus, chi_minus)

    def omega(self, z_hat):
        """z_hat 空间点 z_hat 处的复势（与其他元素约定一致：接收 z_hat）。

        Subdomain.omega() 已将物理 z 转换为 z_hat，所有 solver 元素统一
        在 z_hat 空间运算。Q>0=抽水, Ω 增加。
        """
        if self._isotropic:
            return -self.Q / (2 * np.pi) * np.log(
                (z_hat - self.z_phys) / (self.z_ref_hat))
        d = z_hat - self.z_hat_w
        chi = self._chi(d)
        return -self.Q / (2 * np.pi) * np.log(chi / self.chi_ref)


# ============================================================
# Part 6d: 各向异性定水头井 (Fitts 2006 + HeadSpecifiedWell)
# ============================================================
class AnisotropicHeadWell:
    """各向异性定水头井 — Joukowski 映射 + Q 未知。

    与 AnisotropicWell 相同的共形映射保证井壁为精确等势面。
    Q 未知，由全局线性系统求解（与 HeadSpecifiedWell 相同接口）。

    Parameters
    ----------
    x, y : float — 井中心物理坐标
    head : float — 指定水头
    r_w : float — 井半径（物理圆）
    transform : AnisotropyTransform
    z_ref : complex — 参考点（物理坐标）
    """

    def __init__(self, x, y, head, r_w, transform, z_ref):
        self.z_phys = complex(x, y)
        self.head = float(head)
        self.r_w = float(r_w)
        self.Q = 0.0  # unknown, solved by system
        self.transform = transform
        self.z_ref_phys = complex(z_ref)
        self.z_ref_hat = transform.z_to_hat(self.z_ref_phys)

        self.z_hat_w = transform.z_to_hat(self.z_phys)
        self.alpha = transform.ratio
        self.scale = r_w * (self.alpha + 1.0)
        self.c2_foci = r_w**2 * abs(self.alpha**2 - 1.0)
        self._alpha_gt_1 = self.alpha >= 1.0

        d_ref = self.z_ref_hat - self.z_hat_w
        self.chi_ref = self._chi(d_ref)

        # 控制点：|χ|=1 上均匀采样 → 映射回 z_hat 空间（井壁椭圆）
        n_pts = 12
        theta = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        chi_ctrl = np.exp(1j * theta)
        d_ctrl = self._chi_inverse(chi_ctrl)
        self.z_ctrl = self.z_hat_w + d_ctrl

        # 兼容绘图
        self.z0 = self.z_phys

    def _chi(self, d):
        """d → χ（Joukowski 逆映射）。"""
        if self._alpha_gt_1:
            s = np.sqrt(d**2 + self.c2_foci)
        else:
            s = np.sqrt(d**2 - self.c2_foci)
        chi_plus = (d + s) / self.scale
        chi_minus = (d - s) / self.scale
        if np.ndim(chi_plus) == 0:
            return chi_plus if abs(chi_plus) >= abs(chi_minus) else chi_minus
        mask = np.abs(chi_plus) >= np.abs(chi_minus)
        return np.where(mask, chi_plus, chi_minus)

    def _chi_inverse(self, chi):
        """χ → d（Joukowski 正映射）— |χ|=1 映射到椭圆井壁。"""
        # d = scale/2·χ ∓ c²/(2·scale·χ)   (α≥1: -; α<1: +)
        term = self.c2_foci / (2 * self.scale * chi)
        if self._alpha_gt_1:
            return self.scale / 2 * chi - term
        else:
            return self.scale / 2 * chi + term

    def omega(self, z_hat):
        """z_hat 空间复势（Q 未知，由线性系统求解后更新）。"""
        d = z_hat - self.z_hat_w
        chi = self._chi(d)
        return -self.Q / (2 * np.pi) * np.log(chi / self.chi_ref)

