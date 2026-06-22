"""AEM-LAB solver classes — unified, subdomain, multi-subdomain, and multi-layer solvers."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.linalg import lstsq
import warnings

from aem.geometry import (
    JoukowskiMapping, AnisotropyTransform,
    _check_circle_circle, _check_point_ellipse, _check_circle_ellipse,
    _check_ellipse_ellipse, _check_point_in_polygon, _segments_cross,
    _check_circle_polygon, _check_ellipse_polygon, _check_polygon_polygon,
)
from aem.elements.area import (
    CircularLake, EllipticLake, ImpermeableEllipse,
    EllipticalInhomogeneity, EllipticalPond,
    PolygonAreaSink, MultiQuadricAreaSink,
)
from aem.elements.line import (
    LineSink, LineSinkString, LineDipole, LineDoublet,
    LineDipoleString, LineDoubletString,
    I_j, dI_j_dZ, _ho_z_to_Z,
)
from aem.elements.point import (
    Well, HeadSpecifiedWell, AnisotropicWell, AnisotropicHeadWell,
)

class UnifiedAEMSolver:
    """
    统一求解器：圆形湖 + 椭圆湖 + 不透水椭圆 + 非均质体 + 井。

    物理参数：
      k  — 渗透系数
      T  — 含水层厚度（默认 1）
      b  — 底板高程（默认 0）
      势函数与水头的关系（Strack 统一势）：
        Φ = ½k(h-b)²              ,  h ≤ b+T  (无压)
        Φ = kT(h-b) - ½kT²        ,  h > b+T  (承压)

    混合迭代 (§8.16.2 + §8.21.1 + Bandilla 2007)：
      阶段1：显式求解所有含 Q 元素的排放量（线性方程组）
      阶段2：逐元素更新各项系数（Cauchy 积分 + 边界条件）
      阶段3：更新全局常数 C（参考点水头约束）
    """

    def __init__(self, uniform_flow_Q0=0.0, uniform_flow_angle=0.0,
                 k=1.0, T=1.0, b=0.0, x_ref=1e6, y_ref=0.0):
        """
        Parameters
        ----------
        uniform_flow_Q0 : float — 均匀流强度 Q₀
        uniform_flow_angle : float — 均匀流方向角 (radians)
        k : float — 渗透系数
        T : float — 含水层厚度（默认 1.0）
        b : float — 含水层底板高程（默认 0.0）
        x_ref, y_ref : float — 参考点坐标
        """
        self.Q0 = uniform_flow_Q0
        self.angle = uniform_flow_angle
        self.k = k
        self.T = T
        self.b = b
        self.z_ref = complex(x_ref, y_ref)

        self.circular_lakes = []
        self.elliptic_lakes = []
        self.impermeable = []
        self.inhomogeneities = []
        self.ponds = []
        self.line_sinks = []
        self.line_dipoles = []
        self.line_dipole_strings = []   # equipotential 模式的完整对象列表
        self.line_doublets = []  # 新增：线双偶极列表
        self.line_doublet_strings = []  # 新增：完整 doublet 对象列表（用于迭代更新）
        self.wells = []
        self.head_wells = []
        self.poly_areasinks = []
        self.multi_quadric_area_sinks = []

        self.C = 0.0
        self.h_ref = None

    # ── 添加元素 ──────────────────────────────────────────

    def add_circular_lake(self, x, y, radius, head=None, Q=None, order=10):
        """
        添加圆形湖泊。

        两种模式（互斥）：
          - head 给定 → bc_type='head'（默认）：定水头，求解 Q
          - Q 给定    → bc_type='flux'       ：定流量，收敛后计算水头

        Parameters
        ----------
        x, y : float — 圆心坐标
        radius : float — 半径
        head : float or None — 目标水头
        Q : float or None — 给定流量
        order : int — 级数截断阶数

        Returns
        -------
        CircularLake 对象
        """
        lake = CircularLake(x, y, radius, head=head, Q=Q, order=order)
        self.circular_lakes.append(lake)
        return lake

    def add_elliptic_lake(self, z_c, a, b, phi, head=None, Q=None, order=10):
        """
        添加椭圆湖泊。

        两种模式（互斥）：
          - head 给定 → bc_type='head'（默认）：定水头，求解 Q
          - Q 给定    → bc_type='flux'       ：定流量，收敛后计算水头

        Parameters
        ----------
        z_c : complex — 椭圆中心
        a, b : float — 半长轴 / 半短轴
        phi : float — 长轴与 x 轴夹角 (radians)
        head : float or None — 目标水头
        Q : float or None — 给定流量
        order : int — 级数截断阶数

        Returns
        -------
        EllipticLake 对象
        """
        lake = EllipticLake(z_c, a, b, phi, head=head, Q=Q, order=order)
        self.elliptic_lakes.append(lake)
        return lake

    def add_impermeable_ellipse(self, z_c, a, b, phi, order=10):
        elem = ImpermeableEllipse(z_c, a, b, phi, order)
        self.impermeable.append(elem)
        return elem

    def add_inhomogeneity(self, z_c, a, b, phi, k_in, k_out, order=10):
        elem = EllipticalInhomogeneity(z_c, a, b, phi, k_in, k_out, order)
        self.inhomogeneities.append(elem)
        return elem

    def add_elliptical_pond(self, z_c, a, b, phi=0.0, N=0.0):
        """添加椭圆形池塘（给定入渗量元素，§8.22）。

        Parameters
        ----------
        z_c : complex — 椭圆中心
        a, b : float — 半长轴 / 半短轴
        phi : float — 长轴与 x 轴夹角 (radians)
        N : float — 入渗强度（正为补给）
        """
        pond = EllipticalPond(z_c, a, b, phi, N)
        self.ponds.append(pond)
        return pond

    def add_polygon_area_sink(self, vertices, gamma=0.0):
        """添加多边形面汇 (§8.26 area-sink in polygon)。

        多边形内部均匀抽取/入渗，强度 γ₀ 已知，无待定系数；远场等效井
        Q = γ₀ · A。顶点逆时针排列（内部位于每条边的左侧）；若给定顺时针，
        构造时自动反转。

        Parameters
        ----------
        vertices : sequence of complex — 多边形顶点 [z₁, z₂, …, z_n]
        gamma : float — 区域内常数抽取率 γ₀ （正 = 抽水，负 = 入渗补给）

        Returns
        -------
        PolygonAreaSink 对象
        """
        pas = PolygonAreaSink(vertices, gamma=gamma)
        self.poly_areasinks.append(pas)
        return pas

    def add_multi_quadric_area_sink(self, vertices, basis_points):
        """添加多二次曲面面积汇 (Strack & Janković 1999)。

        多边形内变强度抽取率，用 RBF 基函数插值。系数由 MultiLayerSolver
        在迭代过程中通过 fit() 更新。

        Parameters
        ----------
        vertices : sequence of complex — 多边形顶点
        basis_points : list of (x,y) — RBF 基函数中心

        Returns
        -------
        MultiQuadricAreaSink 对象
        """
        mq = MultiQuadricAreaSink(vertices, basis_points)
        self.multi_quadric_area_sinks.append(mq)
        return mq

    def add_line_sink(self, z1, z2, sigma=0.0, order=0):
        """添加线汇 (§8.23.7)。

        Parameters
        ----------
        z1, z2 : complex — 线段两端点
        sigma : float — 强度（0阶时使用）
        order : int — 展开阶数（0=常强度，≥1=高阶）

        Returns
        -------
        ls : LineSink — 创建的线汇对象
        """
        ls = LineSink(z1, z2, mode='strength', sigma=sigma, order=order)
        self.line_sinks.append(ls)
        return ls

    def add_line_sink_head(self, z1, z2, head):
        """添加定水头线汇 (§8.23.8)。线段中心处水头=head，σ 未知。"""
        ls = LineSink(z1, z2, mode='head', head=head)
        self.line_sinks.append(ls)
        return ls

    def add_line_sink_resistance(self, z1, z2, phi_stream, width, c):
        """添加定阻力线汇 (§8.23.9)。

        σ = (b/(k c φ₀))·(Φ_a - Φ₀) 由水头差与阻力共同决定。

        Parameters
        ----------
        z1, z2 : complex — 线段两端点
        phi_stream : float — 溪流水头 φ₀
        width : float — 溪床宽度 b
        c : float — 溪床阻力 c
        """
        lam = width / (self.k * c * phi_stream)
        ls = LineSink(z1, z2, mode='resistance',
                      phi_stream=phi_stream, lam=lam, width=width)
        self.line_sinks.append(ls)
        return ls

    def add_line_sink_partial(self, z1, z2, phi_stream,
                              width, depth, H_aquifer=None):
        """添加部分贯入线汇 (§8.23.10)。

        Parameters
        ----------
        z1, z2 : complex — 线段两端点
        phi_stream : float — 溪流水头 φ₀
        width : float — 溪床宽度 b
        depth : float — 贯入深度 d (0 < d < H)
        H_aquifer : float or None — 含水层厚度 H（默认 self.T）
        """
        if H_aquifer is None:
            H_aquifer = self.T
        ls = LineSink(z1, z2, mode='partial',
                      phi_stream=phi_stream,
                      width=width, depth=depth, H_aquifer=H_aquifer)
        # 在求解时 compute_lambda_partial(k) 动态计算 lam
        self.line_sinks.append(ls)
        return ls

    def add_line_sink_string(self, vertices, mode='strength', **kwargs):
        """添加首尾相连的组合线汇（polyline）。

        自动从 (n+1) 个顶点构造 n 段 LineSink，全部登记进求解器。

        Parameters
        ----------
        vertices : sequence of complex — 顶点列表 [z₀, z₁, ..., z_n]，长度 ≥ 2
        mode : str — 'strength' / 'head' / 'resistance' / 'partial'
        **kwargs : 段参数。可为：
            - 标量：所有段共用该值
            - 长度 n 的列表：逐段指定
            - 长度 n+1 的列表（对 head / phi_stream）：节点值 → 段中心取均值

        用法示例
        --------
        # 4 段首尾相连的定水头河道
        chain = solver.add_line_sink_string(
            [z0, z1, z2, z3, z4], mode='head',
            head=[h0, h1, h2, h3, h4])     # 5 节点值，内部取均值
        # 4 段定阻力溪流
        chain = solver.add_line_sink_string(
            verts, mode='resistance',
            phi_stream=phi0, width=5.0, c=2.0)
        # 部分贯入
        chain = solver.add_line_sink_string(
            verts, mode='partial',
            phi_stream=phi0, width=5.0, depth=4.0, H_aquifer=20.0)

        Returns
        -------
        LineSinkString 对象（含 segments 列表、总流量等）。
        """
        # 对 resistance 模式，若传入 c 需转换为 lam
        if mode == 'resistance':
            if 'lam' not in kwargs and 'c' in kwargs:
                c = np.asarray(kwargs.pop('c'), dtype=float)
                width = np.asarray(kwargs.get('width'), dtype=float)
                phi_stream = np.asarray(kwargs.get('phi_stream'), dtype=float)
                kwargs['lam'] = width / (self.k * c * phi_stream)
        # 对 partial 模式，默认用 solver 的 T 作为 H_aquifer
        if mode == 'partial':
            if 'H_aquifer' not in kwargs or kwargs.get('H_aquifer') is None:
                kwargs['H_aquifer'] = self.T

        chain = LineSinkString(vertices, mode=mode, **kwargs)
        for seg in chain.segments:
            self.line_sinks.append(seg)
        return chain

    # ── 线偶极 (§8.24) ─────────────────────────────────────
    def add_line_dipole(self, z1, z2, mu1=0.0, mu2=0.0):
        """添加线偶极元素 (§8.24)。

        μ₁, μ₂ 为端点偶极密度（= 流函数跳跃 Ψ⁺-Ψ⁻）。
        线偶极不抽净流量，远场按 1/Z 衰减。

        Parameters
        ----------
        z1, z2 : complex — 线段两端点
        mu1    : float   — 起点 z₁ 处偶极密度
        mu2    : float   — 终点 z₂ 处偶极密度

        Returns
        -------
        LineDipole 对象
        """
        ld = LineDipole(z1, z2, mu1=mu1, mu2=mu2)
        self.line_dipoles.append(ld)
        return ld

    def add_line_dipole_from_linesink(self, z1, z2, sigma, mu_0=None):
        """由等效线汇强度构造线偶极 (§8.25)。

        使用 §8.549：Ω_ld = Ω_ls + 端点井；默认 mu_0=σL/2 使 μ₂=0，
        仅起点处保留 μ₁=σL 的单一分支割线（图 8.53 方案）。
        """
        ld = LineDipole.from_linesink(z1, z2, sigma, mu_0=mu_0)
        self.line_dipoles.append(ld)
        return ld

    def add_line_dipole_string(self, vertices, mu_values=None,
                               add_tail_wells=False,
                               mode='passive', **bc_params):
        """添加首尾相连的线偶极串 (§8.25 Figure 8.51 / 8.53)。

        Parameters
        ----------
        vertices  : sequence of complex — n+1 个顶点
        mu_values : sequence of float or None
            passive 模式下的初始节点偶极密度；其他模式初始化为零
        add_tail_wells : bool
            passive 模式下有效：自动添加端点井
        mode : str
            'passive'       — μ 直接给定（默认）
            'equipotential' — 求解 μ 使线段为等势面（高渗透裂隙/线湖）
                              bc_params: Q_net (默认0), N_per_seg (默认4)
        **bc_params
            mode='equipotential': Q_net, N_per_seg

        Returns
        -------
        LineDipoleString 对象
        """
        n_verts = len(list(vertices))
        if mode == 'passive':
            if mu_values is None:
                raise ValueError("mode='passive' 需要提供 mu_values")
            chain = LineDipoleString(vertices, mu_values,
                                     add_tail_wells=add_tail_wells,
                                     z_ref=self.z_ref)
        else:
            # 主动模式：初始化为零，迭代中求解
            chain = LineDipoleString(vertices, np.zeros(n_verts),
                                     z_ref=self.z_ref)
            chain.mode = mode
            chain.bc_params = bc_params

        for seg in chain.segments:
            self.line_dipoles.append(seg)
        for w in getattr(chain, 'end_wells', []):
            self.wells.append(w)

        if not hasattr(self, 'line_dipole_strings'):
            self.line_dipole_strings = []
        self.line_dipole_strings.append(chain)

        return chain

    def add_line_doublet_string(self, vertices, lambda_values=None,
                                mode='passive', closed=None,
                                target_seg_length=None, order=1, **bc_params):
        """添加线双偶极串，自动细分长段至 target_seg_length。

        Parameters
        ----------
        vertices : sequence of complex
        lambda_values : sequence of float, optional
        mode : str
            'passive' | 'wall' | 'head' | 'inhomogeneity'
        closed : bool or None
        target_seg_length : float or None
            None=自动 (高阶inf, 低阶12), 数值=手动指定, inf=关闭
        order : int, default=1
            单项式阶数。order=1=线性基, order>=2=高阶
        **bc_params : dict
        """
        if target_seg_length is None:
            target_seg_length = np.inf if order > 1 else 12.0
        # 检测闭合
        if closed is None:
            closed = (len(vertices) >= 3 and
                      abs(vertices[0] - vertices[-1]) < 1e-12)
        if closed and abs(vertices[0] - vertices[-1]) < 1e-12:
            vertices = list(vertices[:-1])

        # 自动细分
        if np.isfinite(target_seg_length):
            result = [vertices[0]]
            n = len(vertices)
            loop_end = n if closed else n - 1
            for i in range(loop_end):
                z1 = vertices[i]
                z2 = vertices[(i + 1) % n]
                L = abs(z2 - z1)
                n_sub = max(1, int(np.ceil(L / target_seg_length)))
                for j in range(1, n_sub + 1):
                    result.append(z1 + (z2 - z1) * j / n_sub)
            vertices = result

            # head_nodes 也需要插值细分
            if mode == 'head' and 'head_nodes' in bc_params:
                hn_raw = np.asarray(bc_params['head_nodes'])
                t_raw = np.linspace(0, 1, len(hn_raw))
                t_new = np.linspace(0, 1, len(vertices))
                bc_params = dict(bc_params)
                bc_params['head_nodes'] = np.interp(t_new, t_raw, hn_raw)

        if mode == 'passive':
            if lambda_values is None:
                lambda_values = np.zeros(len(vertices))
            chain = LineDoubletString(vertices, lambda_values, z_ref=self.z_ref, order=order)
        else:
            n_verts = len(vertices)
            chain = LineDoubletString(vertices, np.zeros(n_verts), z_ref=self.z_ref, order=order)
            chain.mode = mode
            chain.bc_params = bc_params

        for seg in chain._iter_segments:
            self.line_doublets.append(seg)

        if not hasattr(self, 'line_doublet_strings'):
            self.line_doublet_strings = []
        self.line_doublet_strings.append(chain)

        return chain

    def add_well(self, x, y, Q):
        well = Well(x, y, Q, self.z_ref)
        self.wells.append(well)

    def add_head_well(self, x, y, head, r_w=0.1):
        well = HeadSpecifiedWell(x, y, head, r_w, self.z_ref)
        self.head_wells.append(well)
        return well

    def set_reference_head(self, h_ref):
        self.h_ref = h_ref

    # ── 相交检测 ──────────────────────────────────────────

    def check_all_intersections(self, n_pts=180, clearance=1e-8, verbose=True):
        """
        检测所有面积元（圆形湖、椭圆湖、不透水椭圆、非均质体、椭圆池塘、
        多边形面汇）之间的相交情况，并按物理可叠加性分级：

          - [INTERSECT] 物理上无效：与不透水椭圆 / 非均质体 任意相交
            （前者违反 Q_n=0；后者 k 跳跃与 Poisson 源耦合无解析解）
          - [INFO]      物理上可叠加，但提示用户注意：
            多边形面汇 ∩ 多边形面汇 / 椭圆池塘 / 圆形湖 / 椭圆湖

        Parameters
        ----------
        n_pts : int — 椭圆 / 圆周边界采样点数
        clearance : float — 最小容许间隙
        verbose : bool — 是否打印结果

        Returns
        -------
        intersections : list of (name_a, name_b) — **仅** WARN 级（INTERSECT）
        """
        # 收集所有面积元素：(类型名, 索引, 几何形状, 对象)
        # geom: 'circle'  -> 圆形湖
        #       'ellipse' -> 椭圆系（湖/不透水/非均质/池塘）
        #       'polygon' -> 多边形面汇
        elements = []
        for i, lake in enumerate(self.circular_lakes):
            elements.append(('圆形湖', i, 'circle', lake))
        for i, lake in enumerate(self.elliptic_lakes):
            elements.append(('椭圆湖', i, 'ellipse', lake))
        for i, elem in enumerate(self.impermeable):
            elements.append(('不透水椭圆', i, 'ellipse', elem))
        for i, elem in enumerate(self.inhomogeneities):
            elements.append(('非均质体', i, 'ellipse', elem))
        for i, elem in enumerate(self.ponds):
            elements.append(('椭圆池塘', i, 'ellipse', elem))
        for i, elem in enumerate(self.poly_areasinks):
            elements.append(('多边形面汇', i, 'polygon', elem))

        # 物理上 "硬冲突" 的类型组合（任一方为不透水椭圆 / 非均质体）
        hard_types = {'不透水椭圆', '非均质体'}

        intersections = []    # WARN 级
        infos = []            # INFO 级

        for idx_a in range(len(elements)):
            for idx_b in range(idx_a + 1, len(elements)):
                type_a, i_a, geom_a, obj_a = elements[idx_a]
                type_b, i_b, geom_b, obj_b = elements[idx_b]

                # 几何相交检测：按 (geom_a, geom_b) 派发
                pair = tuple(sorted([geom_a, geom_b]))
                hit = False
                if pair == ('circle', 'circle'):
                    hit = _check_circle_circle(
                        obj_a.z0, obj_a.R, obj_b.z0, obj_b.R, clearance)
                elif pair == ('circle', 'ellipse'):
                    if geom_a == 'circle':
                        hit = _check_circle_ellipse(
                            obj_a.z0, obj_a.R, obj_b.map, n_pts, clearance)
                    else:
                        hit = _check_circle_ellipse(
                            obj_b.z0, obj_b.R, obj_a.map, n_pts, clearance)
                elif pair == ('ellipse', 'ellipse'):
                    hit = _check_ellipse_ellipse(
                        obj_a.map, obj_b.map, n_pts)
                elif pair == ('circle', 'polygon'):
                    if geom_a == 'circle':
                        hit = _check_circle_polygon(
                            obj_a.z0, obj_a.R, obj_b.vertices,
                            n_pts, clearance)
                    else:
                        hit = _check_circle_polygon(
                            obj_b.z0, obj_b.R, obj_a.vertices,
                            n_pts, clearance)
                elif pair == ('ellipse', 'polygon'):
                    if geom_a == 'ellipse':
                        hit = _check_ellipse_polygon(
                            obj_a.map, obj_b.vertices, n_pts)
                    else:
                        hit = _check_ellipse_polygon(
                            obj_b.map, obj_a.vertices, n_pts)
                elif pair == ('polygon', 'polygon'):
                    hit = _check_polygon_polygon(
                        obj_a.vertices, obj_b.vertices)

                if not hit:
                    continue

                name_a = f'{type_a}{i_a + 1}'
                name_b = f'{type_b}{i_b + 1}'
                # 判定严重程度
                is_hard = (type_a in hard_types) or (type_b in hard_types)
                if is_hard:
                    intersections.append((name_a, name_b))
                    if verbose:
                        print(f'  [INTERSECT] {name_a} <-> {name_b}  '
                              f'(物理冲突：不透水/非均质体内禁止源汇)')
                else:
                    infos.append((name_a, name_b))
                    if verbose:
                        print(f'  [INFO]      {name_a} <-> {name_b}  '
                              f'(物理可叠加：γ/N 在重叠区线性相加)')

        if verbose:
            if not intersections and not infos:
                print('  [OK] No intersections detected among area elements')
            else:
                msg = []
                if intersections:
                    msg.append(f'{len(intersections)} hard intersection(s)')
                if infos:
                    msg.append(f'{len(infos)} soft overlap(s)')
                print('  [SUMMARY] ' + ', '.join(msg))

        return intersections

    # ── 分量复势 ──────────────────────────────────────────

    def omega_uniform(self, z):
        W0 = self.Q0 * np.exp(-1j * self.angle)
        return -W0 * z

    def omega_wells(self, z):
        omega = np.zeros_like(z, dtype=complex)
        for w in self.wells:
            omega += w.omega(z)
        for w in self.head_wells:
            omega += w.omega(z)
        return omega

    def _safe_eval_circular(self, lake, z):
        """在圆外安全求值圆形湖复势。"""
        dist = np.abs(z - lake.z0)
        mask_out = dist >= lake.R * (1 - 1e-10)
        z_safe = np.where(mask_out, z,
                          lake.z0 + lake.R * np.exp(1j * np.angle(z - lake.z0 + 1e-20)))
        return lake.omega_outside(z_safe, self.z_ref)

    def _safe_eval_elliptic(self, elem, z):
        """在椭圆外安全求值。"""
        mask_out = elem.map.is_outside(z)
        z_safe = np.where(mask_out, z, elem.map.z_c)
        return elem.omega_outside(z_safe, self.z_ref)

    def omega_circular_lakes(self, z, exclude=None):
        omega = np.zeros_like(z, dtype=complex)
        for i, lake in enumerate(self.circular_lakes):
            if i == exclude:
                continue
            omega += self._safe_eval_circular(lake, z)
        return omega

    def omega_elliptic_lakes(self, z, exclude=None):
        omega = np.zeros_like(z, dtype=complex)
        for i, lake in enumerate(self.elliptic_lakes):
            if i == exclude:
                continue
            omega += self._safe_eval_elliptic(lake, z)
        return omega

    def omega_impermeable(self, z, exclude=None):
        omega = np.zeros_like(z, dtype=complex)
        for i, elem in enumerate(self.impermeable):
            if i == exclude:
                continue
            omega += self._safe_eval_elliptic(elem, z)
        return omega

    def omega_inhomogeneities(self, z, exclude=None):
        omega = np.zeros_like(z, dtype=complex)
        for i, elem in enumerate(self.inhomogeneities):
            if i == exclude:
                continue
            omega += elem.omega(z, self.z_ref)
        return omega

    def omega_ponds(self, z, exclude=None):
        omega = np.zeros_like(z, dtype=complex)
        for i, elem in enumerate(self.ponds):
            if i == exclude:
                continue
            omega += elem.omega(z, self.z_ref)
        return omega

    def omega_line_sinks(self, z, exclude=None):
        omega = np.zeros_like(z, dtype=complex)
        for i, ls in enumerate(self.line_sinks):
            if i == exclude:
                continue
            omega += ls.omega(z)
        return omega

    def omega_line_dipoles(self, z, exclude=None):
        omega = np.zeros_like(z, dtype=complex)
        for i, ld in enumerate(self.line_dipoles):
            if i == exclude:
                continue
            omega += ld.omega(z)
        return omega

    def omega_line_doublets(self, z, exclude=None):
        """线双偶极总复势（对偶于 line-dipole）"""
        omega = np.zeros_like(z, dtype=complex)
        for i, ldb in enumerate(self.line_doublets):
            if i == exclude:
                continue
            omega += ldb.omega(z)
        return omega

    def omega_poly_areasinks(self, z, exclude=None):
        """多边形面汇 §8.26 总复势（自动区分内外）。"""
        omega = np.zeros_like(z, dtype=complex)
        for i, pas in enumerate(self.poly_areasinks):
            if i == exclude:
                continue
            omega += pas.omega(z, self.z_ref)
        return omega

    def phi_mq_areasinks(self, z):
        """多二次曲面面积汇特解势 Φ_E（纯实数，内部有定义，外部为 0）。"""
        z = np.asarray(z, dtype=complex)
        phi = np.zeros_like(z, dtype=float)
        for mq in self.multi_quadric_area_sinks:
            phi += mq.potential(z.real, z.imag)
        return phi

    def omega_all_elements(self, z,
                           exclude_circ=None,
                           exclude_ellip=None,
                           exclude_impermeable=None,
                           exclude_inhomo=None,
                           exclude_pond=None,
                           exclude_line_sink=None,
                           exclude_line_dipole=None,
                           exclude_line_doublet=None,
                           exclude_poly_areasink=None):
        # MQ area sink contribution is real-valued (particular solution to ∇²Φ=γ)
        # — ponytail: add as real component, no stream function needed for head
        omega = (self.omega_circular_lakes(z, exclude=exclude_circ)
                + self.omega_elliptic_lakes(z, exclude=exclude_ellip)
                + self.omega_impermeable(z, exclude=exclude_impermeable)
                + self.omega_inhomogeneities(z, exclude=exclude_inhomo)
                + self.omega_ponds(z, exclude=exclude_pond)
                + self.omega_line_sinks(z, exclude=exclude_line_sink)
                + self.omega_line_dipoles(z, exclude=exclude_line_dipole)
                + self.omega_line_doublets(z, exclude=exclude_line_doublet)
                + self.omega_poly_areasinks(z, exclude=exclude_poly_areasink))
        # ponytail: add real-valued MQ particular solution
        if self.multi_quadric_area_sinks:
            omega = omega + self.phi_mq_areasinks(z)
        return omega

    def phi_total(self, z):
        """计算总势函数 Φ = ℜΩ + Φ_E (MQ area sink particular solution)。"""
        z = np.asarray(z, dtype=complex)
        omega = (self.omega_uniform(z)
                 + self.omega_wells(z)
                 + self.omega_all_elements(z)
                 + self.C)
        return np.real(omega)

    # ── Φ ↔ h 转换（Strack 承压-无压统一势）─────────────────

    def head_to_phi(self, h, k=None):
        """
        水头 h → 势函数 Φ（Strack 统一势）。

            Φ = ½k(h-b)²              ,  h ≤ b+T  (无压)
            Φ = kT(h-b) - ½kT²        ,  h > b+T  (承压)

        Parameters
        ----------
        h : float or ndarray — 水头值
        k : float or None — 渗透系数，None 则使用全局 self.k

        Returns
        -------
        phi : float or ndarray — 对应的势函数值
        """
        if k is None:
            k = self.k
        phi_c = 0.5 * k * self.T * self.T
        h = np.asarray(h)
        phi = np.where(h <= self.b + self.T,
                       0.5 * k * (h - self.b)**2,
                       k * self.T * (h - self.b) - phi_c)
        return phi.item() if phi.ndim == 0 else phi

    def phi_to_head(self, phi, k=None):
        """
        势函数 Φ → 水头 h（逆变换）。

            h = b + √(2Φ/k)            ,  Φ ≤ ½kT²  (无压)
            h = b + (Φ + ½kT²)/(kT)    ,  Φ > ½kT²  (承压)

        Parameters
        ----------
        phi : float or ndarray — 势函数值
        k : float or None — 渗透系数，None 则使用全局 self.k

        Returns
        -------
        h : float or ndarray — 对应的水头值
        """
        if k is None:
            k = self.k
        phi_c = 0.5 * k * self.T * self.T
        phi = np.asarray(phi)
        h = np.where(phi <= phi_c,
                     self.b + np.sqrt(np.maximum(2.0 * phi / k, 0.0)),
                     self.b + (phi + phi_c) / (k * self.T))
        return h.item() if h.ndim == 0 else h

    def _get_local_k(self, z):
        """
        获取各点的局部渗透系数。

        非均质体内部使用 k_in，外部使用全局 k。
        若点同时落入多个非均质体（不应出现），取第一个匹配的 k_in。

        Parameters
        ----------
        z : complex or ndarray — 待求点坐标

        Returns
        -------
        k_local : ndarray — 与 z 同形的局部 k 值
        """
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        k_local = np.full(z.shape, self.k, dtype=float)
        for elem in self.inhomogeneities:
            mask_inside = ~elem.map.is_outside(z)
            if np.any(mask_inside):
                k_local[mask_inside] = elem.k_in
        return k_local

    def head_total(self, z):
        """计算总水头 h（通过 Φ → h 转换，非均质体内部使用 k_in）。"""
        phi = self.phi_total(z)
        k_local = self._get_local_k(z)
        # 逐点用对应 k 转换（处理 k 非均匀的情况）
        phi_arr = np.atleast_1d(np.asarray(phi))
        k_arr = np.atleast_1d(np.asarray(k_local))
        h_arr = np.empty_like(phi_arr)
        unique_k = np.unique(k_arr)
        if len(unique_k) == 1:
            h_arr = self.phi_to_head(phi_arr, k=unique_k[0])
        else:
            for uk in unique_k:
                mask = (k_arr == uk)
                h_arr[mask] = self.phi_to_head(phi_arr[mask], k=uk)
        return h_arr.item() if h_arr.ndim == 0 else h_arr

    # ── 所有 "湖" 类元素（含 Q 项）的辅助方法 ────────────

    def _all_lakes(self):
        """返回 (圆形湖列表, 椭圆湖列表)。"""
        return self.circular_lakes, self.elliptic_lakes

    def _lake_count(self):
        return (len(self.circular_lakes) + len(self.elliptic_lakes)
                + len(self.head_wells))

    def _get_lake_Q(self, idx):
        return self._get_unknownQ(idx)

    # ── 统一索引：圆形湖 → 椭圆湖 → 定水头井 ────────────

    def _get_unknownQ(self, idx):
        nc = len(self.circular_lakes)
        ne = len(self.elliptic_lakes)
        if idx < nc:
            return self.circular_lakes[idx].Q
        if idx < nc + ne:
            return self.elliptic_lakes[idx - nc].Q
        return self.head_wells[idx - nc - ne].Q

    def _set_unknownQ(self, idx, val):
        nc = len(self.circular_lakes)
        ne = len(self.elliptic_lakes)
        if idx < nc:
            self.circular_lakes[idx].Q = val
        elif idx < nc + ne:
            self.elliptic_lakes[idx - nc].Q = val
        else:
            self.head_wells[idx - nc - ne].Q = val

    def _get_unknownQ_head(self, idx):
        nc = len(self.circular_lakes)
        ne = len(self.elliptic_lakes)
        if idx < nc:
            return self.circular_lakes[idx].head
        if idx < nc + ne:
            return self.elliptic_lakes[idx - nc].head
        return self.head_wells[idx - nc - ne].head

    def _get_unknownQ_ctrl(self, idx):
        """返回该未知量边界控制点 z_bnd。"""
        nc = len(self.circular_lakes)
        ne = len(self.elliptic_lakes)
        if idx < nc:
            return self.circular_lakes[idx].z_ctrl
        if idx < nc + ne:
            return self.elliptic_lakes[idx - nc].z_ctrl
        return self.head_wells[idx - nc - ne].z_ctrl

    # ── Cauchy 积分 (Taylor 系数) ─────────────────────────

    def _cauchy_circular(self, m_idx, Nc):
        lake = self.circular_lakes[m_idx]
        z_bnd, theta = lake.z_ctrl, lake.theta_ctrl
        omega_other = (self.omega_uniform(z_bnd) + self.omega_wells(z_bnd)
                       + self.omega_all_elements(z_bnd, exclude_circ=m_idx) + self.C)
        n_pts = len(theta)
        dtheta = 2 * np.pi / n_pts
        a0 = np.sum(omega_other) * dtheta / (2 * np.pi)
        Phi = np.real(omega_other)
        a_mn = np.zeros(Nc, dtype=complex)
        for n in range(1, Nc + 1):
            a_mn[n - 1] = np.sum(Phi * np.exp(-1j * n * theta)) * dtheta / np.pi
        return a0, a_mn

    def _cauchy_elliptic_lake(self, m_idx, Nc):
        lake = self.elliptic_lakes[m_idx]
        z_bnd, theta = lake.z_ctrl, lake.theta_ctrl
        omega_other = (self.omega_uniform(z_bnd) + self.omega_wells(z_bnd)
                       + self.omega_all_elements(z_bnd, exclude_ellip=m_idx) + self.C)
        n_pts = len(theta)
        dtheta = 2 * np.pi / n_pts
        a0 = np.sum(omega_other) * dtheta / (2 * np.pi)
        Phi = np.real(omega_other)
        a_mn = np.zeros(Nc, dtype=complex)
        for j in range(1, Nc + 1):
            a_mn[j - 1] = np.sum(Phi * np.exp(-1j * j * theta)) * dtheta / np.pi
        return a0, a_mn

    def _cauchy_impermeable(self, m_idx, Nc):
        """(§8.420)：使用虚部积分。"""
        elem = self.impermeable[m_idx]
        z_bnd, theta = elem.z_ctrl, elem.theta_ctrl
        omega_other = (self.omega_uniform(z_bnd) + self.omega_wells(z_bnd)
                       + self.omega_all_elements(z_bnd, exclude_impermeable=m_idx) + self.C)
        n_pts = len(theta)
        dtheta = 2 * np.pi / n_pts
        a0 = np.sum(omega_other) * dtheta / (2 * np.pi)
        Psi = np.imag(omega_other)
        a_mn = np.zeros(Nc, dtype=complex)
        for j in range(1, Nc + 1):
            a_mn[j - 1] = -1j * np.sum(Psi * np.exp(-1j * j * theta)) * dtheta / np.pi
        return a0, a_mn

    def _cauchy_inhomogeneity(self, m_idx, Nc):
        elem = self.inhomogeneities[m_idx]
        z_bnd, theta = elem.z_ctrl, elem.theta_ctrl
        omega_other = (self.omega_uniform(z_bnd) + self.omega_wells(z_bnd)
                       + self.omega_all_elements(z_bnd, exclude_inhomo=m_idx) + self.C)
        n_pts = len(theta)
        dtheta = 2 * np.pi / n_pts
        a0 = np.sum(omega_other) * dtheta / (2 * np.pi)
        Phi = np.real(omega_other)
        a_mn = np.zeros(Nc, dtype=complex)
        for j in range(1, Nc + 1):
            a_mn[j - 1] = np.sum(Phi * np.exp(-1j * j * theta)) * dtheta / np.pi
        return a0, a_mn

    # ── 阶段1：通量控制 — 显式求解 Q_m (Bandilla 2007) ──

    def _solve_fluxes_direct(self):
        """
        构建线性系统 A·Q = rhs，统一处理：圆形湖、椭圆湖、定水头井。

        支持两种边界条件：
          - bc_type='head' (默认): 定水头 → Q 未知，参与线性系统求解
          - bc_type='flux'        : 定流量 → Q 已知，贡献移入 RHS

        圆形湖 n:  A_{mn} = mean(ln|(z-z_n)/(z_ref-z_n)|) / (2π)
        椭圆湖 n:  A_{mn} = mean(ln|χ_n(z)/χ_{n0}|) / (2π)    (§8.417)
        定水头井 n: 以 -1/(2π)·ln|...| (Well.omega 中的负号) 为 Q 项核
        """
        nc = len(self.circular_lakes)
        ne = len(self.elliptic_lakes)
        nw = len(self.head_wells)
        M_total = nc + ne + nw
        if M_total == 0:
            return

        # ── 区分已知 Q 和未知 Q 元素 ──
        # 圆形湖和椭圆湖可能有 bc_type='flux'（Q 已知），定水头井总是未知 Q
        is_unknown = np.ones(M_total, dtype=bool)
        for i in range(nc):
            if getattr(self.circular_lakes[i], 'bc_type', 'head') == 'flux':
                is_unknown[i] = False
        for i in range(ne):
            if getattr(self.elliptic_lakes[i], 'bc_type', 'head') == 'flux':
                is_unknown[nc + i] = False
        # head_wells 始终是未知 Q

        unknown_idx = np.where(is_unknown)[0]
        M_unknown = len(unknown_idx)
        known_idx = np.where(~is_unknown)[0]

        # ── 保存当前 Q 值 ──
        old_Q = [self._get_unknownQ(i) for i in range(M_total)]

        # ── 构建完整影响矩阵 A_full (M_total × M_total) ──
        # A_full[m, n] = Q_n=1 时在边界 m 上产生的平均势
        A_full = np.zeros((M_total, M_total))
        for m_idx in range(M_total):
            z_bnd = self._get_unknownQ_ctrl(m_idx)
            for n_idx in range(M_total):
                if n_idx < nc:
                    lake_n = self.circular_lakes[n_idx]
                    vals = np.log(np.abs((z_bnd - lake_n.z0)
                                         / (self.z_ref - lake_n.z0)))
                    A_full[m_idx, n_idx] = np.mean(vals) / (2 * np.pi)
                elif n_idx < nc + ne:
                    lake_n = self.elliptic_lakes[n_idx - nc]
                    chi_n = lake_n.chi(z_bnd)
                    chi_n0 = lake_n.chi(self.z_ref)
                    vals = np.log(np.abs(chi_n / chi_n0))
                    A_full[m_idx, n_idx] = np.mean(vals) / (2 * np.pi)
                else:
                    well_n = self.head_wells[n_idx - nc - ne]
                    if isinstance(well_n, AnisotropicHeadWell):
                        chi_n = well_n._chi(z_bnd - well_n.z_hat_w)
                        vals = np.log(np.abs(chi_n / well_n.chi_ref))
                    else:
                        vals = np.log(np.abs((z_bnd - well_n.z0)
                                             / (self.z_ref - well_n.z0)))
                    A_full[m_idx, n_idx] = -np.mean(vals) / (2 * np.pi)

        if M_unknown == 0:
            # 全部是定流量元素：无需求解线性系统
            return

        # ── 构建约化系统（仅对未知 Q 元素建立方程）──
        # RHS[m] = Φ_target[m] - mean(Φ_without_unknown_Q[m])
        # 其中 Φ_without_unknown_Q = 均匀流 + 井 + 所有非Q元素 + 已知Q贡献 + C
        A = np.zeros((M_unknown, M_unknown))
        rhs = np.zeros(M_unknown)

        for i, m_idx in enumerate(unknown_idx):
            z_bnd = self._get_unknownQ_ctrl(m_idx)

            # 清零所有 Q，再恢复已知 Q
            for j in range(M_total):
                self._set_unknownQ(j, 0.0)
            for j in known_idx:
                self._set_unknownQ(j, old_Q[j])

            # 计算背景场（含已知 Q 的贡献，不含未知 Q）
            omega_star = (self.omega_uniform(z_bnd) + self.omega_wells(z_bnd)
                          + self.omega_all_elements(z_bnd) + self.C)

            # 恢复所有 Q
            for j in range(M_total):
                self._set_unknownQ(j, old_Q[j])

            # 右端项：目标势 - 背景势均值
            rhs[i] = (self.head_to_phi(self._get_unknownQ_head(m_idx))
                      - np.mean(np.real(omega_star)))

            # 约化矩阵：仅未知 Q 之间的交叉影响
            for j, n_idx in enumerate(unknown_idx):
                A[i, j] = A_full[m_idx, n_idx]

        # ── 求解约化系统 ──
        try:
            Q_vec, _, _, _ = lstsq(A, rhs)
            for i, m_idx in enumerate(unknown_idx):
                self._set_unknownQ(m_idx, Q_vec[i])
        except Exception:
            pass

    def _compute_flux_heads(self):
        """
        对所有 bc_type='flux' 的圆形湖和椭圆湖，由边界总势均值计算水头。

        原理：定流量湖的 Q 已知，α 系数在迭代中已收敛。
        边界上总势 Φ_total = Φ_uniform + Φ_wells + ΣΦ_elements + Σ(Q·log_kernel) + C
        在收敛状态下应为常数（等势面），取其均值作为势函数值，再转换为水头。
        """
        for lake in self.circular_lakes:
            if getattr(lake, 'bc_type', 'head') == 'flux':
                phi_bnd = self.phi_total(lake.z_ctrl)
                lake.head = self.phi_to_head(np.mean(phi_bnd))

        for lake in self.elliptic_lakes:
            if getattr(lake, 'bc_type', 'head') == 'flux':
                phi_bnd = self.phi_total(lake.z_ctrl)
                lake.head = self.phi_to_head(np.mean(phi_bnd))

    # ── 阶段2-3：系数更新 + 常数 C ────────────────────────

    def _update_all_coefficients(self):
        """逐元素更新系数，返回最大变化量。"""
        max_delta = 0.0

        for m_idx, lake in enumerate(self.circular_lakes):
            old = lake.alpha.copy()
            _, a_mn = self._cauchy_circular(m_idx, lake.N)
            lake.update_coefficients(a_mn)
            max_delta = max(max_delta, np.max(np.abs(lake.alpha - old)))

        for m_idx, lake in enumerate(self.elliptic_lakes):
            old = lake.alpha.copy()
            _, a_mn = self._cauchy_elliptic_lake(m_idx, lake.N)
            lake.update_coefficients(a_mn)
            max_delta = max(max_delta, np.max(np.abs(lake.alpha - old)))

        for m_idx, elem in enumerate(self.impermeable):
            old = elem.alpha.copy()
            _, a_mn = self._cauchy_impermeable(m_idx, elem.N)
            elem.update_coefficients(a_mn)
            max_delta = max(max_delta, np.max(np.abs(elem.alpha - old)))

        for m_idx, elem in enumerate(self.inhomogeneities):
            old = elem.alpha.copy()
            old_a0 = elem.alpha_0
            a0, a_mn = self._cauchy_inhomogeneity(m_idx, elem.N)
            elem.update_coefficients(a0, a_mn)
            max_delta = max(max_delta,
                            np.max(np.abs(elem.alpha - old)),
                            np.abs(elem.alpha_0 - old_a0))

        # 更新 LineDoublet 系数（主动模式）
        for lds in self.line_doublet_strings:
            if not hasattr(lds, 'mode') or lds.mode == 'passive':
                continue

            old_lambdas = lds.lambdas.copy()
            is_ho = (lds.order > 1)

            # 构建背景场（排除自身）
            def make_bg_func(_lds):
                def omega_bg_excl(z):
                    if is_ho:
                        saved = [e.coeffs.copy() for e in _lds.edges]
                        for e in _lds.edges: e.coeffs[:] = 0.0
                    else:
                        saved = [(s.lambda1, s.lambda2) for s in _lds.segments]
                        for s in _lds.segments: s.lambda1 = s.lambda2 = 0.0
                    bg = (self.omega_uniform(z) + self.omega_wells(z)
                          + self.omega_all_elements(z))
                    if is_ho:
                        for e, s in zip(_lds.edges, saved): e.coeffs[:] = s
                    else:
                        for s, (l1, l2) in zip(_lds.segments, saved):
                            s.lambda1 = l1; s.lambda2 = l2
                    return bg
                return omega_bg_excl
            omega_bg_excluding_self = make_bg_func(lds)

            # 根据模式求解
            if lds.mode == 'wall':
                bc = lds.bc_params
                lds.solve_wall(omega_bg_excluding_self,
                              K_aq=bc.get('K_aq', 1.0),
                              Kw=bc.get('Kw', 0.0),
                              Dw=bc.get('Dw', 1.0),
                              N_per_seg=bc.get('N_per_seg', 4))
            elif lds.mode == 'head':
                bc = lds.bc_params
                lds.solve_head(omega_bg_excluding_self,
                              head_nodes=bc['head_nodes'],
                              N_per_seg=bc.get('N_per_seg', 4))
            elif lds.mode == 'inhomogeneity':
                bc = lds.bc_params
                lds.solve_inhomogeneity(omega_bg_excluding_self,
                                       k_in=bc['k_in'],
                                       k_out=bc['k_out'],
                                       N_per_seg=bc.get('N_per_seg', 4))

            delta = np.max(np.abs(lds.lambdas - old_lambdas))
            max_delta = max(max_delta, delta)

        # 更新 LineDipoleString 系数（equipotential 模式）
        for lds in getattr(self, 'line_dipole_strings', []):
            if not hasattr(lds, 'mode') or lds.mode != 'equipotential':
                continue

            old_mus = np.array(lds.mu_values)

            def omega_bg_excl(z, _lds=lds):
                # 临时清零自身
                saved = [(s.mu1, s.mu2) for s in _lds.segments]
                for s in _lds.segments:
                    s.mu1 = s.mu2 = 0.0
                bg = (self.omega_uniform(z) + self.omega_wells(z)
                      + self.omega_all_elements(z))
                for s, (m1, m2) in zip(_lds.segments, saved):
                    s.mu1, s.mu2 = m1, m2
                return bg

            bc = lds.bc_params
            lds.solve_equipotential(
                omega_bg_excl,
                Q_net=bc.get('Q_net', 0.0),
                N_per_seg=bc.get('N_per_seg', 4))

            delta = np.max(np.abs(np.array(lds.mu_values) - old_mus))
            max_delta = max(max_delta, delta)

        return max_delta

    def _update_constant_C(self):
        if self.h_ref is not None:
            phi_ref = np.real(self.omega_uniform(self.z_ref)
                              + self.omega_wells(self.z_ref)
                              + self.omega_all_elements(self.z_ref))
            self.C = self.head_to_phi(self.h_ref) - phi_ref

    # ── 线汇求解：处理 head / resistance / partial 三种未知模式 ──
    def _solve_line_sinks(self):
        """
        混合处理 0阶和高阶 LineSink 的边界条件求解。

        0阶（order=0）：
          沿用原有全局线性系统，联合求解所有 σ 和常数 C。

        高阶（order>0）：
          每个元素独立用 overspecification（Chebyshev 控制点 + lstsq），
          背景场排除自身贡献，逐元素 Gauss-Seidel 扫描。

        head:       Σ Λ_mj σ_j + C = Φ_m - Φ_bg               (§8.508, 0阶)
                    Re[Ω_line_sink] + C = Φ_target at ctrl pts  (高阶)
        resistance: σ_m = λ·(Σ Λ_mj σ_j + C + g_m - Φ_0^m)    (§8.522)
        partial:    同 resistance
        """
        all_unknown = [i for i, ls in enumerate(self.line_sinks)
                       if ls.mode != 'strength']
        if not all_unknown:
            return

        # ── 分组：0阶 vs 高阶 ──
        idx_0 = [i for i in all_unknown if self.line_sinks[i].order == 0]
        idx_ho = [i for i in all_unknown if self.line_sinks[i].order > 0]

        # ============================================================
        # 0阶：原有全局线性系统
        # ============================================================
        if idx_0:
            n = len(idx_0)
            has_C = self.h_ref is not None
            z_ctrl = np.array([self.line_sinks[i].z_center for i in idx_0])
            z_all = np.concatenate([z_ctrl, [self.z_ref]]) if has_C else z_ctrl

            old_sigmas = [self.line_sinks[i].sigma for i in idx_0]
            old_C = self.C
            for i in idx_0:
                self.line_sinks[i].sigma = 0.0
            self.C = 0.0
            omega_bg = (self.omega_uniform(z_all) + self.omega_wells(z_all)
                        + self.omega_all_elements(z_all))
            phi_bg = np.real(omega_bg)
            for k, i in enumerate(idx_0):
                self.line_sinks[i].sigma = old_sigmas[k]
            self.C = old_C

            M_ctrl = len(z_all)
            Lam = np.zeros((M_ctrl, n))
            for m in range(M_ctrl):
                for j, ij in enumerate(idx_0):
                    Lam[m, j] = self.line_sinks[ij].Lambda_ls(z_all[m]).item()

            ntot = n + (1 if has_C else 0)
            A = np.zeros((ntot, ntot))
            rhs = np.zeros(ntot)
            for m, im in enumerate(idx_0):
                ls = self.line_sinks[im]
                if ls.mode == 'head':
                    A[m, :n] = Lam[m, :]
                    if has_C:
                        A[m, n] = 1.0
                    rhs[m] = self.head_to_phi(ls.head) - phi_bg[m]
                else:
                    lam = (ls.compute_lambda_partial(self.k)
                           if ls.mode == 'partial' else ls.lam)
                    A[m, :n] = -lam * Lam[m, :]
                    A[m, m] += 1.0
                    if has_C:
                        A[m, n] = -lam
                    rhs[m] = lam * (phi_bg[m] - self.head_to_phi(ls.phi_stream))

            if has_C:
                A[n, :n] = Lam[n, :]
                A[n, n] = 1.0
                rhs[n] = self.head_to_phi(self.h_ref) - phi_bg[n]

            try:
                sol, _, _, _ = lstsq(A, rhs)
                for k, i in enumerate(idx_0):
                    self.line_sinks[i].sigma = float(sol[k])
                if has_C:
                    self.C = float(sol[n])
            except Exception:
                pass

        # ============================================================
        # 高阶：逐元素 Gauss-Seidel
        # ============================================================
        for idx in idx_ho:
            ls = self.line_sinks[idx]

            # 构造排除自身的背景场
            saved_coeffs = ls.coeffs.copy() if hasattr(ls, 'coeffs') else None
            saved_Q = (ls.Q_start, ls.Q_end)
            if saved_coeffs is not None:
                ls.coeffs[:] = 0.0
            ls.Q_start = 0.0
            ls.Q_end = 0.0

            def omega_bg_fn(z):
                return (self.omega_uniform(z) + self.omega_wells(z)
                        + self.omega_all_elements(z))

            if saved_coeffs is not None:
                ls.coeffs[:] = saved_coeffs
            ls.Q_start, ls.Q_end = saved_Q

            if ls.mode == 'head':
                # 固定 C 求解 coeffs（纯 dipole 基，Q=0）
                # 端点井（Strack 8.549）不纳入矩阵——试验表明
                # 纳入会恶化条件数。独立 solve_head() 支持完整关系。
                phi_target = self.head_to_phi(ls.head)
                Nc = max(3*(ls.order+1), 15)
                Xc = np.cos((2*np.arange(1,Nc+1)-1)*np.pi/(2*Nc))
                eps = 1e-9
                zc_arr = np.array([ls.z_mid + ls.half_vec*(X+1j*eps) for X in Xc])
                A = np.zeros((Nc, ls.order+1))
                for i, z_ci in enumerate(zc_arr):
                    Z = ls.Z(z_ci)
                    for j in range(ls.order+1):
                        A[i,j] = np.real(I_j(Z,j))/(2*np.pi)
                bv = phi_target - np.real(omega_bg_fn(zc_arr) + self.C)
                sol,*_ = np.linalg.lstsq(A,bv,rcond=1e-10)
                ls.coeffs[:] = sol
                ls.Q_start = 0.0; ls.Q_end = 0.0
            elif ls.mode in ('resistance', 'partial'):
                lam = (ls.compute_lambda_partial(self.k)
                       if ls.mode == 'partial' else ls.lam)
                phi_stream = self.head_to_phi(ls.phi_stream)
                ls.solve_resistance(omega_bg_fn, phi_stream, lam,
                                    N_control=max(3 * (ls.order + 1), 15))

    # ── 主求解 ────────────────────────────────────────────

    def solve(self, max_iter=200, tol=1e-6, verbose=True):
        if self.h_ref is not None:
            self._update_constant_C()

        history = []

        for it in range(1, max_iter + 1):
            old_sigma = [ls.sigma for ls in self.line_sinks
                         if ls.mode != 'strength']
            self._solve_fluxes_direct()
            self._solve_line_sinks()
            max_delta = self._update_all_coefficients()
            # 线汇 σ 变化也纳入收敛判据
            new_sigma = [ls.sigma for ls in self.line_sinks
                         if ls.mode != 'strength']
            if old_sigma:
                d_ls = max(abs(a - b) for a, b in zip(new_sigma, old_sigma))
                max_delta = max(max_delta, d_ls)
            self._update_constant_C()
            # 每轮更新定流量湖的水头（用于 verbose 输出）
            self._compute_flux_heads()
            history.append(max_delta)

            if verbose and (it <= 10 or it % 20 == 0):
                # 定水头元素：报告 Q
                Q_vals = [self._get_lake_Q(i) for i in range(self._lake_count())]
                Q_str = ', '.join(f'{q:.3f}' for q in Q_vals)
                # 定流量元素：报告计算水头
                flux_info = []
                for lake in self.circular_lakes:
                    if getattr(lake, 'bc_type', 'head') == 'flux':
                        flux_info.append(f'圆湖(Q={lake.Q:.3f},h={lake.head:.4f})')
                for lake in self.elliptic_lakes:
                    if getattr(lake, 'bc_type', 'head') == 'flux':
                        flux_info.append(f'椭湖(Q={lake.Q:.3f},h={lake.head:.4f})')
                extra = ' | ' + ' '.join(flux_info) if flux_info else ''
                print(f"  迭代 {it:4d} | Δ_max = {max_delta:.2e} | Q = [{Q_str}]{extra}")

            if max_delta < tol:
                if verbose:
                    print(f"\n✅ 收敛！共 {it} 次迭代，最终残差 = {max_delta:.2e}")
                break
        else:
            if verbose:
                print(f"\n⚠️ 达到最大迭代 {max_iter}，最终残差 = {max_delta:.2e}")

        # 最终更新定流量湖的水头
        self._compute_flux_heads()

        return history

    # ── 边界误差检验 ──────────────────────────────────────

    def check_boundary_error(self):
        print("\n── 边界误差检验 ──")
        for i, lake in enumerate(self.circular_lakes):
            hb = self.head_total(lake.z_ctrl)
            dh_boundary = np.max(hb) - np.min(hb)
            if getattr(lake, 'bc_type', 'head') == 'flux':
                # 定流量：报告给定 Q、计算水头、等势性误差
                print(f"  圆形湖 {i+1} [定流量]: Q给定={lake.Q:.4f} "
                      f"h计算={lake.head:.4f} dh(等势性)={dh_boundary:.4e}")
            else:
                e = hb - lake.head
                print(f"  圆形湖 {i+1} [定水头]: h目标={lake.head:.4f} "
                      f"dh={dh_boundary:.4f} "
                      f"max|h_cal-h_set|={np.max(np.abs(e)):.4e} Q={lake.Q:.4f}")
        for i, lake in enumerate(self.elliptic_lakes):
            hb = self.head_total(lake.z_ctrl)
            dh_boundary = np.max(hb) - np.min(hb)
            if getattr(lake, 'bc_type', 'head') == 'flux':
                print(f"  椭圆湖 {i+1} [定流量]: Q给定={lake.Q:.4f} "
                      f"h计算={lake.head:.4f} dh(等势性)={dh_boundary:.4e}")
            else:
                e = hb - lake.head
                print(f"  椭圆湖 {i+1} [定水头]: h目标={lake.head:.4f} "
                      f"dh={dh_boundary:.4f} "
                      f"max|h_cal-h_set|={np.max(np.abs(e)):.4e} Q={lake.Q:.4f}")
        for i, elem in enumerate(self.impermeable):
            omega_tot = (self.omega_uniform(elem.z_ctrl)
                         + self.omega_wells(elem.z_ctrl)
                         + self.omega_all_elements(elem.z_ctrl)
                         + self.C)
            psi = np.imag(omega_tot)
            print(f"  不透水椭圆 {i+1}: dΨ={np.max(psi)-np.min(psi):.4e}")
        for i, elem in enumerate(self.inhomogeneities):
            print(f"  非均质体 {i+1}: k_in/k_out={elem.k_in/elem.k_out:.3f} μ={elem.mu:.4f}")
        for i, elem in enumerate(self.ponds):
            # 边界点 + 外法线方向
            z_bnd, _ = elem.map.boundary_points(64)
            L_char = 0.5 * (elem.map.a + elem.map.b)
            eps = 1e-4 * L_char
            # 椭圆边界外法线：n̂ = (b cosθ, a sinθ)/|...| 在局部系 → 统一用梯度方向
            # 用 Joukowski 映射：|∂z/∂χ| 方向沿径向，所以 (z_bnd - z_c) 并非法向
            # 严格法向：对边界参数 z(θ)=z_c + e^{iφ}(a cosθ + i b sinθ)，
            #   切向 t = e^{iφ}(-a sinθ + i b cosθ)，法向 n = -i·t/|t|
            a, b_ = elem.map.a, elem.map.b
            theta = np.linspace(0, 2*np.pi, len(z_bnd), endpoint=False)
            tang = elem.map.rot * (-a * np.sin(theta) + 1j * b_ * np.cos(theta))
            n_hat = -1j * tang / (np.abs(tang) + 1e-30)
            # 评估点：两侧各取两层，做单侧差分
            z_o1 = z_bnd + 1.0 * eps * n_hat
            z_o2 = z_bnd + 2.0 * eps * n_hat
            z_i1 = z_bnd - 1.0 * eps * n_hat
            z_i2 = z_bnd - 2.0 * eps * n_hat
            phi_o1 = self.phi_total(z_o1)
            phi_o2 = self.phi_total(z_o2)
            phi_i1 = self.phi_total(z_i1)
            phi_i2 = self.phi_total(z_i2)
            # 势连续性（同一边界点两侧 ε 偏移的值应趋于相等）
            jump_phi = np.max(np.abs(phi_o1 - phi_i1))
            # 法向流量连续性 Q_n = -∂Φ/∂n（单侧差分）
            qn_out = -(phi_o2 - phi_o1) / eps
            qn_in  = -(phi_i1 - phi_i2) / eps
            jump_qn = np.max(np.abs(qn_out - qn_in))
            print(f"  椭圆池塘 {i+1}: N={elem.N:.4g} Q={elem.Q:.4f}  "
                  f"max|ΔΦ|={jump_phi:.3e}  max|ΔQn|={jump_qn:.3e}")
        for i, w in enumerate(self.head_wells):
            hb = self.head_total(w.z_ctrl)
            e = hb - w.head
            print(f"  定水头井 {i+1}: h目标={w.head:.4f} r_w={w.r_w:.3g} "
                  f"max|h_cal-h_set|={np.max(np.abs(e)):.4e} Q={w.Q:.4f}")
        for i, ls in enumerate(self.line_sinks):
            tag = {'strength': '定强度', 'head': '定水头',
                   'resistance': '定阻力', 'partial': '部分贯入'}[ls.mode]
            Q_tot = ls.sigma * ls.L
            info = f"σ={ls.sigma:+.4g} L={ls.L:.2f} Q=σL={Q_tot:+.3f}"
            if ls.mode == 'head':
                phi_c = self.phi_total(np.atleast_1d(ls.z_center))[0]
                h_c = self.phi_to_head(phi_c)
                info += f"  h_c_目标={ls.head:.4f} h_c_算={h_c:.4f}"
            elif ls.mode in ('resistance', 'partial'):
                info += f"  φ_stream={ls.phi_stream:.4f}"
            print(f"  线汇 {i+1} [{tag}]: {info}")
        for i, ld in enumerate(self.line_dipoles):
            Q_net = ld.mu1 - ld.mu2
            sig = ld.sigma_equiv
            print(f"  线偶极 {i+1}: μ₁={ld.mu1:+.4g} μ₂={ld.mu2:+.4g} "
                  f"L={ld.L:.2f} σ_eq={sig:+.4g} "
                  f"Q_net=μ₁-μ₂={Q_net:+.3f}")
        for i, pas in enumerate(self.poly_areasinks):
            print(f"  多边形面汇 {i+1}: n={pas.n} γ={pas.gamma:+.4g} "
                  f"A={pas.A:.2f} Q=γ·A={pas.Q:+.3f}")

        # ── LineDoublet 边界误差检验 ──
        for i, lds in enumerate(getattr(self, 'line_doublet_strings', [])):
            mode = getattr(lds, 'mode', 'passive')
            if mode == 'passive':
                continue

            bc = getattr(lds, 'bc_params', {})
            eps = 1e-7
            n_test = min(5, len(lds.segments))

            if mode == 'wall':
                Kw = bc.get('Kw', 0.0)
                cw = Kw / (bc.get('K_aq', 1.0) * bc.get('Dw', 1.0)) if Kw > 0 else 0.0

                # 壁上流函数采样
                psi_samples = []
                for k in range(0, len(lds.segments), max(1, len(lds.segments) // n_test)):
                    seg = lds.segments[k]
                    z_test = seg.z_of_Z(0.0 + 1j * eps)
                    omega_total = (self.omega_uniform(z_test)
                                   + self.omega_wells(z_test)
                                   + self.omega_all_elements(z_test))
                    psi_samples.append(np.imag(omega_total))

                psi_std = np.std(psi_samples)
                info = f"{len(lds.segments)}段 Psi_std={psi_std:.4e}"

                if Kw > 0:
                    # 透水墙：检查 dΨ/ds + cw·λ
                    delta_d = 1e-4
                    max_res = 0.0
                    for k in range(0, len(lds.segments), max(1, len(lds.segments) // n_test)):
                        seg = lds.segments[k]
                        t = (seg.z2 - seg.z1) / abs(seg.z2 - seg.z1)
                        z_test = seg.z_of_Z(0.0 + 1j * eps)
                        dPsi = (np.imag(self.omega_uniform(z_test + delta_d * t)
                                        + self.omega_all_elements(z_test + delta_d * t)
                                        + self.omega_wells(z_test + delta_d * t))
                                - np.imag(self.omega_uniform(z_test - delta_d * t)
                                          + self.omega_all_elements(z_test - delta_d * t)
                                          + self.omega_wells(z_test - delta_d * t))) / (2 * delta_d)
                        lam = 0.5 * (seg.lambda1 + seg.lambda2)
                        max_res = max(max_res, abs(dPsi + cw * lam))
                    info += f"  BC_res={max_res:.4e}  cw={cw:.3f}"

                tag = "透水墙" if Kw > 0 else "不透水墙"
                print(f"  LD墙 {i+1} [{tag}]: {info}")

            elif mode == 'head':
                head_nodes = bc.get('head_nodes', None)
                if head_nodes is not None:
                    max_err = 0.0
                    for k, seg in enumerate(lds.segments):
                        z_test = seg.z_of_Z(0.0 + 1j * eps)
                        phi_total = np.real(self.omega_uniform(z_test)
                                            + self.omega_all_elements(z_test)
                                            + self.omega_wells(z_test))
                        h_target = 0.5 * (head_nodes[k] + head_nodes[k + 1])
                        max_err = max(max_err, abs(phi_total - h_target))
                    print(f"  LD水头 {i+1}: {len(lds.segments)}段 "
                          f"max|Φ-h_target|={max_err:.4e}")

            elif mode == 'inhomogeneity':
                k_in = bc.get('k_in', 1.0)
                k_out = bc.get('k_out', 1.0)
                max_dh = 0.0
                for k in range(0, len(lds.segments), max(1, len(lds.segments) // n_test)):
                    seg = lds.segments[k]
                    zi = seg.z_of_Z(0.0 + 1j * eps)
                    zo = seg.z_of_Z(0.0 - 1j * eps)
                    hi = np.real(self.omega_uniform(zi) + self.omega_all_elements(zi)
                                 + self.omega_wells(zi)) / k_in
                    ho = np.real(self.omega_uniform(zo) + self.omega_all_elements(zo)
                                 + self.omega_wells(zo)) / k_out
                    max_dh = max(max_dh, abs(hi - ho))
                print(f"  LD非均质 {i+1}: {len(lds.segments)}段 "
                      f"k_in/out={k_in}/{k_out}  max|h_in-h_out|={max_dh:.4e}")

    # ── 可视化 ────────────────────────────────────────────

    def plot(self, xlim=None, ylim=None, nx=500, ny=500,
             title="椭圆元素地下水流场",
             num_levels=21, step=None, percentile=(2, 98),
             plottype=0,
             show=True, savefig=None, dpi=150,
             show_velocity=False, velocity_skip=20, velocity_scale=None,
             streamline_seeds=None, streamline_density=1.0,
             streamline_color='black', streamline_linewidth=1.2,
             streamline_maxlength=20.0,
             overlay_solvers=None, overlay_colors=None, overlay_styles=None,
             ax=None):
        """
        绘制流网 + 可选速度矢量/自定义流线追踪。

        ax : matplotlib Axes or None — 若提供，绘制在该 Axes 上（不创建 Figure）。
        """
        import matplotlib.patches as mpatches

        own_fig = (ax is None)
        if own_fig:
            fig, ax = plt.subplots(figsize=(12, 10))

        # ── 自动推断绘图范围 ──
        if xlim is None or ylim is None:
            all_cx, all_cy, all_sz = [], [], []
            for lake in self.circular_lakes:
                all_cx.append(lake.z0.real); all_cy.append(lake.z0.imag)
                all_sz.append(lake.R)
            for lake in self.elliptic_lakes:
                all_cx.append(lake.map.z_c.real); all_cy.append(lake.map.z_c.imag)
                all_sz.append(lake.map.a)
            for e in self.impermeable:
                all_cx.append(e.map.z_c.real); all_cy.append(e.map.z_c.imag)
                all_sz.append(e.map.a)
            for e in self.inhomogeneities:
                all_cx.append(e.map.z_c.real); all_cy.append(e.map.z_c.imag)
                all_sz.append(e.map.a)
            if all_cx:
                m = max(all_sz) * 4 if all_sz else 500
                xlim = xlim or (min(all_cx) - m, max(all_cx) + m)
                ylim = ylim or (min(all_cy) - m, max(all_cy) + m)
            else:
                xlim, ylim = (-1000, 1000), (-1000, 1000)

        x = np.linspace(xlim[0], xlim[1], nx)
        y = np.linspace(ylim[0], ylim[1], ny)
        X, Y = np.meshgrid(x, y)
        Zg = X + 1j * Y

        # ── 计算复势 W = phi + i*psi ──
        W_flat = (self.omega_uniform(Zg.ravel())
                  + self.omega_wells(Zg.ravel())
                  + self.omega_all_elements(Zg.ravel())
                  + self.C)
        W = W_flat.reshape(ny, nx)

        # ── 屏蔽内部（湖和不透水体内设为 nan）──
        mask = np.zeros((ny, nx), dtype=bool)
        for lake in self.circular_lakes:
            mask |= np.abs(Zg - lake.z0) < lake.R
        for lake in self.elliptic_lakes:
            mask |= ~lake.map.is_outside(Zg)
        for e in self.impermeable:
            mask |= ~e.map.is_outside(Zg)
        phi = np.real(W)
        psi = np.imag(W)
        phi[mask] = np.nan
        psi[mask] = np.nan

        # ── 计算等值线范围（使用分位数 + 整洁间隔）──
        def _round_to_nice(x_val, round_down=False):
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

        phi_valid = phi[np.isfinite(phi)]
        psi_valid = psi[np.isfinite(psi)]

        p_lo, p_hi = percentile
        phi_p2, phi_p98 = np.percentile(phi_valid, [p_lo, p_hi])
        psi_p2, psi_p98 = np.percentile(psi_valid, [p_lo, p_hi])

        dphi_raw = (phi_p98 - phi_p2) / (num_levels - 1)
        dpsi_raw = (psi_p98 - psi_p2) / (num_levels - 1)
        dphi_nice = _round_to_nice(dphi_raw, round_down=False)
        dpsi_nice = _round_to_nice(dpsi_raw, round_down=False)

        if step is not None:
            common_spacing = step
        else:
            common_spacing = min(dphi_nice, dpsi_nice)
            if common_spacing == 0:
                common_spacing = max(dphi_nice, dpsi_nice, 1e-10)

        phi_min = np.floor(phi_p2 / common_spacing) * common_spacing
        phi_max = np.ceil(phi_p98 / common_spacing) * common_spacing
        psi_min = np.floor(psi_p2 / common_spacing) * common_spacing
        psi_max = np.ceil(psi_p98 / common_spacing) * common_spacing



        if phi_max <= phi_min:
            phi_max = phi_min + common_spacing
        if psi_max <= psi_min:
            psi_max = psi_min + common_spacing

        levels_phi = np.arange(phi_min, phi_max + common_spacing / 2, common_spacing)
        levels_psi = np.arange(psi_min, psi_max + common_spacing / 2, common_spacing)

        print(f"phi range: [{phi_min:.4f}, {phi_max:.4f}]")
        print(f"psi range: [{psi_min:.4f}, {psi_max:.4f}]")
        print(f"spacing:   {common_spacing:.4f}")

        # ── 绘图 ──
        draw_phi = plottype in (0, 2)   # Φ 等值线
        draw_head = plottype in (1, 3)  # h 等值线
        draw_psi = plottype in (0, 1, 4)  # Ψ 等值线

        # ── 计算水头（如需）──
        if draw_head:
            h_grid = self.head_total(Zg)
            h_grid[mask] = np.nan
            h_valid = h_grid[np.isfinite(h_grid)]
            h_p2, h_p98 = np.percentile(h_valid, [p_lo, p_hi])
            dh_raw = (h_p98 - h_p2) / (num_levels - 1)
            dh_nice = _round_to_nice(dh_raw, round_down=False)
            if step is not None:
                h_spacing = step
            else:
                h_spacing = dh_nice if dh_nice > 0 else 1e-10
                if draw_psi:
                    h_spacing = common_spacing
            h_min = np.floor(h_p2 / h_spacing) * h_spacing
            h_max = np.ceil(h_p98 / h_spacing) * h_spacing
            if h_max <= h_min:
                h_max = h_min + h_spacing
            levels_head = np.arange(h_min, h_max + h_spacing / 2, h_spacing)
            print(f"head range: [{h_min:.4f}, {h_max:.4f}], spacing: {h_spacing:.4f}")

        legend_handles = []

        # ── 等势线 / 水头（蓝色实线）──
        if draw_phi:
            contour_phi = ax.contour(X, Y, phi, levels=levels_phi,
                                     colors='blue', linewidths=1.5,
                                     linestyles='solid', alpha=0.8)
            ax.clabel(contour_phi, fmt='%.2f', fontsize=7, inline=True)
            legend_handles.append(mpatches.Patch(
                color='blue',
                label=(r'等势线 $\Phi$'
                       f'  [{phi_min:.3g}, {phi_max:.3g}]'
                       f'  $\\Delta={common_spacing:.3g}$')))

        if draw_head:
            contour_head = ax.contour(X, Y, h_grid, levels=levels_head,
                                      colors='blue', linewidths=1.5,
                                      linestyles='solid', alpha=0.8)
            ax.clabel(contour_head, fmt='%.2f', fontsize=7, inline=True)
            legend_handles.append(mpatches.Patch(
                color='blue',
                label=(r'水头 $h$'
                       f'  [{h_min:.3g}, {h_max:.3g}]'
                       f'  $\\Delta={h_spacing:.3g}$')))

        # ── 流线（红色虚线）──
        if draw_psi:
            ax.contour(X, Y, psi, levels=levels_psi,
                       colors='red', linewidths=1.5,
                       linestyles='dashed', alpha=0.8)
            # psi=0 加粗显示
            ax.contour(X, Y, psi, levels=[0.0],
                       colors='red', linewidths=2.5,
                       linestyles='solid', alpha=1.0)
            legend_handles.append(mpatches.Patch(
                color='red',
                label=(r'流线 $\Psi$'
                       f'  [{psi_min:.3g}, {psi_max:.3g}]'
                       f'  $\\Delta={common_spacing:.3g}$')))

        # ── 速度矢量 / 自定义流线 ──────────────────────────
        need_velocity = show_velocity or streamline_seeds is not None
        if need_velocity:
            # 用有限差分从 Φ 计算比流量：Qx = -∂Φ/∂x, Qy = -∂Φ/∂y
            # phi 形状 (ny, nx)，axis 0 = y，axis 1 = x
            dx = (xlim[1] - xlim[0]) / (nx - 1)
            dy = (ylim[1] - ylim[0]) / (ny - 1)
            phi_for_grad = np.where(mask, np.nan, phi)
            dPhi_dy, dPhi_dx = np.gradient(phi_for_grad, dy, dx)
            U = -dPhi_dx  # Qx
            V = -dPhi_dy  # Qy
            # 屏蔽不透水/湖内部的矢量
            U[mask] = np.nan
            V[mask] = np.nan

        if show_velocity:
            skip = max(int(velocity_skip), 1)
            Xs = X[::skip, ::skip]
            Ys = Y[::skip, ::skip]
            Us = U[::skip, ::skip]
            Vs = V[::skip, ::skip]
            ax.quiver(Xs, Ys, Us, Vs,
                      color='dimgray', alpha=0.75,
                      scale=velocity_scale,
                      width=0.0025, headwidth=3.5,
                      pivot='mid', zorder=4)
            legend_handles.append(mpatches.Patch(
                color='dimgray',
                label=r'速度矢量 $(Q_x, Q_y)$'))

        if streamline_seeds is not None:
            # 接受复数列表 / (N,2) 数组
            seeds_arr = np.asarray(streamline_seeds)
            if np.iscomplexobj(seeds_arr) or seeds_arr.ndim == 1:
                seeds_arr = np.asarray(
                    [[np.real(z), np.imag(z)] for z in streamline_seeds])
            # streamplot 不接受 NaN，临时用 0 填充不可达区域
            Uf = np.where(np.isnan(U), 0.0, U)
            Vf = np.where(np.isnan(V), 0.0, V)
            try:
                ax.streamplot(x, y, Uf, Vf,
                              start_points=seeds_arr,
                              density=streamline_density,
                              color=streamline_color,
                              linewidth=streamline_linewidth,
                              maxlength=streamline_maxlength,
                              arrowsize=1.3,
                              integration_direction='both')
                ax.plot(seeds_arr[:, 0], seeds_arr[:, 1], 'o',
                        markerfacecolor='yellow', markeredgecolor=streamline_color,
                        markersize=5, zorder=8)
                legend_handles.append(mpatches.Patch(
                    color=streamline_color,
                    label=f'自定义流线 ({len(seeds_arr)} 起点)'))
            except Exception as e:
                print(f"⚠ 流线追踪失败：{e}")

        # ── 叠加其他求解器 ──────────────────────────────────
        if overlay_solvers is not None and len(overlay_solvers) > 0:
            # 默认颜色和线型
            if overlay_colors is None:
                overlay_colors = ['darkred', 'darkgreen', 'purple', 'darkorange']
            if overlay_styles is None:
                overlay_styles = ['dashed', 'dashdot', 'dotted', (0, (3, 1, 1, 1))]

            for idx, solver in enumerate(overlay_solvers):
                color = overlay_colors[idx % len(overlay_colors)]
                linestyle = overlay_styles[idx % len(overlay_styles)]

                # 提取势函数场
                if callable(solver) and not hasattr(solver, 'omega_uniform'):
                    # 自定义函数
                    phi_ovl, psi_ovl = solver(X + 1j*Y)
                elif hasattr(solver, '_to_hat'):
                    # Subdomain
                    phi_ovl = np.zeros((ny, nx))
                    psi_ovl = np.zeros((ny, nx))
                    for i in range(ny):
                        for j in range(nx):
                            z = complex(x[j], y[i])
                            zh = solver._to_hat(z)
                            omega = (solver.solver.omega_uniform(zh) +
                                   solver.solver.omega_wells(zh) +
                                   solver.solver.omega_all_elements(zh) +
                                   solver.solver.C)
                            phi_ovl[i, j] = np.real(omega)
                            psi_ovl[i, j] = np.imag(omega)
                else:
                    # UnifiedAEMSolver
                    W_ovl = (solver.omega_uniform((X + 1j*Y).ravel()) +
                            solver.omega_wells((X + 1j*Y).ravel()) +
                            solver.omega_all_elements((X + 1j*Y).ravel()) +
                            solver.C).reshape(ny, nx)
                    phi_ovl = np.real(W_ovl)
                    psi_ovl = np.imag(W_ovl)

                # 绘制等值线
                if draw_phi or draw_head:
                    cs_ovl = ax.contour(X, Y, phi_ovl, levels=levels_phi,
                                       colors=color, linestyles=linestyle,
                                       linewidths=1.2, alpha=0.7)
                    # 标签名称
                    solver_name = getattr(solver, 'name', f'Solver {idx+1}')
                    legend_handles.append(mpatches.Patch(
                        color=color,
                        label=f'{solver_name} (叠加)'))

        # 绘制各面积元
        if own_fig:
            self._draw_elements(ax, ylim, full=True)

        # 图例
        ax.legend(handles=legend_handles, loc='upper right', fontsize=10)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect('equal')
        ax.set_xlabel('x [L]', fontsize=12)
        ax.set_ylabel('y [L]', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.25)

        if own_fig:
            fig.tight_layout()
            if savefig is not None:
                fig.savefig(savefig, dpi=dpi, bbox_inches='tight')
                print(f"    已保存图片: {savefig}")
            if show:
                plt.show()
            return fig, ax
        return None, ax

    def _draw_elements(self, ax, ylim, full=True):
        dy = (ylim[1] - ylim[0]) * 0.03 if ylim else 20

        for i, lake in enumerate(self.circular_lakes):
            ax.add_patch(patches.Circle(
                (lake.z0.real, lake.z0.imag), lake.R, linewidth=2,
                edgecolor='steelblue', facecolor='deepskyblue', alpha=0.55))
            t = f'C{i+1}\nh={lake.head:.1f}\nQ={lake.Q:.2f}' if full else f'C{i+1}'
            ax.text(lake.z0.real, lake.z0.imag, t, ha='center', va='center',
                    fontsize=7, color='navy', fontweight='bold')

        for i, lake in enumerate(self.elliptic_lakes):
            m = lake.map
            ax.add_patch(patches.Ellipse(
                (m.z_c.real, m.z_c.imag), 2*m.a, 2*m.b, angle=np.degrees(m.phi),
                linewidth=2, edgecolor='darkblue', facecolor='lightblue', alpha=0.5))
            t = f'E{i+1}\nh={lake.head:.1f}\nQ={lake.Q:.2f}' if full else f'E{i+1}'
            ax.text(m.z_c.real, m.z_c.imag, t, ha='center', va='center',
                    fontsize=7, color='darkblue', fontweight='bold')

        for i, elem in enumerate(self.impermeable):
            m = elem.map
            ax.add_patch(patches.Ellipse(
                (m.z_c.real, m.z_c.imag), 2*m.a, 2*m.b, angle=np.degrees(m.phi),
                linewidth=2, edgecolor='darkred', facecolor='lightcoral', alpha=0.4,
                linestyle='--'))
            ax.text(m.z_c.real, m.z_c.imag, f'I{i+1}', ha='center', va='center',
                    fontsize=7, color='darkred', fontweight='bold')

        for i, elem in enumerate(self.inhomogeneities):
            m = elem.map
            ax.add_patch(patches.Ellipse(
                (m.z_c.real, m.z_c.imag), 2*m.a, 2*m.b, angle=np.degrees(m.phi),
                linewidth=2, edgecolor='darkgreen', facecolor='lightgreen', alpha=0.4,
                linestyle=':'))
            t = f'H{i+1}\nρ={elem.k_in/elem.k_out:.2g}' if full else f'H{i+1}'
            ax.text(m.z_c.real, m.z_c.imag, t, ha='center', va='center',
                    fontsize=7, color='darkgreen', fontweight='bold')

        for i, elem in enumerate(self.ponds):
            m = elem.map
            ax.add_patch(patches.Ellipse(
                (m.z_c.real, m.z_c.imag), 2*m.a, 2*m.b, angle=np.degrees(m.phi),
                linewidth=2, edgecolor='darkorange', facecolor='navajowhite', alpha=0.45,
                linestyle='-.'))
            t = (f'P{i+1}\nN={elem.N:.3g}\nQ={elem.Q:.1f}'
                 if full else f'P{i+1}')
            ax.text(m.z_c.real, m.z_c.imag, t, ha='center', va='center',
                    fontsize=7, color='saddlebrown', fontweight='bold')

        for i, pas in enumerate(self.poly_areasinks):
            xs = [v.real for v in pas.vertices] + [pas.vertices[0].real]
            ys = [v.imag for v in pas.vertices] + [pas.vertices[0].imag]
            fc = 'lightsteelblue' if pas.gamma < 0 else 'mistyrose'
            ec = 'royalblue' if pas.gamma < 0 else 'firebrick'
            ax.add_patch(patches.Polygon(
                list(zip(xs[:-1], ys[:-1])),
                closed=True, linewidth=2, edgecolor=ec, facecolor=fc,
                alpha=0.35, linestyle=(0, (4, 2))))
            cx = float(np.mean([v.real for v in pas.vertices]))
            cy = float(np.mean([v.imag for v in pas.vertices]))
            t = (f'PAS{i+1}\nγ={pas.gamma:+.3g}\nQ={pas.Q:+.1f}'
                 if full else f'PAS{i+1}')
            ax.text(cx, cy, t, ha='center', va='center',
                    fontsize=7, color=ec, fontweight='bold')

        for well in self.wells:
            mk = 'v' if well.Q > 0 else '^'
            cl = 'red' if well.Q > 0 else 'green'
            ax.plot(well.z0.real, well.z0.imag, mk, color=cl, markersize=10,
                    zorder=6, markeredgecolor='black', markeredgewidth=1)
            ax.text(well.z0.real, well.z0.imag + dy, f'Q={well.Q:.0f}',
                    ha='center', fontsize=7, color=cl)

        for well in self.head_wells:
            mk = 'v' if well.Q > 0 else '^'
            cl = 'darkorange'
            ax.plot(well.z0.real, well.z0.imag, mk, color=cl, markersize=10,
                    zorder=6, markeredgecolor='black', markeredgewidth=1)
            label = (f'h={well.head:.2f}\nQ={well.Q:.0f}' if full
                     else f'h={well.head:.2f}')
            ax.text(well.z0.real, well.z0.imag + dy, label,
                    ha='center', fontsize=7, color=cl)

        ls_colors = {'strength': 'red', 'head': 'purple',
                     'resistance': 'magenta', 'partial': 'saddlebrown'}
        for i, ls in enumerate(self.line_sinks):
            col = ls_colors.get(ls.mode, 'red')
            ax.plot([ls.z1.real, ls.z2.real], [ls.z1.imag, ls.z2.imag],
                    '-', color=col, linewidth=2.2, zorder=5)
            ax.plot([ls.z1.real, ls.z2.real], [ls.z1.imag, ls.z2.imag],
                    'o', color=col, markersize=3.5, zorder=6)
            if full:
                tag = {'strength': 'S', 'head': 'H',
                       'resistance': 'R', 'partial': 'P'}[ls.mode]
                ax.text(ls.z_center.real, ls.z_center.imag + dy,
                        f'LS{i+1}-{tag}\nσ={ls.sigma:.2g}',
                        ha='center', fontsize=6.5, color=col)

        # 线偶极（§8.24）：蓝绿色实线 + 方形端点，区别于线汇
        for i, ld in enumerate(self.line_dipoles):
            col = 'teal'
            ax.plot([ld.z1.real, ld.z2.real], [ld.z1.imag, ld.z2.imag],
                    '-', color=col, linewidth=2.2, zorder=5)
            ax.plot([ld.z1.real, ld.z2.real], [ld.z1.imag, ld.z2.imag],
                    's', color=col, markersize=4.0, zorder=6)
            if full:
                ax.text(ld.z_center.real, ld.z_center.imag + dy,
                        f'LD{i+1}\nμ₁={ld.mu1:.2g} μ₂={ld.mu2:.2g}',
                        ha='center', fontsize=6.5, color=col)

        # 线双偶极（对偶于线偶极）：深紫色粗线 + 菱形端点
        for i, ldb in enumerate(self.line_doublets):
            col = 'darkviolet'
            ax.plot([ldb.z1.real, ldb.z2.real], [ldb.z1.imag, ldb.z2.imag],
                    '-', color=col, linewidth=2.5, zorder=5, alpha=0.8)
            ax.plot([ldb.z1.real, ldb.z2.real], [ldb.z1.imag, ldb.z2.imag],
                    'D', color=col, markersize=4.5, zorder=6)
            # if full:
            #     ax.text(ldb.z_center.real, ldb.z_center.imag + dy,
            #             f'LDB{i+1}\nλ₁={ldb.lambda1:.2g} λ₂={ldb.lambda2:.2g}',
            #             ha='center', fontsize=6.5, color=col)

    def plot_convergence(self, history):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.semilogy(range(1, len(history) + 1), history, 'b-o',
                    markersize=3, linewidth=1.5)
        ax.axhline(y=1e-6, color='r', linestyle='--', linewidth=1, alpha=0.7,
                   label='tol=1e-6')
        ax.set_xlabel('迭代次数'); ax.set_ylabel('系数最大变化量')
        ax.set_title('混合迭代收敛历史 (§8.21 + Bandilla 2007)')
        ax.grid(True, which='both', alpha=0.4); ax.legend()
        plt.tight_layout()
        return fig


# ============================================================
# Part 7b: 子域 (Fitts 2010 Subdomain) — 各向异性 + AE 模型封装
# ============================================================

class Subdomain:
    """
    Fitts (2010) 子域：多边形区域 + 独立各向异性 + 内部 AE 模型。

    内部包装一个 UnifiedAEMSolver，在等效各向同性平面 (z_hat) 中工作。
    所有 add_* 方法接受物理坐标，自动变换后委托给内部求解器。

    界面线汇 (interface sinks) 存储在 self.interface_sinks 中，
    由 MultiSubdomainSolver 统一求解其强度 sigma。

    Parameters
    ----------
    name : str — 子域名称
    K1, K2 : float — 主轴/次轴渗透系数
    beta : float — 主轴方向角 (radians)
    **solver_kwargs — 传递给 UnifiedAEMSolver (uniform_flow_Q0, T, b, etc.)
    """

    def __init__(self, name, K1=1.0, K2=1.0, beta=0.0, **solver_kwargs):
        self.name = name
        self.transform = AnisotropyTransform(K1, K2, beta)
        # 内部求解器在 z_hat 空间工作，k = sqrt(K1*K2)
        solver_kwargs.setdefault('k', self.transform.K_hat)
        self.solver = UnifiedAEMSolver(**solver_kwargs)
        self.interface_sinks = []  # LineSink 对象（在 z_hat 空间）

    def _to_hat(self, z):
        """物理坐标 → 等效各向同性坐标。"""
        return self.transform.z_to_hat(z)

    # ── 添加元素（物理坐标 → z_hat → 委托） ──────────────

    def add_well(self, x, y, Q, r_w=0.1):
        """添加井，各向异性时自动使用 Fitts (2006) 精确解。"""
        if self.transform.is_isotropic():
            zh = self._to_hat(complex(x, y))
            self.solver.add_well(zh.real, zh.imag, Q)
        else:
            well = AnisotropicWell(x, y, Q, r_w, self.transform, self.solver.z_ref)
            self.solver.wells.append(well)

    def add_head_well(self, x, y, head, r_w=0.1):
        """添加定水头井：各向同性→HeadSpecifiedWell；各向异性→AnisotropicHeadWell。"""
        if self.transform.is_isotropic():
            zh = self._to_hat(complex(x, y))
            return self.solver.add_head_well(zh.real, zh.imag, head, r_w)
        else:
            well = AnisotropicHeadWell(x, y, head, r_w, self.transform, self.solver.z_ref)
            self.solver.head_wells.append(well)
            return well

    def add_circular_lake(self, x, y, radius, head=None, Q=None, order=10):
        zh = self._to_hat(complex(x, y))
        return self.solver.add_circular_lake(zh.real, zh.imag, radius,
                                              head=head, Q=Q, order=order)

    def add_polygon_area_sink(self, vertices, gamma=0.0):
        vh = [self._to_hat(v) for v in vertices]
        return self.solver.add_polygon_area_sink(vh, gamma=gamma)

    def add_multi_quadric_area_sink(self, vertices, basis_points):
        """添加多二次曲面面积汇（物理坐标 → z_hat 变换后委托给内部求解器）。"""
        vh = [self._to_hat(v) for v in vertices]
        # basis_points 也在物理坐标，变换到 z_hat
        bph = [self._to_hat(complex(x, y)) for x, y in basis_points]
        return self.solver.add_multi_quadric_area_sink(vh, bph)

    def add_line_doublet_string(self, vertices, **kwargs):
        vh = [self._to_hat(v) for v in vertices]
        return self.solver.add_line_doublet_string(vh, **kwargs)

    def add_line_sink_string(self, vertices, mode='strength', **kwargs):
        vh = [self._to_hat(v) for v in vertices]
        return self.solver.add_line_sink_string(vh, mode=mode, **kwargs)

    def set_reference_head(self, h_ref):
        self.solver.set_reference_head(h_ref)

    # ── 外边界条件 (Fitts 2010 子域外部边界) ──────────────

    def add_boundary_segment(self, vertices, bc_type='head', **params):
        """
        在子域外部边界段上施加边界条件。

        内部复用 UnifiedAEMSolver 已有的边界元求解器：
        - bc_type='head':        定水头边界 → LineSinkString(mode='head')
        - bc_type='flux':        定流量边界 → LineSinkString(mode='strength')
        - bc_type='impermeable': 不透水 (Qn=0) → LineDoubletString(mode='wall')

        这些元素在 solve_internal_sweep() 中通过
        _solve_line_sinks / _update_all_coefficients 自动求解。

        Parameters
        ----------
        vertices : list of complex — 边界段顶点（物理坐标）
        bc_type : str — 'head' | 'flux' | 'impermeable'
        **params : 传递给底层构造函数的参数
            bc_type='head': head_nodes — 节点水头值
            bc_type='flux': q — 法向流量 (正=流入域内, 单位 [L²/T])
            bc_type='impermeable': Kw, Dw (墙体属性, 默认 Kw=0)
        """
        vh = [self._to_hat(v) for v in vertices]
        if bc_type == 'head':
            return self.solver.add_line_sink_string(vh, mode='head', **params)
        elif bc_type == 'flux':
            q = params.get('q', 0.0)
            # σ = -2·q: 线汇从域内侧抽取 σL/2, 流入域内需 q>0 → σ<0
            return self.solver.add_line_sink_string(vh, mode='strength', sigma=-2*q)
        elif bc_type == 'impermeable':
            return self.solver.add_line_doublet_string(vh, mode='wall', **params)
        else:
            raise ValueError(f"未知边界类型: {bc_type}，支持 'head' / 'flux' / 'impermeable'")

    # ── 界面线汇 ──────────────────────────────────────────

    def add_interface_sinks(self, physical_vertices, n_seg=None):
        """
        在共享边界上添加线汇段（强度由 MultiSubdomainSolver 求解）。

        线段定义在物理坐标中，变换到 z_hat 后创建 mode='strength' 的 LineSink。
        """
        verts = [complex(v) for v in physical_vertices]
        if n_seg is None:
            n_seg = len(verts) - 1
        # 沿物理边界均匀重采样
        t_orig = np.linspace(0, 1, len(verts))
        t_new = np.linspace(0, 1, n_seg + 1)
        verts_resampled = [
            complex(np.interp(t, t_orig, [v.real for v in verts]),
                    np.interp(t, t_orig, [v.imag for v in verts]))
            for t in t_new]

        segs = []
        for i in range(n_seg):
            z1h = self._to_hat(verts_resampled[i])
            z2h = self._to_hat(verts_resampled[i + 1])
            ls = LineSink(z1h, z2h, mode='strength', sigma=0.0)
            self.solver.line_sinks.append(ls)
            segs.append(ls)
        self.interface_sinks.extend(segs)
        return segs

    # ── 场求值（物理坐标） ────────────────────────────────

    def omega(self, z):
        """物理点 z 处的总复势（所有内部元素 + 界面线汇 + C）。"""
        zh = self._to_hat(z)
        return (self.solver.omega_uniform(zh)
                + self.solver.omega_wells(zh)
                + self.solver.omega_all_elements(zh)
                + self.solver.C)

    def omega_excluding_interface(self, z):
        """临时屏蔽界面线汇后的复势（用于界面矩阵装配）。"""
        saved = [ls.sigma for ls in self.interface_sinks]
        for ls in self.interface_sinks:
            ls.sigma = 0.0
        omega = self.omega(z)
        for ls, s in zip(self.interface_sinks, saved):
            ls.sigma = s
        return omega

    def head(self, z):
        return self.solver.phi_to_head(np.real(self.omega(z)))

    # ── 内部迭代（一次 Cauchy 扫描） ──────────────────────

    def init_C(self):
        """仅基于内部元素（排除界面线汇）初始化常数 C。"""
        if self.solver.h_ref is not None:
            saved = [ls.sigma for ls in self.interface_sinks]
            for ls in self.interface_sinks:
                ls.sigma = 0.0
            self.solver._update_constant_C()
            for ls, s in zip(self.interface_sinks, saved):
                ls.sigma = s

    def solve_internal_sweep(self):
        """
        运行一次内部 Cauchy 迭代扫描。

        复用 UnifiedAEMSolver 的四阶段逻辑，但不运行完整 solve() 循环。
        返回系数最大变化量。
        """
        self.solver._solve_fluxes_direct()
        self.solver._solve_line_sinks()
        max_delta = self.solver._update_all_coefficients()
        # 存在未知 Q 元素（定水头井/湖）时更新 C，排除界面线汇避免域间反馈
        if (self.solver.head_wells or self.solver.circular_lakes
                or self.solver.elliptic_lakes):
            saved = [ls.sigma for ls in self.interface_sinks]
            for ls in self.interface_sinks:
                ls.sigma = 0.0
            self.solver._update_constant_C()
            for ls, s in zip(self.interface_sinks, saved):
                ls.sigma = s
        self.solver._compute_flux_heads()
        return max_delta

    # ── 绘图 ─────────────────────────────────────────────

    def _boundary_polygon(self):
        """子域物理边界多边形（ConvexHull，z_hat→物理）。"""
        from matplotlib.path import Path
        verts = []
        T = self.transform
        for l in self.solver.line_sinks:
            z1p, z2p = T.hat_to_z(l.z1), T.hat_to_z(l.z2)
            verts += [(z1p.real, z1p.imag), (z2p.real, z2p.imag)]
        for lds in self.solver.line_doublet_strings:
            for seg in lds.segments:
                z1p, z2p = T.hat_to_z(seg.z1), T.hat_to_z(seg.z2)
                verts += [(z1p.real, z1p.imag), (z2p.real, z2p.imag)]
        if len(verts) < 3:
            return None
        try:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(verts)
            return Path(np.array(verts)[hull.vertices])
        except Exception:
            return Path(verts)

    def plot(self, ax=None, xlim=None, ylim=None, nx=300, ny=200,
             plottype=0, num_levels=21, step=None, percentile=(2, 98),
             lev_phi=None, lev_psi=None, lev_head=None):
        """在物理坐标下绘制该子域的流网。

        物理网格 → z_hat 求值 → solver 一致风格轮廓线。
        若 ax=None 则自建 Figure。lev_* 为外部统一等值线（多域协调）。
        ponytail: 仅等值线；流线/速度矢量调用 solver.plot()。"""
        own_fig = (ax is None)
        if own_fig:
            fig, ax = plt.subplots(figsize=(12, 10))

        poly = self._boundary_polygon()
        if poly is None:
            if own_fig: plt.show()
            return

        # 自动范围
        if xlim is None:
            v = poly.vertices
            mrg = 50
            xlim = (v[:, 0].min() - mrg, v[:, 0].max() + mrg)
            ylim = (v[:, 1].min() - mrg, v[:, 1].max() + mrg)

        # 多边形内网格
        x0, y0 = max(poly.get_extents().xmin, xlim[0]), max(poly.get_extents().ymin, ylim[0])
        x1, y1 = min(poly.get_extents().xmax, xlim[1]), min(poly.get_extents().ymax, ylim[1])
        xs = np.linspace(x0, x1, nx); ys = np.linspace(y0, y1, ny)
        Xs, Ys = np.meshgrid(xs, ys)
        pts = np.column_stack([Xs.ravel(), Ys.ravel()])
        inside = poly.contains_points(pts).reshape(ny, nx)

        draw_phi = plottype in (0, 2)
        draw_head = plottype in (1, 3)
        draw_psi = plottype in (0, 1, 4)

        if inside.any():
            Zs = Xs[inside] + 1j * Ys[inside]
            zh = self._to_hat(Zs)
            W = (self.solver.omega_uniform(zh)
                 + self.solver.omega_wells(zh)
                 + self.solver.omega_all_elements(zh)
                 + self.solver.C)
            phi = np.full((ny, nx), np.nan); phi[inside] = np.real(W)
            psi = np.full((ny, nx), np.nan); psi[inside] = np.imag(W)

            # 等值线范围：优先使用外部统一 levels（多域协调）
            if lev_phi is None:
                phi_v = phi[np.isfinite(phi)]; psi_v = psi[np.isfinite(psi)]
                p_lo, p_hi = percentile
                phi_p2, phi_p98 = np.percentile(phi_v, [p_lo, p_hi])
                psi_p2, psi_p98 = np.percentile(psi_v, [p_lo, p_hi])
                dphi = (phi_p98 - phi_p2) / (num_levels - 1)
                dpsi = (psi_p98 - psi_p2) / (num_levels - 1)

                def _rn(x, down=False):
                    if x == 0: return 0.0
                    s = np.sign(x); a = abs(x)
                    e = np.floor(np.log10(a))
                    n = np.array([1, 1.5, 2, 2.5, 5, 10])
                    f = n[n >= a/10**e] if not down else n[n <= a/10**e]
                    return float(s * (f[0] if not down else f[-1]) * 10**e)

                sp = step if step else min(_rn(dphi), _rn(dpsi))
                if sp == 0: sp = max(_rn(dphi), _rn(dpsi), 1e-10)
                phi_min = np.floor(phi_p2 / sp) * sp
                phi_max = np.ceil(phi_p98 / sp) * sp
                psi_min = np.floor(psi_p2 / sp) * sp
                psi_max = np.ceil(psi_p98 / sp) * sp
                if phi_max <= phi_min: phi_max = phi_min + sp
                if psi_max <= psi_min: psi_max = psi_min + sp
                lev_phi = np.arange(phi_min, phi_max + sp/2, sp)
                lev_psi = np.arange(psi_min, psi_max + sp/2, sp)

            if draw_phi:
                ax.contour(Xs, Ys, phi, levels=lev_phi,
                          colors='blue', linewidths=1.5,
                          linestyles='solid', alpha=0.8)
            if draw_head:
                h_s = np.full_like(phi, np.nan)
                h_s[inside] = self.solver.phi_to_head(np.real(W))
                if lev_head is not None:
                    lev_h = lev_head
                else:
                    hv = h_s[np.isfinite(h_s)]
                    hp2, hp98 = np.percentile(hv, [p_lo, p_hi])
                    dh = (hp98 - hp2) / (num_levels - 1)
                    hs = step if step else (sp if draw_psi else _rn(dh))
                    if hs == 0: hs = 0.1
                    h_min = np.floor(hp2 / hs) * hs
                    h_max = np.ceil(hp98 / hs) * hs
                    if h_max <= h_min: h_max = h_min + hs
                    lev_h = np.arange(h_min, h_max + hs/2, hs)
                ax.contour(Xs, Ys, h_s, levels=lev_h,
                          colors='blue', linewidths=1.5,
                          linestyles='solid', alpha=0.8)
            if draw_psi:
                ax.contour(Xs, Ys, psi, levels=lev_psi,
                          colors='red', linewidths=1.5,
                          linestyles='dashed', alpha=0.8)
                ax.contour(Xs, Ys, psi, levels=[0.0],
                          colors='red', linewidths=2.5,
                          linestyles='solid', alpha=1.0)

        # 元件绘制（z_hat → 物理）
        T = self.transform
        for l in self.solver.line_sinks:
            z1p, z2p = T.hat_to_z(l.z1), T.hat_to_z(l.z2)
            ax.plot([z1p.real, z2p.real], [z1p.imag, z2p.imag], 'k-', lw=2)
        for lds in self.solver.line_doublet_strings:
            for seg in lds.segments:
                z1p, z2p = T.hat_to_z(seg.z1), T.hat_to_z(seg.z2)
                ax.plot([z1p.real, z2p.real], [z1p.imag, z2p.imag],
                        'k-', lw=1.5, alpha=0.7)
        for w in self.solver.wells:
            mk = 'v' if w.Q > 0 else '^'
            cl = 'red' if w.Q > 0 else 'green'
            ax.plot(w.z0.real, w.z0.imag, mk, color=cl,
                    markersize=10, zorder=5)

        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect('equal')
        ax.set_xlabel('x [L]'); ax.set_ylabel('y [L]')
        ax.grid(True, alpha=0.25)

        if own_fig:
            ax.set_title(f'{self.name}', fontsize=14, fontweight='bold')
            fig.tight_layout()
            plt.show()
        return ax


# ============================================================
# Part 7c: 多子域协调求解器 (Fitts 2010 Multi-Subdomain)
# ============================================================

class MultiSubdomainSolver:
    """
    多子域协调求解器 (Fitts 2010)。

    管理多个 Subdomain 和它们之间的共享边界 (interface)。
    全局迭代: 子域内部 Cauchy 扫描 ↔ 界面线汇强度求解。

    用法:
        coord = MultiSubdomainSolver()
        sd_a = coord.add_subdomain('A', K1=5, K2=1, beta=0.5,
                                    uniform_flow_Q0=0.5)
        sd_b = coord.add_subdomain('B', K1=1, K2=1,
                                    uniform_flow_Q0=0.5)
        sd_a.add_well(-100, 0, Q=5)
        sd_b.add_well(100, 0, Q=-3)
        coord.add_interface(sd_a, sd_b, [0-200j, 0+200j], n_seg=20)
        coord.solve()
    """

    def __init__(self):
        self.subdomains = []
        self.interfaces = []  # (sd_a, sinks_a, sd_b, sinks_b, verts_phys)

    def add_subdomain(self, name, K1=1.0, K2=1.0, beta=0.0, **solver_kwargs):
        """创建并注册子域。"""
        sd = Subdomain(name, K1, K2, beta, **solver_kwargs)
        self.subdomains.append(sd)
        return sd

    def add_interface(self, sd_a, sd_b, physical_vertices, n_seg=None):
        """
        在两个子域之间创建共享边界 (Fitts 2010 §4)。

        在边界两侧各创建 n_seg 个 LineSink (强度待求解)。
        配点沿物理边界均匀分布，方程式强制 h_a = h_b。

        Parameters
        ----------
        sd_a, sd_b : Subdomain — 相邻子域
        physical_vertices : list of complex — 边界多段线
        n_seg : int or None — 每侧线汇段数 (默认 = len(vertices)-1)
        """
        verts = [complex(v) for v in physical_vertices]
        if n_seg is None:
            n_seg = max(len(verts) - 1, 10)
        sinks_a = sd_a.add_interface_sinks(verts, n_seg=n_seg)
        sinks_b = sd_b.add_interface_sinks(verts, n_seg=n_seg)
        self.interfaces.append((sd_a, sinks_a, sd_b, sinks_b, verts))
        return sinks_a, sinks_b

    # ── 界面求解器 ─────────────────────────────────────────

    def _solve_interface(self, sd_a, sinks_a, sd_b, sinks_b, verts_phys):
        """
        求解一对共享边界的线汇强度。

        方法: Chebyshev 配点 + 水头连续 + 分段质量守恒 → lstsq。
              M = 2 * n_seg 个配点, 2 * n_seg 个未知数 (sigma_a, sigma_b)。
              附加 n_seg 个质量守恒方程: sigma_a[j]*L_ha[j] + sigma_b[j]*L_hb[j] = 0。

        方程: Lam_a @ sigma_a - Lam_b @ sigma_b = phi_bg_b - phi_bg_a
               L_ha[j] * sigma_a[j] + L_hb[j] * sigma_b[j] = 0  (每段质量守恒)
        """
        n_seg = len(sinks_a)
        n_unknowns = 2 * n_seg
        # Chebyshev 配点沿界面弧长分布
        n_colloc = 2 * n_seg
        verts = np.array(verts_phys, dtype=complex)
        L_seg = [abs(verts[i+1] - verts[i]) for i in range(len(verts)-1)]
        L_cum = np.concatenate([[0], np.cumsum(L_seg)])
        L_total = L_cum[-1]
        cheb = np.cos(np.pi * (2 * np.arange(n_colloc) + 1) / (2 * n_colloc))
        s_ctrl = L_total / 2 * (1 - cheb)  # [-1,1] → [0, L_total]

        z_ctrl = np.zeros(n_colloc, dtype=complex)
        for i, s in enumerate(s_ctrl):
            idx = max(0, min(np.searchsorted(L_cum, s, side='right') - 1,
                            len(verts) - 2))
            t = (s - L_cum[idx]) / max(1e-12, L_seg[idx])
            z_ctrl[i] = verts[idx] + t * (verts[idx+1] - verts[idx])

        # 背景势（排除界面线汇）
        phi_a_bg = np.real(sd_a.omega_excluding_interface(z_ctrl))
        phi_b_bg = np.real(sd_b.omega_excluding_interface(z_ctrl))

        # 左端项矩阵: n_colloc 个水头连续方程 + n_seg 个质量守恒方程
        n_eqs = n_colloc + n_seg
        A = np.zeros((n_eqs, n_unknowns))

        # 水头连续方程: h_a = h_b
        #   (phi_a_bg + Lam_a·σ_a)/K_hat_a = (phi_b_bg + Lam_b·σ_b)/K_hat_b
        #   → Lam_a·σ_a/K_hat_a - Lam_b·σ_b/K_hat_b = phi_b_bg/K_hat_b - phi_a_bg/K_hat_a
        K_hat_a = sd_a.transform.K_hat
        K_hat_b = sd_b.transform.K_hat
        z_ctrl_ha = sd_a._to_hat(z_ctrl)
        z_ctrl_hb = sd_b._to_hat(z_ctrl)
        for j in range(n_seg):
            A[:n_colloc, j] = np.real(sinks_a[j].omega_unit(z_ctrl_ha)) / K_hat_a
            A[:n_colloc, n_seg + j] = -np.real(sinks_b[j].omega_unit(z_ctrl_hb)) / K_hat_b

        # 分段质量守恒: sigma_a[j]*L_ha[j] + sigma_b[j]*L_hb[j] = 0
        L_ha = np.array([abs(s.z2 - s.z1) for s in sinks_a])
        L_hb = np.array([abs(s.z2 - s.z1) for s in sinks_b])
        for j in range(n_seg):
            A[n_colloc + j, j] = L_ha[j]
            A[n_colloc + j, n_seg + j] = L_hb[j]

        # 右端项
        b = np.zeros(n_eqs)
        b[:n_colloc] = phi_b_bg / K_hat_b - phi_a_bg / K_hat_a
        # b[n_colloc:] = 0 (质量守恒 → 已初始化为 0)

        # 最小二乘求解
        sol, _, _, _ = lstsq(A, b)
        sigma_a_new = sol[:n_seg]
        sigma_b_new = sol[n_seg:]

        # 更新 sigma
        old_sigma = np.array([ls.sigma for ls in sinks_a]
                             + [ls.sigma for ls in sinks_b])
        for j in range(n_seg):
            sinks_a[j].sigma = sigma_a_new[j]
            sinks_b[j].sigma = sigma_b_new[j]

        return np.max(np.abs(sol - old_sigma))

    # ── 全局求解 ───────────────────────────────────────────

    def solve(self, max_iter=200, tol=1e-6, verbose=True, n_inner=1):
        """
        全局迭代求解 (Fitts 2010 混合迭代)。

        每轮:
          1. 各子域内部 Cauchy 扫描 (n_inner 次子迭代)
          2. 各界面线汇强度求解
          3. 收敛检查
        """
        history = []
        # 初始化各子域的 C（仅基于内部元素，排除界面线汇）
        for sd in self.subdomains:
            sd.init_C()
        for it in range(1, max_iter + 1):
            # 阶段1: 子域内部扫描 (多次子迭代以充分收敛)
            max_delta_internal = 0.0
            for sd in self.subdomains:
                for _ in range(n_inner):
                    delta = sd.solve_internal_sweep()
                    max_delta_internal = max(max_delta_internal, delta)
                max_delta_internal = max(max_delta_internal, delta)

            # 阶段2: 界面求解
            max_delta_iface = 0.0
            for sd_a, sinks_a, sd_b, sinks_b, verts in self.interfaces:
                delta = self._solve_interface(sd_a, sinks_a, sd_b, sinks_b, verts)
                max_delta_iface = max(max_delta_iface, delta)

            max_delta = max(max_delta_internal, max_delta_iface)
            history.append(max_delta)

            if verbose and (it <= 10 or it % 20 == 0):
                print(f"  全局迭代 {it:4d} | Δ_max = {max_delta:.2e}")

            if max_delta < tol:
                if verbose:
                    print(f"\n✅ 多子域求解器收敛！共 {it} 次迭代，"
                          f"最终残差 = {max_delta:.2e}")
                break
        else:
            if verbose:
                print(f"\n⚠️ 达到最大迭代 {max_iter}，"
                      f"最终残差 = {max_delta:.2e}")

        return history

    # ── 场求值 ─────────────────────────────────────────────

    def head_at(self, sd, z):
        """在指定子域 sd 的物理点 z 处求水头。"""
        return sd.head(z)

    # ── 绘图 ─────────────────────────────────────────────

    def plot(self, xlim=None, ylim=None, nx=400, ny=300,
             title="多子域 AEM 流场", plottype=0, num_levels=21, step=None,
             percentile=(2, 98), savefig=None, show=True, dpi=150):
        """
        委托各子域 Subdomain.plot(ax) 叠加绘图——风格与单域完全一致。

        Subdomain.plot() 内部处理物理↔z_hat 变换，无需区分各向同性/异性。
        """
        # ── 全局范围 ──
        if xlim is None:
            all_v = []
            for sd in self.subdomains:
                v = sd._boundary_polygon().vertices
                all_v.append(v)
            all_v = np.concatenate(all_v)
            mrg = 50
            xlim = (all_v[:, 0].min() - mrg, all_v[:, 0].max() + mrg)
            ylim = (all_v[:, 1].min() - mrg, all_v[:, 1].max() + mrg)

        # ── 全局采样 → 统一等值线间距 ──
        rng = np.random.RandomState(42)
        phi_all, psi_all, head_all = [], [], []
        for sd in self.subdomains:
            poly = sd._boundary_polygon()
            if poly is None:
                continue
            ext = poly.get_extents()
            n_samp = min(60, max(15, int(ext.width * ext.height / 600)))
            sx = ext.xmin + rng.uniform(0, ext.width, n_samp)
            sy = ext.ymin + rng.uniform(0, ext.height, n_samp)
            pts = np.column_stack([sx, sy])
            inside = poly.contains_points(pts)
            if inside.any():
                zp = sx[inside] + 1j * sy[inside]
                zh = sd._to_hat(zp)
                W = (sd.solver.omega_uniform(zh) + sd.solver.omega_wells(zh)
                     + sd.solver.omega_all_elements(zh) + sd.solver.C)
                phi_all.append(np.real(W))
                psi_all.append(np.imag(W))
                head_all.append(sd.solver.phi_to_head(np.real(W)))

        def _global_levels(vals, n_lev, sp_override):
            v = np.concatenate(vals); v = v[np.isfinite(v)]
            if len(v) == 0: return None
            p_lo, p_hi = percentile
            p2, p98 = np.percentile(v, [p_lo, p_hi])
            d = (p98 - p2) / (n_lev - 1)
            def _rn(x, down=False):
                if x == 0: return 0.0
                s = np.sign(x); a = abs(x)
                e = np.floor(np.log10(a))
                n = np.array([1, 1.5, 2, 2.5, 5, 10])
                f = n[n >= a/10**e] if not down else n[n <= a/10**e]
                return float(s * (f[0] if not down else f[-1]) * 10**e)
            sp = sp_override if sp_override else _rn(d)
            if sp == 0: sp = max(_rn(d), 1e-10)
            lo = np.floor(p2 / sp) * sp
            hi = np.ceil(p98 / sp) * sp
            if hi <= lo: hi = lo + sp
            return np.arange(lo, hi + sp/2, sp)

        lev_phi_g = _global_levels(phi_all, num_levels, step)
        lev_psi_g = _global_levels(psi_all, num_levels, step)
        lev_head_g = _global_levels(head_all, num_levels, step)

        # Force common spacing when both phi & psi drawn
        if lev_phi_g is not None and lev_psi_g is not None and step is None:
            sp = min(lev_phi_g[1] - lev_phi_g[0], lev_psi_g[1] - lev_psi_g[0])
            if sp > 0:
                lev_phi_g = np.arange(lev_phi_g[0], lev_phi_g[-1] + sp/2, sp)
                lev_psi_g = np.arange(lev_psi_g[0], lev_psi_g[-1] + sp/2, sp)

        fig, ax = plt.subplots(figsize=(12, 10))

        # ── 各子域委托（统一 levels）──
        for sd in self.subdomains:
            sd.plot(ax=ax, xlim=xlim, ylim=ylim, nx=nx, ny=ny,
                    plottype=plottype, num_levels=num_levels,
                    step=step, percentile=percentile,
                    lev_phi=lev_phi_g, lev_psi=lev_psi_g, lev_head=lev_head_g)

        # ── 界面 ──
        for iface in self.interfaces:
            _, _, _, _, verts = iface
            va = np.array(verts)
            ax.plot(va.real, va.imag, 'k--', lw=2.5, alpha=0.5,
                    label='interface')

        ax.set_title(title, fontsize=14, fontweight='bold')
        fig.tight_layout()

        if savefig:
            fig.savefig(savefig, dpi=dpi)
            print(f"  图已保存至 {savefig}")
        if show:
            plt.show()


# ============================================================
# Part 7d: 多层 RBF 越流求解器 (Fitts 2010 §5)
# ============================================================
class MultiLayerSolver:
    """多层 RBF 越流耦合求解器。

    每层是一个 Subdomain（水平二维 AEM 模型）。层间越流通过
    多二次曲面面积汇 (MultiQuadricAreaSink) 表示，其强度与
    水头差成正比：

        γ_top  = +c·(h_top - h_bot)    (从顶层抽取)
        γ_bot  = -c·(h_top - h_bot)    (注入底层)

    其中 c = K_v / B' (越流系数 [1/T])。

    迭代过程：
      1. 各层内部分别求解 (solve_internal_sweep)
      2. 在 RBF 基函数点计算水头差 → 拟合 RBF 系数
      3. 更新面积汇 → 重复至收敛

    Usage:
        ml = MultiLayerSolver()
        top = ml.add_layer('top', K1=1, K2=1, T=10, b=0, x_ref=0, y_ref=0)
        bot = ml.add_layer('bot', K1=1, K2=1, T=5, b=-10, x_ref=0, y_ref=0)
        top.add_well(0, 0, Q=10)
        # ... add boundaries ...
        ml.add_leakage(top, bot, c=0.01,
                       polygon_verts=[-100-100j, 100-100j, 100+100j, -100+100j],
                       n_basis=16)
        ml.solve()
    """

    def __init__(self):
        self.layers = []
        # (sd_top, sd_bot, c, mq_top, mq_bot, basis_pts)
        self.leakage_pairs = []

    def add_layer(self, name, K1=1.0, K2=1.0, beta=0.0, **kwargs):
        """创建并注册一个水平层。"""
        sd = Subdomain(name, K1, K2, beta, **kwargs)
        self.layers.append(sd)
        return sd

    def add_leakage(self, sd_top, sd_bot, c, polygon_verts, n_basis=16):
        """在两个层之间添加 RBF 越流耦合。

        Parameters
        ----------
        sd_top, sd_bot : Subdomain — 上/下层
        c : float — 越流系数 K_v/B' [1/T]
        polygon_verts : list of complex — 越流区域多边形
        n_basis : int — RBF 基函数数量（网格分布）

        实现基于 Fitts (2010) §5.2 + Strack & Janković (1999)。
        越流强度 γ = c·(h_top - h_bot) 通过 multi-quadric RBF 插值，
        满足 ∇²Φ = γ / √(K1·K2) (Fitts Eq.4)。
        """
        verts = np.array([(v.real, v.imag) if hasattr(v, 'real')
                          else (v[0], v[1]) for v in polygon_verts])
        from matplotlib.path import Path
        path = Path(verts)
        xmin, xmax = verts[:, 0].min(), verts[:, 0].max()
        ymin, ymax = verts[:, 1].min(), verts[:, 1].max()
        # 在边界框内生成网格点，只保留多边形内部的
        n_side = int(np.ceil(np.sqrt(n_basis)))
        xg = np.linspace(xmin, xmax, n_side + 2)[1:-1]
        yg = np.linspace(ymin, ymax, n_side + 2)[1:-1]
        Xg, Yg = np.meshgrid(xg, yg)
        pts = np.column_stack([Xg.ravel(), Yg.ravel()])
        inside = path.contains_points(pts)
        basis_pts = [(float(x), float(y))
                     for (x, y), ok in zip(pts, inside) if ok]

        mq_top = sd_top.add_multi_quadric_area_sink(polygon_verts, basis_pts)
        mq_bot = sd_bot.add_multi_quadric_area_sink(polygon_verts, basis_pts)

        self.leakage_pairs.append(
            (sd_top, sd_bot, c, mq_top, mq_bot, basis_pts))
        return mq_top, mq_bot

    def solve(self, max_iter=50, tol=1e-4, verbose=True, n_inner=2, omega=0.3):
        """迭代求解多层系统。

        Parameters
        ----------
        max_iter : int — 最大外层迭代次数
        tol : float — 收敛容差 (γ 的最大变化)
        verbose : bool — 打印迭代信息
        n_inner : int — 每次外迭代中内层扫描次数
        omega : float — 欠松弛因子 (0 < ω ≤ 1), 默认 0.3
        """
        # 初始化各层 C
        for sd in self.layers:
            sd.init_C()

        # 追踪上一轮的越流强度 (fitted values at basis points)
        gamma_prev = {}
        # 初始化: 零越流
        for pair in self.leakage_pairs:
            _, _, _, mq_top, mq_bot, basis_pts = pair
            n = len(basis_pts)
            key = (id(mq_top), id(mq_bot))
            gamma_prev[key] = np.zeros(n)

        for it in range(1, max_iter + 1):
            # 阶段 A: 各层内部求解
            for sd in self.layers:
                for _ in range(n_inner):
                    sd.solve_internal_sweep()

            # 阶段 B: 更新越流 RBF 系数
            max_dgamma = 0.0
            for pair in self.leakage_pairs:
                sd_top, sd_bot, c, mq_top, mq_bot, basis_pts = pair
                n = len(basis_pts)
                bx = np.array([p[0] for p in basis_pts])
                by = np.array([p[1] for p in basis_pts])

                # 计算目标越流强度 γ = c·(h_top - h_bot)
                gamma_target = np.zeros(n)
                for i in range(n):
                    zpt = complex(bx[i], by[i])
                    gamma_target[i] = c * (sd_top.head(zpt) - sd_bot.head(zpt))

                # 裁剪极端值 (ponytail: 防止第一轮发散)
                gamma_target = np.clip(gamma_target, -10.0, 10.0)

                # 欠松弛: γ_new = ω·γ_target + (1-ω)·γ_old
                key = (id(mq_top), id(mq_bot))
                gamma_relaxed = (omega * gamma_target
                                 + (1 - omega) * gamma_prev[key])

                # 收敛度量: 松弛后的 γ 变化
                dgamma = np.max(np.abs(gamma_relaxed - gamma_prev[key]))
                max_dgamma = max(max_dgamma, dgamma)
                gamma_prev[key] = gamma_relaxed.copy()

                # Fitts 2010 Eq.(4): ∇²Φ = γ / √(K1·K2)
                # MQ area sink 满足 ∇²Φ_E = γ_fitted
                # 因此 γ_fitted = γ / K_hat
                K_hat_top = sd_top.transform.K_hat
                K_hat_bot = sd_bot.transform.K_hat

                # 拟合 RBF 系数（注意缩放）
                # ponytail: scale_factor 已移除，用正确的物理缩放
                mq_top.fit(gamma_relaxed / K_hat_top)   # 顶层: 正越流 = 抽取
                mq_bot.fit(-gamma_relaxed / K_hat_bot)  # 底层: 负越流 = 补给

            if verbose and (it <= 5 or it % 10 == 0):
                print(f"  多层迭代 {it:3d} | max Δγ = {max_dgamma:.2e}")

            if max_dgamma < tol:
                if verbose:
                    print(f"✓ 多层越流求解器收敛！共 {it} 次迭代")
                break
        else:
            if verbose:
                print(f"⚠ 达到最大迭代 {max_iter}，最终 Δγ = {max_dgamma:.2e}")

    def head_at(self, sd, z):
        """在指定层的物理点 z 处求水头。"""
        return sd.head(z)


