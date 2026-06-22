"""Basic AEM-LAB examples — single-domain analytic elements (0a-0m)."""

import numpy as np
import matplotlib.pyplot as plt
from aem import UnifiedAEMSolver, LineDipoleString, LineDoubletString, LineSink
from aem import Well, PolygonAreaSink, LineDipole, LineDoublet


def example_elliptical_pond(plottype=0):
    """椭圆形池塘（§8.22，Fig. 8.40 风格）"""
    print("\n" + "=" * 60)
    print("示例：椭圆形池塘（§8.22）")
    print("=" * 60)
    # Fig. 8.40 参数： W0/kH = Qx/kH = 0.4,  N/k = 0.01,  a/H=105, b/H=30
    H = 1.0
    s = UnifiedAEMSolver(uniform_flow_Q0=0.4 * H, uniform_flow_angle=0.0,
                         k=1.0, T=H, b=0.0, x_ref=0.0, y_ref=5000.0)
    s.add_elliptical_pond(z_c=complex(0, 0), a=105*H, b=30*H,
                          phi=0.0, N=0.01 * H)
    s.set_reference_head(h_ref=10.0)
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    # 池塘无未知系数，不必迭代；solve 仍会正确处理（Q 已知，系数为空）
    h = s.solve(max_iter=2, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-350, 350), ylim=(-180, 180),
                title="示例：椭圆形池塘 (Fig. 8.40)", plottype=plottype)
    plt.show()


def example_line_sink_chain(plottype=0):
    """首尾相连的组合线汇：弯曲河道示例（§8.23 + LineSinkString）"""
    print("\n" + "=" * 60)
    print("示例：首尾相连的组合线汇（弯曲河道）")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=0.15, uniform_flow_angle=0.0,
                         k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=5000.0)

    # ① 弯曲的定水头河道：6 个节点水头，自动取邻接节点均值作为 5 个段中心目标
    river_nodes = [-600-300j, -400-100j, -100+0j, 150-50j, 400+50j, 600-200j]
    river_heads = [10.6, 10.4, 10.2, 10.0, 9.8, 9.6]
    chain_A = s.add_line_sink_string(river_nodes, mode='head', head=river_heads)

    # ② 另一条定阻力组合溪流（4 段，所有段共用同一水头和阻力）
    creek_nodes = [-500+300j, -300+350j, -100+380j, 100+300j, 300+200j]
    chain_B = s.add_line_sink_string(creek_nodes, mode='resistance',
                                     phi_stream=s.head_to_phi(10.7),
                                     width=3.0, c=2.0)

    s.set_reference_head(h_ref=10.0)
    print(f"\n定水头河道：{chain_A.n_seg} 段，总长 L={chain_A.L_total:.1f}")
    print(f"定阻力溪流：{chain_B.n_seg} 段，总长 L={chain_B.L_total:.1f}")
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    h = s.solve(max_iter=50, tol=1e-7)
    s.check_boundary_error()
    print(f"\n定水头河道总流量 Q = Σσ_iL_i = {chain_A.Q_total:+.3f}")
    print(f"定阻力溪流总流量 Q = Σσ_iL_i = {chain_B.Q_total:+.3f}")
    f1 = s.plot(xlim=(-800, 800), ylim=(-600, 600),
                title="示例：首尾相连的组合线汇", plottype=plottype)
    plt.show()


def example_line_sinks(plottype=0):
    """线汇四种模式综合示例（§8.23）"""
    print("\n" + "=" * 60)
    print("示例：线汇 — 定强度 / 定水头 / 定阻力 / 部分贯入 (§8.23)")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=0.2, uniform_flow_angle=0.0,
                         k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=5000.0)

    # ① 定强度线汇：均匀入渗窄溪流（σ 已知，σ>0 排泄地下水）
    s.add_line_sink(z1=-500-400j, z2=-300-200j, sigma=0.05)

    # ② 定水头线汇：与地下水直接接触的河段（中心水头固定）
    s.add_line_sink_head(z1=-200+100j, z2=200+200j, head=11.0)

    # ③ 定阻力线汇：有溪床阻力的半连通溪流
    s.add_line_sink_resistance(z1=300-300j, z2=500-100j,
                               phi_stream=s.head_to_phi(10.5),
                               width=5.0, c=2.0)

    # ④ 部分贯入线汇：悬挂式溪流（d=4m，H=20m，b=5m）
    s.add_line_sink_partial(z1=-600+200j, z2=-400+400j,
                            phi_stream=s.head_to_phi(11.5),
                            width=5.0, depth=4.0)

    s.set_reference_head(h_ref=10.0)
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    h = s.solve(max_iter=200, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-800, 800), ylim=(-600, 600),
                title="示例：四种线汇", plottype=plottype)
    plt.show()


def example_line_dipole(plottype=0):
    """线偶极综合示例 + §8.549 数值等价性验证（§8.24–§8.25）

    三部分：
      A. 单个线偶极 Ω_ld —— 验证 §8.549：Ω_ld = Ω_ls(σ_eq) + 端点井
      B. 线偶极串（μ 节点连续）—— Figure 8.51 型，端点奇异相互抵消
      C. 线偶极串 + 末端井 —— Figure 8.53 型，仅一条无穷远分支割线
    """
    print("\n" + "=" * 60)
    print("示例：线偶极 (§8.24 Line-Dipole) + §8.549 等价性验证")
    print("=" * 60)

    # ── A. §8.549 数值等价性验证 ──────────────────────
    print("\n[A] §8.549 数值等价性验证: Ω_ld == Ω_ls(σ_eq) + 端点井")
    print("-" * 50)
    ld_test = LineDipole(z1=-100-50j, z2=200+80j, mu1=1.5, mu2=-0.8)
    z_test = np.array([50 + 30j, -200 + 100j, 300 - 200j, 0 + 0j])
    Om_direct = ld_test.omega(z_test)
    Om_via_ls = ld_test.omega_via_linesink(z_test)
    err = np.max(np.abs(Om_direct - Om_via_ls))
    print(f"  σ_eq = (μ₁-μ₂)/L = {ld_test.sigma_equiv:+.5f}")
    print(f"  max |Ω_ld - (Ω_ls + 端点井)| = {err:.3e}   "
          f"{'✓ PASS' if err < 1e-10 else '✗ FAIL'}")

    # ── B. 线偶极串（节点连续，Figure 8.51） ──────────
    print("\n[B] 线偶极串（μ 节点连续，端点井相互抵消）")
    print("-" * 50)
    s = UnifiedAEMSolver(uniform_flow_Q0=0.1, uniform_flow_angle=0.0,
                         k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=5000.0)

    # 首尾 μ=0 的运河：节点 μ 线性上升再回落 → Σσ_jL_j = 0，纯内部循环
    canal_verts = [-500-300j, -200-200j, 100-100j, 400+0j, 600+200j]
    canal_mu = [0.0, 1.2, 2.0, 1.0, 0.0]
    chain1 = s.add_line_dipole_string(canal_verts, canal_mu,
                                      add_tail_wells=False)
    print(f"  顶点数 = {len(canal_verts)}, 段数 = {chain1.n_seg}")
    print(f"  Q_total = μ₀-μ_n = {chain1.Q_total:+.3f}  (应 ≈ 0)")
    print(f"  总长度 L = {chain1.L_total:.2f}")

    # ── C. 线偶极替代线汇串（Figure 8.53，末端井方案） ──
    print("\n[C] 线偶极串 + 末端井（Figure 8.53 方案）")
    print("-" * 50)
    # 等效 σ=0.04 的 3 段直线溪流。取 μ_0=σL₀=σ·L_total/n，
    # 使仅末端节点残留一个井（+μ_n），起点井 -μ_0 由末端井补偿。
    stream_verts = [-400+200j, -200+300j, 100+400j, 400+500j]
    sig_eq = 0.04
    # μ 线性下降：μ_j = (n-j)/n · σ L_total
    L_tot = sum(abs(stream_verts[i+1] - stream_verts[i])
                for i in range(3))
    Lcum = [0.0]
    for i in range(3):
        Lcum.append(Lcum[-1] + abs(stream_verts[i+1] - stream_verts[i]))
    stream_mu = [sig_eq * (L_tot - xi) for xi in Lcum]   # μ_0 最大，μ_n=0
    chain2 = s.add_line_dipole_string(stream_verts, stream_mu,
                                      add_tail_wells=True)
    print(f"  节点 μ = {[f'{m:+.3f}' for m in stream_mu]}")
    print(f"  等效 σ_j = {[f'{x:+.4f}' for x in chain2.sigmas_equiv]}")
    print(f"  Q_total = μ₀-μ_n = {chain2.Q_total:+.3f}  "
          f"(= σ·L = {sig_eq*L_tot:+.3f})")
    print(f"  自动生成末端井: {len(chain2.end_wells)} 个")

    s.set_reference_head(h_ref=10.0)
    h = s.solve(max_iter=100, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-800, 800), ylim=(-600, 700),
                title="示例：线偶极 + 线偶极串（§8.24–§8.25）",
                plottype=plottype)
    plt.show()



def _subdivide_wall_vertices(vertices, closed, target_length=12.0):
    """细分墙体顶点使每段长度 <= target_length"""
    result = [vertices[0]]
    n = len(vertices)
    loop_end = n if closed else n - 1
    for i in range(loop_end):
        z1 = vertices[i]
        z2 = vertices[(i + 1) % n]
        L = abs(z2 - z1)
        n_sub = max(1, int(np.ceil(L / target_length)))
        for j in range(1, n_sub + 1):
            result.append(z1 + (z2 - z1) * j / n_sub)
    if closed:
        pass  # result already includes closing point
    return result

def example_line_doublet(plottype=0):
    """线双偶极综合示例（与 line-dipole 对偶）

    五部分：
      A. 单段 doublet 对偶关系验证：Ω_doublet = -i × Ω_dipole
      B. 多段闭合不透水墙（solve_wall, Kw=0）
      C. 多段闭合透水墙（solve_wall, Kw>0）
      D. 多边形非均质体（solve_inhomogeneity）
      E. 给定水头边界条件（solve_head, L形裂隙）
    """
    print("\n" + "=" * 60)
    print("示例：线双偶极 (Line-Doublet，与 Line-Dipole 对偶)")
    print("=" * 60)

    # was_interactive = plt.isinteractive()
    # plt.ioff()  # 禁用交互模式，避免空白窗口

    # ── A. 对偶关系验证 ────────────────────────────────
    print("\n[A] 对偶关系验证: Ω_doublet = -i × Ω_dipole")
    print("-" * 50)

    # 创建相同参数的 dipole 和 doublet
    z1, z2 = -100+0j, 100+0j
    strength1, strength2 = 1.5, -0.8

    ld_dipole = LineDipole(z1, z2, mu1=strength1, mu2=strength2)
    ld_doublet = LineDoublet(z1, z2, lambda1=strength1, lambda2=strength2)

    z_test = np.array([0+50j, 50+30j, -50+30j])
    omega_dipole = ld_dipole.omega(z_test)
    omega_doublet = ld_doublet.omega(z_test)

    # 验证对偶关系
    ratio = omega_doublet / (-1j * omega_dipole)
    err = np.max(np.abs(ratio - 1.0))

    print(f"  测试点数: {len(z_test)}")
    print(f"  max |Omega_doublet / (-i*Omega_dipole) - 1| = {err:.3e}")
    print(f"  {'[OK] 对偶关系验证通过' if err < 1e-10 else '[FAIL] 对偶关系验证失败'}")

    # ── B. 闭合矩形不透水墙 (自动细分) ──────────
    print("\n[B] 闭合矩形不透水墙 (solve_wall, Kw=0)")
    print("-" * 50)
    s1 = UnifiedAEMSolver(uniform_flow_Q0=1.0, uniform_flow_angle=0.0,
                          k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=1000.0)
    lds_rect = s1.add_line_doublet_string(
        [-250-150j, 250-150j, 250+150j, -250+150j],
        mode='wall', closed=True, K_aq=1.0, Kw=0.0, N_per_seg=4)
    print(f"  段数: {len(lds_rect.segments)} (自动细分)")
    s1.set_reference_head(h_ref=10.0)
    h1 = s1.solve(max_iter=50, tol=1e-6, verbose=False)

    # 高阶对比
    s1_ho = UnifiedAEMSolver(uniform_flow_Q0=1.0, uniform_flow_angle=0.0,
                              k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=1000.0)
    s1_ho.add_line_doublet_string(
        [-250-150j, 250-150j, 250+150j, -250+150j],
        mode='wall', closed=True, order=20, K_aq=1.0, Kw=0.0, N_per_seg=15)
    s1_ho.set_reference_head(h_ref=10.0)
    s1_ho.solve(max_iter=50, tol=1e-6, verbose=False)
    psi_samples = [np.imag(s1.omega_uniform(seg.z_of_Z(0.0+1e-7j))
                 + s1.omega_all_elements(seg.z_of_Z(0.0+1e-7j)))
                 for seg in lds_rect.segments]
    print(f"  Psi_std={np.std(psi_samples):.3e} [{len(h1)}iter]")

    # ── C. 多段闭合透水墙 (细分) ────────────────
    print("\n[C] 多段闭合透水墙 (solve_wall, Kw>0, 六边形, 细分)")
    print("-" * 50)

    s2 = UnifiedAEMSolver(uniform_flow_Q0=0.8, uniform_flow_angle=np.pi/8,
                          k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=1000.0)
    R, Kw, Dw = 200, 0.05, 0.8
    hex_v = [R*np.exp(1j*ang) for ang in np.linspace(0,2*np.pi,7)]
    lds_hex = s2.add_line_doublet_string(hex_v, mode='wall',
                                         K_aq=1.0, Kw=Kw, Dw=Dw, N_per_seg=4)
    cw = Kw/(1.0*Dw)
    print(f"  段数: {len(lds_hex.segments)} (六边形 R={R}, cw={cw:.3f})")
    s2.set_reference_head(h_ref=10.0)
    h2 = s2.solve(max_iter=50, tol=1e-6, verbose=False)

    s2_ho = UnifiedAEMSolver(uniform_flow_Q0=0.8, uniform_flow_angle=np.pi/8,
                              k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=1000.0)
    hex_v = [200*np.exp(1j*ang) for ang in np.linspace(0,2*np.pi,7)]
    s2_ho.add_line_doublet_string(hex_v, mode='wall', closed=True, order=20,
                                  K_aq=1.0, Kw=0.05, Dw=0.8, N_per_seg=15)
    s2_ho.set_reference_head(h_ref=10.0)
    s2_ho.solve(max_iter=50, tol=1e-6, verbose=False)
    print(f"  收敛: {len(h2)} 次迭代 [OK]")

    # ── D. 多边形非均质体 (细分) ────────────────
    print("\n[D] 多边形非均质体 (solve_inhomogeneity, 五边形, 细分)")
    print("-" * 50)
    
    k_in, k_out = 0.2, 1.0
    s3 = UnifiedAEMSolver(uniform_flow_Q0=1.2, uniform_flow_angle=-np.pi/12,
                          k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=1000.0)
    pent_v = [180*np.exp(1j*ang) for ang in np.linspace(0,2*np.pi,6)]
    lds_pent = s3.add_line_doublet_string(pent_v, mode='inhomogeneity',
                                          k_in=k_in, k_out=k_out, N_per_seg=4)
    print(f"  段数: {len(lds_pent.segments)} (五边形 R={R}, k_in/out={k_in}/{k_out})")
    s3.set_reference_head(h_ref=10.0)
    h3 = s3.solve(max_iter=50, tol=1e-6, verbose=False)

    s3_ho = UnifiedAEMSolver(uniform_flow_Q0=1.2, uniform_flow_angle=-np.pi/12,
                              k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=1000.0)
    pent_v = [180*np.exp(1j*ang) for ang in np.linspace(0,2*np.pi,6)]
    s3_ho.add_line_doublet_string(pent_v, mode='inhomogeneity', closed=True, order=20,
                                  k_in=0.2, k_out=1.0, N_per_seg=12)
    s3_ho.set_reference_head(h_ref=10.0)
    s3_ho.solve(max_iter=50, tol=1e-6, verbose=False)
    print(f"  收敛: {len(h3)} 次迭代 [OK]")

    # ── E. 给定水头边界条件 (细分) ────────────────
    print("\n[E] 给定水头边界条件 (solve_head, L形, 细分)")
    print("-" * 50)

    s4 = UnifiedAEMSolver(uniform_flow_Q0=0.9, uniform_flow_angle=np.pi/6,
                          k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=1000.0)
    head_nodes =[12, 10, 8]  # 水头节点：起点12m，中点10m，终点8m
    lds_frac = s4.add_line_doublet_string(
        [-200-100j, 0-100j, 0+100j], mode='head',
                                              head_nodes=head_nodes, N_per_seg=4)

    print(f"  段数: {len(lds_frac.segments)} (L形, head=[12,10,8])")
    s4.set_reference_head(h_ref=10.0)
    h4 = s4.solve(max_iter=50, tol=1e-6, verbose=False)

    s4_ho = UnifiedAEMSolver(uniform_flow_Q0=0.9, uniform_flow_angle=np.pi/6,
                              k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=1000.0)
    s4_ho.add_line_doublet_string(
        [-200-100j, 0-100j, 0+100j], mode='head', order=20,
        head_nodes=[12.0, 10.0, 8.0], N_per_seg=12)
    s4_ho.set_reference_head(h_ref=10.0)
    s4_ho.solve(max_iter=50, tol=1e-6, verbose=False)
    print(f"  [{len(h4)}iter] head auto-interp OK")

    # ── 绘图：高低阶叠加 ──────────────────────
    print("\n[绘图] 生成高低阶叠加流网图")
    print("-" * 50)

    for case_name, s_lo, s_hi, xlim, ylim, fname, title in [
        ("B", s1, s1_ho, (-500, 500), (-400, 400),
         'example_doublet_B_impermeable_rect.png', 'B: 矩形不透水墙'),
        ("C", s2, s2_ho, (-400, 400), (-400, 400),
         'example_doublet_C_permeable_hex.png', 'C: 六边形透水墙'),
        ("D", s3, s3_ho, (-400, 400), (-400, 400),
         'example_doublet_D_inhomo_pent.png', 'D: 五边形非均质体'),
        ("E", s4, s4_ho, (-400, 400), (-300, 300),
         'example_doublet_E_head_Lshape.png', 'E: L形给定水头'),
    ]:
        print(f"  绘制场景 {case_name}: {title}...")
        try:
            fig, ax = plt.subplots(figsize=(12, 10))
            x = np.linspace(xlim[0], xlim[1], 120)
            y = np.linspace(ylim[0], ylim[1], 100)
            Xg, Yg = np.meshgrid(x, y); Zg = Xg + 1j*Yg

            # 高阶：粗实线
            Om_hi = s_hi.omega_uniform(Zg) + s_hi.omega_wells(Zg) + s_hi.omega_all_elements(Zg) + s_hi.C
            ax.contour(Xg, Yg, np.real(Om_hi), levels=20, colors='blue', linewidths=1.5, alpha=0.8)
            ax.contour(Xg, Yg, np.imag(Om_hi), levels=20, colors='red', linewidths=1.5, alpha=0.8)

            # 低阶：细虚线
            Om_lo = s_lo.omega_uniform(Zg) + s_lo.omega_wells(Zg) + s_lo.omega_all_elements(Zg) + s_lo.C
            ax.contour(Xg, Yg, np.real(Om_lo), levels=20, colors='blue', linewidths=0.5, alpha=0.5, linestyles='dashed')
            ax.contour(Xg, Yg, np.imag(Om_lo), levels=20, colors='red', linewidths=0.5, alpha=0.5, linestyles='dashed')

            from matplotlib.lines import Line2D
            ax.legend(handles=[
                Line2D([0],[0],color='blue',lw=1.5,label='Phi hi'),
                Line2D([0],[0],color='red',lw=1.5,label='Psi hi'),
                Line2D([0],[0],color='blue',lw=0.5,ls='--',label='Phi lo'),
                Line2D([0],[0],color='red',lw=0.5,ls='--',label='Psi lo')],
                loc='upper right')
            # 画线单元边界
            segs = list(s_hi.line_doublet_strings[0]._iter_segments)
            for seg in segs:
                ax.plot([seg.z1.real, seg.z2.real], [seg.z1.imag, seg.z2.imag],
                        'k-', linewidth=2.5, zorder=5)
            # 闭合多边形补最后一段
            if len(segs) >= 3 and abs(segs[0].z1 - segs[-1].z2) > 1e-6:
                ax.plot([segs[-1].z2.real, segs[0].z1.real],
                        [segs[-1].z2.imag, segs[0].z1.imag],
                        'k-', linewidth=2.5, zorder=5)
            ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect('equal')
            ax.set_title(title + ' (实线=高阶, 虚线=低阶)')
            plt.savefig(fname, dpi=150, bbox_inches='tight')
            plt.show()
            print(f"    已保存: {fname}")            
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"    场景 {case_name} 绘图失败: {e}")
        
    print("\n所有场景绘图完成！")



def example_lake_vs_dipole(plottype=0):
    """EllipticLake Q=0 vs LineDipole 等势裂隙对比 (b→0 极限验证)

    三列对比：
      左  — EllipticLake Q=0, b=0.02, 45°
      中  — LineDipole equipotential (新 solver 接口)
      右  — 差值 ΔΦ / ΔΨ
    """
    print("\n" + "=" * 60)
    print("示例0m：EllipticLake Q=0 vs LineDipole 等势裂隙（b→0 验证）")
    print("=" * 60)

    Q0 = 1.0
    a_lake, b_lake, phi_lake = 1.0, 0.02, np.pi / 4

    # ── A. EllipticLake Q=0 ──────────────────────────────────
    s_lake = UnifiedAEMSolver(uniform_flow_Q0=Q0, k=1.0, T=1.0, b=0.0,
                              x_ref=1e6, y_ref=0.0)
    lake = s_lake.add_elliptic_lake(0+0j, a_lake, b_lake, phi_lake,
                                    Q=0.0, order=30)
    s_lake.solve(max_iter=200, tol=1e-12, verbose=False)
    print(f"  EllipticLake: h_bnd={lake.head:.6f}  "
          f"max|alpha|={np.max(np.abs(lake.alpha)):.2e}")

    # ── B. LineDipole equipotential ───────────────────────────
    L = 2 * a_lake
    z1 = -L / 2 * np.exp(1j * phi_lake)
    z2 =  L / 2 * np.exp(1j * phi_lake)
    N_seg = 20
    verts = [z1 + (z2 - z1) * (i / N_seg) for i in range(N_seg + 1)]

    s_dip = UnifiedAEMSolver(uniform_flow_Q0=Q0, k=1.0, T=1.0, b=0.0,
                             x_ref=1e6, y_ref=0.0)
    chain = s_dip.add_line_dipole_string(
        verts, mode='equipotential', Q_net=0.0, N_per_seg=5)
    s_dip.solve(max_iter=50, tol=1e-8, verbose=False)
    print(f"  LineDipole:   C_phi={chain.C_phi:.6f}  "
          f"Q_total={chain.Q_total:.2e}")

    # ── 流场网格 ──────────────────────────────────────────────
    x = np.linspace(-3, 3, 240)
    y = np.linspace(-2.5, 2.5, 200)
    Xg, Yg = np.meshgrid(x, y)
    Zg = Xg + 1j * Yg
    outside = lake.map.is_outside(Zg)

    # 椭圆湖流场（湖外）
    W_lake = (s_lake.omega_uniform(Zg) + s_lake.omega_wells(Zg)
              + s_lake.omega_all_elements(Zg) + s_lake.C)
    Phi_l = np.where(outside, np.real(W_lake), np.nan)
    Psi_l = np.where(outside, np.imag(W_lake), np.nan)

    # LineDipole 流场（全场）
    W_dip = (s_dip.omega_uniform(Zg) + s_dip.omega_wells(Zg)
             + s_dip.omega_all_elements(Zg) + s_dip.C)
    Phi_d = np.real(W_dip)
    Psi_d = np.imag(W_dip)

    dPhi = Phi_l - Phi_d
    dPsi = Psi_l - Psi_d
    print(f"  max|ΔΦ| = {np.nanmax(np.abs(dPhi)):.4f}")
    print(f"  max|ΔΨ| = {np.nanmax(np.abs(dPsi)):.4f}")

    # ── 绘图 ─────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    lev_phi = np.linspace(-3, 3, 31)
    lev_psi = np.linspace(-3, 3, 21)

    panels = [
        (Phi_l, Psi_l, f'EllipticLake Q=0  b={b_lake}  45°\nh_bnd={lake.head:.4f}'),
        (Phi_d, Psi_d, f'LineDipole equipotential\nC_phi={chain.C_phi:.4f}'),
        (dPhi,  None,  'ΔΦ = lake − dipole'),
        (dPsi,  None,  'ΔΨ = lake − dipole'),
    ]
    for ax, (dat, psi_dat, ttl) in zip(axes.flat, panels):
        if psi_dat is None:
            vmx = 0.3
            cf = ax.contourf(Xg, Yg, dat,
                             levels=np.linspace(-vmx, vmx, 41),
                             cmap='RdBu_r', extend='both')
        else:
            cf = ax.contourf(Xg, Yg, dat, levels=lev_phi,
                             cmap='RdBu_r', extend='both')
            ax.contour(Xg, Yg, psi_dat, levels=lev_psi,
                       colors='green', linewidths=0.7, alpha=0.7)
        ax.plot([z1.real, z2.real], [z1.imag, z2.imag], 'k-', lw=2.5)
        zb, _ = lake.map.boundary_points(100)
        ax.plot(zb.real, zb.imag, 'k--', lw=0.8, alpha=0.5)
        ax.set_xlim(-3, 3); ax.set_ylim(-2.5, 2.5)
        ax.set_aspect('equal'); ax.set_title(ttl)
        plt.colorbar(cf, ax=ax, shrink=0.85)

    plt.suptitle('EllipticLake Q=0 vs LineDipole equipotential (b→0)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    if plottype == 0:
        plt.show()


def example_polygon_area_sink(plottype=0):
    """多边形面汇 (§8.26 area-sink in polygon) 验证算例。

    三部分：
      A. 远场退化为等效井 Q = γ₀·A 的数值验证
      B. 单个不规则多边形面汇 + 均匀流 + 参考点势 — 流网图
      C. 内外势函数沿穿越边界的剖面（验证 Φ 连续）
    """
    print("\n" + "=" * 60)
    print("示例 0j：多边形面汇 (§8.26 Area-Sink in Polygon)")
    print("=" * 60)

    # ── A. 远场退化为等效井：将面汇与同流量点井在远场比较 ──
    # 注：Ω 仅在常数意义下定义，所以这里比较 ΔΩ = Ω(z) - Ω(z_ref) 与
    #     ΔΩ_well = (γA/2π)·[ln(z-z₁) - ln(z_ref-z₁)]，可消除附加常数 (§8.26.2)。
    print("\n[A] 远场对照: ΔΩ_面汇 → (γA / 2π)·ln((z-z₁)/(z_ref-z₁))  (§8.26.2)")
    print("-" * 50)
    pent = [200 + 0j, 100 + 250j, -180 + 180j, -200 - 100j, 80 - 220j]
    gamma0 = -0.02       # 降雨入渗（γ<0 = 补给）
    pas_test = PolygonAreaSink(pent, gamma=gamma0)
    Q_eq = pas_test.Q
    print(f"  顶点数 n = {pas_test.n}, 面积 A = {pas_test.A:.2f}, "
          f"γ₀ = {pas_test.gamma:+.4g}")
    print(f"  等效井流量 Q = γ·A = {Q_eq:+.3f}")

    z1_pas = pas_test.vertices[0]
    z_ref_far = 1e6 + 0j
    Om_ref = pas_test.omega(z_ref_far)
    Om_well_ref = Q_eq / (2 * np.pi) * np.log(z_ref_far - z1_pas)

    z_far = np.array([3000 + 0j, -2500 + 1500j, 0 - 4000j, 4500 + 3000j])
    d_Om = np.array([pas_test.omega(z) - Om_ref for z in z_far])
    d_well = Q_eq / (2 * np.pi) * np.log(z_far - z1_pas) - Om_well_ref
    err_abs = np.abs(d_Om - d_well)
    rel = err_abs / np.maximum(np.abs(d_Om), 1e-30)
    print(f'{"z":>22}  {"|ΔΩ|":>11}  {"|ΔΩ-ΔΩ_井|":>13}  {"相对":>8}')
    for zp, a, e, r in zip(z_far, d_Om, err_abs, rel):
        print(f'{str(zp):>22}  {abs(a):11.4f}  {e:13.4e}  {r*100:6.3f}%')
    print('(随 |z|→∞ 衰减为 O(1/|z|²)，即 §8.26.4 全纯性的高阶效应)')

    # ── B. 主算例：均匀流 + 不规则六边形入渗区 ──
    print("\n[B] 主算例：均匀流 + 六边形入渗区，求解水位场")
    print("-" * 50)
    s = UnifiedAEMSolver(uniform_flow_Q0=0.1, uniform_flow_angle=0.0,
                         k=1.0, T=20.0, b=0.0, x_ref=0.0, y_ref=5000.0)
    poly = [-300 + 0j, -200 - 220j, 150 - 250j, 320 - 50j,
            240 + 180j, -100 + 230j]
    pas = s.add_polygon_area_sink(poly, gamma=-0.015)   # 入渗补给
    s.set_reference_head(h_ref=10.0)
    h = s.solve(max_iter=20, tol=1e-7)
    s.check_boundary_error()

    # ── C. 穿越边界的势函数剖面：验证 Φ 连续 ──
    print("\n[C] 穿越多边形边界的 Φ 剖面 (§8.554, 应连续)")
    print("-" * 50)
    # 沿 y=0 横切；以小偏移 ε=1e-3 在每个穿越点两侧取邻近样点比较
    eps = 1e-3
    xs_grid = np.linspace(-500, 500, 401)
    inside_grid = pas.is_inside(xs_grid + 0j)
    flips = np.where(inside_grid[1:] != inside_grid[:-1])[0]
    jumps = []
    for k in flips:
        # 二分法定位边界精确位置（在 [xs_grid[k], xs_grid[k+1]] 内）
        a, b = xs_grid[k], xs_grid[k + 1]
        for _ in range(40):
            mid = 0.5 * (a + b)
            if pas.is_inside(np.array([mid + 0j]))[0] == inside_grid[k]:
                a = mid
            else:
                b = mid
        x_b = 0.5 * (a + b)
        z_in  = (x_b - eps if inside_grid[k] else x_b + eps) + 0j
        z_out = (x_b + eps if inside_grid[k] else x_b - eps) + 0j
        Phi_in  = s.phi_total(np.atleast_1d(z_in))[0]
        Phi_out = s.phi_total(np.atleast_1d(z_out))[0]
        jumps.append(abs(Phi_in - Phi_out))
        print(f'  穿越 x≈{x_b:+.2f}: Φ_in={Phi_in:+.4f}  Φ_out={Phi_out:+.4f}  '
              f'|ΔΦ|={jumps[-1]:.3e}')
    print(f'  穿越点数 = {len(flips)},  max|ΔΦ| = '
          f'{max(jumps) if jumps else 0:.3e}  (应≈连续)')

    f1 = s.plot(xlim=(-600, 600), ylim=(-500, 500),
                title="示例 0j：多边形面汇 (§8.26)",
                plottype=plottype)
    plt.show()


def example_flux_specified_lakes(plottype=0):
    """定流量边界条件（求水头）示例 — 含自洽性验证。

    三个子算例：
      A. 自洽性验证：先用定水头求解 → 再用求出的 Q 做定流量求解 → 验证 h 一致
      B. 混合系统：一个定水头湖 + 一个定流量湖 + 均匀流
      C. Q=0 圆湖：零流量圆湖在均匀流中的水头（应与远场水头一致）
    """
    print("\n" + "=" * 60)
    print("示例0l：定流量边界（求水头） — 含自洽性验证")
    print("=" * 60)

    h_ref = 10.0  # 参考水头

    # ═══════════════════════════════════════════════════════════
    # A. 自洽性验证
    # ═══════════════════════════════════════════════════════════
    print("\n── A. 自洽性验证 ──")
    print("步骤1：定水头求解（已知 h，求 Q）")

    s_head = UnifiedAEMSolver(uniform_flow_Q0=0.1, uniform_flow_angle=np.pi/4,
                               k=1.0, x_ref=1e6, y_ref=0.0)
    s_head.set_reference_head(h_ref)

    # 一个圆湖 + 一个椭圆湖（均定水头）
    cl1 = s_head.add_circular_lake(-300, 200, 80, head=12.0, order=10)
    el1 = s_head.add_elliptic_lake(complex(300, -100), a=100, b=50,
                                    phi=np.pi/6, head=8.0, order=10)

    s_head.solve(max_iter=200, tol=1e-5, verbose=True)
    s_head.check_boundary_error()

    Q_circ = cl1.Q
    Q_ellip = el1.Q
    print(f"\n  → 定水头解得: Q_circ={Q_circ:.6f}, Q_ellip={Q_ellip:.6f}")

    print("\n步骤2：定流量求解（用步骤1的 Q，验证 h 一致）")

    s_flux = UnifiedAEMSolver(uniform_flow_Q0=0.1, uniform_flow_angle=np.pi/4,
                               k=1.0, x_ref=1e6, y_ref=0.0)
    s_flux.set_reference_head(h_ref)

    cl2 = s_flux.add_circular_lake(-300, 200, 80, Q=Q_circ, order=10)
    el2 = s_flux.add_elliptic_lake(complex(300, -100), a=100, b=50,
                                    phi=np.pi/6, Q=Q_ellip, order=10)

    s_flux.solve(max_iter=200, tol=1e-5, verbose=True)
    s_flux.check_boundary_error()

    err_circ = abs(cl2.head - 12.0)
    err_ellip = abs(el2.head - 8.0)
    print(f"\n  → 定流量解得: h_circ={cl2.head:.6f} (目标 12.0, 误差 {err_circ:.2e})")
    print(f"                 h_ellip={el2.head:.6f} (目标 8.0, 误差 {err_ellip:.2e})")
    if err_circ < 1e-3 and err_ellip < 1e-3:
        print("  ✅ 自洽性验证通过！")
    else:
        print("  ⚠️ 自洽性验证存在偏差，请检查收敛参数")

    s_flux.plot(xlim=(-800, 800), ylim=(-500, 500), nx=400, ny=400,
                title="示例0l-A：定流量 — 自洽性验证 (两个湖, Q 由上一步定水头解出)",
                plottype=plottype, savefig='0l-A_self_consistent.png')

    # ═══════════════════════════════════════════════════════════
    # B. 混合系统：定水头 + 定流量
    # ═══════════════════════════════════════════════════════════
    print("\n── B. 混合系统：定水头湖 + 定流量湖 ──")

    s_mix = UnifiedAEMSolver(uniform_flow_Q0=0.15, uniform_flow_angle=np.pi/6,
                              k=1.0, x_ref=1e6, y_ref=0.0)
    s_mix.set_reference_head(h_ref)

    # 定水头湖（Q 待求）
    s_mix.add_circular_lake(-200, 150, 60, head=11.0, order=10)
    # 定流量湖（h 待求）— 给定抽取量
    s_mix.add_elliptic_lake(complex(250, -80), a=80, b=40,
                             phi=-np.pi/8, Q=-0.5, order=10)

    s_mix.solve(max_iter=200, tol=1e-5, verbose=True)
    s_mix.check_boundary_error()

    s_mix.plot(xlim=(-600, 600), ylim=(-400, 400), nx=400, ny=400,
               title="示例0l-B：混合系统（左: 定水头圆湖, 右: 定流量椭湖）",
               plottype=plottype, savefig='0l-B_mixed_head_flux.png')

    # ═══════════════════════════════════════════════════════════
    # C. Q=0 圆湖：零流量等势面的水头
    # ═══════════════════════════════════════════════════════════
    print("\n── C. Q=0 圆湖：零流量等势面 ──")

    s_q0 = UnifiedAEMSolver(uniform_flow_Q0=0.1, uniform_flow_angle=0.0,
                             k=1.0, x_ref=1e6, y_ref=0.0)
    s_q0.set_reference_head(h_ref)

    s_q0.add_circular_lake(0, 0, 80, Q=0.0, order=10)

    s_q0.solve(max_iter=200, tol=1e-5, verbose=True)
    s_q0.check_boundary_error()

    # Q=0 的圆形湖：相当于一个不透水的圆形障碍物，但由于边界是等势面
    # （而非流线），其水头会略高于远场（流动被阻挡，上游壅高）
    # 注：这不等于 ImpermeableEllipse（后者是流线边界 Ψ=const）
    h_q0_circ = [lake.head for lake in s_q0.circular_lakes
                 if getattr(lake, 'bc_type', 'head') == 'flux'][0]
    print(f"\n  Q=0 圆湖水头 = {h_q0_circ:.4f} (远场参考 = {h_ref})")
    print("  注：Q=0 等势面圆湖 ≠ 不透水圆（前者 Φ=const，后者 Ψ=const）")

    s_q0.plot(xlim=(-600, 600), ylim=(-400, 400), nx=400, ny=400,
              title="示例0l-C：Q=0 等势面圆湖（非不透水！对比 Ψ=const 的绕流）",
              plottype=plottype, savefig='0l-C_Q0_circular_lake.png')


def example_single_inhomogeneity(plottype=0):
    """单一椭圆非均质体 + 均匀流 (§8.21.4 基础)"""
    print("\n" + "=" * 60)
    print("示例0d：单一椭圆非均质体（§8.21.4 基础）")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=1.0e-1, uniform_flow_angle=0.0,
                         k=1.0, x_ref=0.0, y_ref=5000.0)
    s.add_inhomogeneity(complex(0, 0), a=250, b=100, phi=np.pi/6,
                        k_in=10.0, k_out=1.0, order=10)
    s.set_reference_head(h_ref=10.0)
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    print("\n开始混合迭代...")
    h = s.solve(max_iter=100, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-600, 600), ylim=(-500, 500),
                title="示例0d：单一椭圆非均质体 — 均匀流 (§8.21.4)",
                plottype=plottype)
    #f2 = s.plot_convergence(h)
    plt.show()


def example_head_well(plottype=0):
    """定水头井：井壁水头给定，Q 由系统求解"""
    print("\n" + "=" * 60)
    print("示例0e：定水头井（specified-head well）")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=1e-2, uniform_flow_angle=np.pi/6,
                         k=1.0, x_ref=0.0, y_ref=5000.0)
    # 一口注水井（高头）+ 一口抽水井（低头）
    s.add_head_well(x=-200, y=0, head=12.0, r_w=0.3)
    s.add_head_well(x=200, y=0, head=8.0, r_w=0.3)
    s.set_reference_head(h_ref=10.0)
    print("\n开始混合迭代...")
    h = s.solve(max_iter=100, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-600, 600), ylim=(-500, 500),
                title="示例0e：定水头井 (h_w 给定，Q 求解)",
                plottype=plottype)
    f2 = s.plot_convergence(h)
    plt.show()



def example_single_circular_lake(plottype=0):
    """单一圆湖 + 均匀流 (§8.16 基础)"""
    print("\n" + "=" * 60)
    print("示例0a：单一圆形湖（§8.16 基础）")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=1.0e-1, uniform_flow_angle=0.0,
                         k=1.0, x_ref=0.0, y_ref=5000.0)
    s.add_circular_lake(x=0, y=0, radius=150, head=10.0, order=10)
    # s.set_reference_head(h_ref=10.0)
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    print("\n开始混合迭代...")
    h = s.solve(max_iter=100, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-600, 600), ylim=(-500, 500),
                title="示例0a：单一圆形湖 — 均匀流绕圆湖 (§8.16)",
                plottype=plottype)
    #f2 = s.plot_convergence(h)
    plt.show()


def example_single_elliptic_lake(plottype=0):
    """单一椭圆湖 + 均匀流 (§8.21 基础)"""
    print("\n" + "=" * 60)
    print("示例0b：单一椭圆湖（§8.21 基础）")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=1.0e-1, uniform_flow_angle=0.0,
                         k=1.0, x_ref=0.0, y_ref=5000.0)
    s.add_elliptic_lake(complex(0, 0), a=250, b=100, phi=np.pi/6, head=10.0, order=10)
    # s.set_reference_head(h_ref=10.0)
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    print("\n开始混合迭代...")
    h = s.solve(max_iter=100, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-600, 600), ylim=(-500, 500),
                title="示例0b：单一椭圆湖 — 均匀流绕椭圆湖 (§8.21)",
                plottype=plottype)
    #f2 = s.plot_convergence(h)
    plt.show()


def example_multi_circular_lakes(plottype=0):
    """五圆湖 + 均匀流 (§8.16 多湖系统)"""
    print("\n" + "=" * 60)
    print("示例0c：五圆形湖系统（§8.16 多湖系统）")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=1.0e-1, uniform_flow_angle=np.pi/12,
                         k=1.0, x_ref=0.0, y_ref=5000.0)
    s.add_circular_lake(x=-400, y=250, radius=140, head=12.0, order=10)
    s.add_circular_lake(x=300, y=200, radius=120, head=9.0, order=10)
    s.add_circular_lake(x=0, y=-250, radius=160, head=10.5, order=10)
    s.add_circular_lake(x=500, y=-300, radius=100, head=8.0, order=10)
    s.add_circular_lake(x=-350, y=-350, radius=110, head=11.0, order=10)
    s.set_reference_head(h_ref=10.0)
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    print("\n开始混合迭代...")
    h = s.solve(max_iter=150, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-700, 800), ylim=(-600, 600),
                title="示例0c：五圆形湖 — 均匀流多圆湖系统 (§8.16)",
                plottype=plottype)
    #f2 = s.plot_convergence(h)
    plt.show()


