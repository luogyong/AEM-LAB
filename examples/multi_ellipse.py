"""Multi-ellipse AEM-LAB examples — multiple interacting area elements (1-5)."""

import numpy as np
import matplotlib.pyplot as plt
from aem import UnifiedAEMSolver


def example_elliptic_lakes(plottype=0):
    """三椭圆湖 + 均匀流"""
    print("=" * 60)
    print("示例1：三椭圆湖系统 (§8.21 基础)")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=1.0e-1, uniform_flow_angle=0.0,
                         k=1.0, x_ref=0.0, y_ref=5000.0)
    s.add_elliptic_lake(complex(-500, 250), a=220, b=120, phi=0.3, head=10.0, order=10)
    s.add_elliptic_lake(complex(350, -200), a=180, b=100, phi=-0.2, head=8.5, order=10)
    s.add_elliptic_lake(complex(50, 400), a=200, b=140, phi=0.8, head=11.0, order=10)
    s.set_reference_head(h_ref=10.0)
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    print("\n开始混合迭代...")
    h = s.solve(max_iter=150, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-800, 800), ylim=(-600, 800),
                title="示例1：三椭圆湖 (§8.21)", plottype=plottype)
    #f2 = s.plot_convergence(h)
    plt.show()



def example_impermeable_ellipses(plottype=0):
    """不透水椭圆绕流"""
    print("\n" + "=" * 60)
    print("示例2：不透水椭圆绕流 (§8.21.2)")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=1.5e-1, uniform_flow_angle=0.0,
                         k=1.0, x_ref=0.0, y_ref=5000.0)
    s.add_impermeable_ellipse(complex(-450, 400), a=180, b=0.18, phi=0.5, order=10)
    s.add_impermeable_ellipse(complex(300, -150), a=150, b=90, phi=-0.3, order=10)
    s.add_impermeable_ellipse(complex(0, -350), a=200, b=100, phi=0.0, order=10)
    s.set_reference_head(h_ref=10.0)
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    h = s.solve(max_iter=150, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-700, 700), ylim=(-700, 500),
                title="示例2：不透水椭圆绕流", plottype=plottype)
    #f2 = s.plot_convergence(h)
    plt.show()


def example_inhomogeneities(plottype=0):
    """椭圆非均质体"""
    print("\n" + "=" * 60)
    print("示例3：椭圆非均质体 (§8.21.3)")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=1.0e-3, uniform_flow_angle=0.0,
                         k=1.0, x_ref=0.0, y_ref=5000.0)
    s.add_inhomogeneity(complex(-200, 200), a=150, b=80, phi=0.3,
                        k_in=100.0, k_out=1.0, order=10)
    s.add_inhomogeneity(complex(250, -150), a=130, b=70, phi=-0.4,
                        k_in=0.01, k_out=1.0, order=10)
    s.add_inhomogeneity(complex(0, -300), a=160, b=100, phi=0.0,
                        k_in=5.0, k_out=1.0, order=10)
    s.set_reference_head(h_ref=10.0)
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    h = s.solve(max_iter=150, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-650, 650), ylim=(-600, 500),
                title="示例3：椭圆非均质体", plottype=plottype)
    #f2 = s.plot_convergence(h)
    plt.show()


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


def example_mixed_all(plottype=0):
    """混合系统"""
    print("\n" + "=" * 60)
    print("示例4：全类型混合系统")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=1.2e-1, uniform_flow_angle=np.pi/8,
                         k=1.0, x_ref=0.0, y_ref=8000.0)
    s.add_elliptic_lake(complex(-400, 300), a=200, b=120, phi=0.2, head=12.0, order=10)
    s.add_elliptic_lake(complex(500, 200), a=180, b=100, phi=-0.3, head=9.0, order=10)
    s.add_circular_lake(x=100, y=-300, radius=130, head=10.5, order=10)
    s.add_impermeable_ellipse(complex(-200, -200), a=160, b=90, phi=0.6, order=10)
    s.add_inhomogeneity(complex(400, -350), a=140, b=80, phi=-0.2,
                        k_in=10.0, k_out=1.0, order=10)
    s.add_elliptical_pond(z_c=complex(-50, 500), a=150, b=60, phi=0.15, N=0.005)
    # 多边形入渗区 (§8.26)：左下区域均匀降雨补给，γ₀<0
    s.add_polygon_area_sink(
        [-650-150j, -500-380j, -250-450j, -150-300j, -350-150j],
        gamma=-0.004)
    s.add_well(x=0, y=0, Q=400)
    s.add_well(x=300, y=100, Q=-250)
    s.add_head_well(x=-650, y=100, head=11.5, r_w=5.0)

    # 定水头组合线汇（弯曲河道，3 段）
    s.add_line_sink_string(
        [700+300j, 650+100j, 600-100j, 550-300j],
        mode='head', head=[11.0, 10.8, 10.6, 10.4])
    # 定强度线汇（小溪段，σ>0 为排泄）
    s.add_line_sink(z1=-700-400j, z2=-400-500j, sigma=0.08)

    # 线双偶极（不透水墙）- 远离面积元避免奇点互相激发
    # 墙放在 x=-750 处，避开椭圆湖1左缘 (x=-600)
    wall_verts = [-200 + 50j, 300 + 500j]
    s.add_line_doublet_string(wall_verts, mode='wall',
                              K_aq=1.0, Kw=0.0, N_per_seg=4)

    s.set_reference_head(h_ref=10.0)
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    h = s.solve(max_iter=20, tol=1e-7)
    s.check_boundary_error()

    # 自定义流线起点（图区范围内的观察点）
    seeds = [
        -700 + 500j,  -700 + 0j,  -700 - 200j,
        -200 + 600j,   200 + 600j,  500 + 500j,
        800 + 400j,    800 + 0j,    800 - 400j,
        -400 + 600j,  -400 - 600j,   0 + 600j, 0-600j,
    ]
    f1 = s.plot(xlim=(-800, 900), ylim=(-700, 650),
                percentile=(0, 100), step=10,
                title="示例4：全类型混合系统（+线汇+多边形面汇+流线追踪）",
                plottype=plottype,
                show_velocity=True, velocity_skip=30,
                streamline_seeds=seeds, streamline_density=1.5,
                streamline_color='crimson', streamline_linewidth=1.4)
    #f2 = s.plot_convergence(h)
    plt.show()


def example_ten_elliptic_lakes(plottype=0):
    """十椭圆湖（图 8.37 型）"""
    print("\n" + "=" * 60)
    print("示例5：十椭圆湖系统（图 8.37 型）")
    print("=" * 60)
    s = UnifiedAEMSolver(uniform_flow_Q0=0.8e-1, uniform_flow_angle=0.0,
                         k=1.0, x_ref=0.0, y_ref=5000.0)
    np.random.seed(42)
    configs = []
    for _ in range(10):
        while True:
            cx, cy = np.random.uniform(-800, 800, 2)
            a = np.random.uniform(40, 120)
            b = np.random.uniform(25, a * 0.8)
            phi = np.random.uniform(0, np.pi)
            head = np.random.uniform(8, 12)
            ok = all(np.hypot(cx-pcx, cy-pcy) > (a+pa)*0.8
                     for (pcx, pcy, pa, pb, pphi, ph) in configs)
            if ok:
                configs.append((cx, cy, a, b, phi, head))
                break
    for cx, cy, a, b, phi, head in configs:
        s.add_elliptic_lake(complex(cx, cy), a, b, phi, head, order=10)
    s.set_reference_head(h_ref=10.0)
    print("\n-- Intersection Check --")
    s.check_all_intersections()
    h = s.solve(max_iter=200, tol=1e-7)
    s.check_boundary_error()
    f1 = s.plot(xlim=(-1000, 1000), ylim=(-1000, 1000),
                title="示例5：十椭圆湖（图 8.37 型）", plottype=plottype)
    #f2 = s.plot_convergence(h)
    plt.show()

