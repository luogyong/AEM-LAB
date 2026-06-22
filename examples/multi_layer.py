"""Multi-layer AEM-LAB example — RBF leakage coupling (7)."""

import numpy as np
import matplotlib.pyplot as plt
from aem import MultiLayerSolver


def example_7(plottype=0):
    """算例7: 双层 RBF 越流 — 上下两层水头差驱动越流交换"""
    print("\n" + "=" * 60)
    print("算例7：双层 RBF 越流耦合")
    print("=" * 60)

    W, H = 40.0, 30.0       # ponytail: 小域避免 r²/r³ 项发散
    c_leak = 0.01            # 越流系数 K_v/B'
    N_bnd = 12

    ml = MultiLayerSolver()

    # 上层：T=10, b=0, h_left=20, h_right=10
    top = ml.add_layer('top', K1=1.0, K2=1.0, beta=0.0,
                       T=10, b=0, x_ref=0, y_ref=0)
    top.set_reference_head(15.0)
    top.add_boundary_segment(
        [complex(-W, -H + i*2*H/N_bnd) for i in range(N_bnd+1)],
        bc_type='head', head=[20.0]*(N_bnd+1))
    top.add_boundary_segment(
        [complex(W, -H + i*2*H/N_bnd) for i in range(N_bnd+1)],
        bc_type='head', head=[10.0]*(N_bnd+1))
    top.add_boundary_segment([-W+H*1j, W+H*1j], bc_type='impermeable')
    top.add_boundary_segment([-W-H*1j, W-H*1j], bc_type='impermeable')

    # 下层：T=5, b=-10, h_left=12, h_right=6
    bot = ml.add_layer('bot', K1=1.0, K2=1.0, beta=0.0,
                       T=5, b=-10, x_ref=0, y_ref=0)
    bot.set_reference_head(9.0)
    bot.add_boundary_segment(
        [complex(-W, -H + i*2*H/N_bnd) for i in range(N_bnd+1)],
        bc_type='head', head=[12.0]*(N_bnd+1))
    bot.add_boundary_segment(
        [complex(W, -H + i*2*H/N_bnd) for i in range(N_bnd+1)],
        bc_type='head', head=[6.0]*(N_bnd+1))
    bot.add_boundary_segment([-W+H*1j, W+H*1j], bc_type='impermeable')
    bot.add_boundary_segment([-W-H*1j, W-H*1j], bc_type='impermeable')

    # 越流耦合：全域覆盖，16 个 RBF 基函数
    poly = [complex(-W, -H), complex(W, -H), complex(W, H), complex(-W, H)]
    ml.add_leakage(top, bot, c=c_leak, polygon_verts=poly, n_basis=16)

    # 先求无越流参考解
    print("\n求解无越流参考解...")
    for sd in [top, bot]:
        sd.init_C()
        for _ in range(30):
            sd.solve_internal_sweep()

    # 记录无越流水头
    nx, ny = 80, 60
    x = np.linspace(-W, W, nx)
    y = np.linspace(-H, H, ny)
    X, Y = np.meshgrid(x, y)
    H_top_no_leak = np.zeros_like(X)
    H_bot_no_leak = np.zeros_like(X)
    for i in range(ny):
        for j in range(nx):
            zpt = complex(x[j], y[i])
            H_top_no_leak[i, j] = top.head(zpt)
            H_bot_no_leak[i, j] = bot.head(zpt)

    # 求解越流耦合
    print("\n求解越流耦合系统...")
    ml.solve(max_iter=80, tol=1e-3, verbose=True, n_inner=5, omega=0.4)

    # 求越流后水头
    H_top = np.zeros_like(X)
    H_bot = np.zeros_like(X)
    gamma_field = np.zeros_like(X)
    for i in range(ny):
        for j in range(nx):
            zpt = complex(x[j], y[i])
            H_top[i, j] = top.head(zpt)
            H_bot[i, j] = bot.head(zpt)
            gamma_field[i, j] = c_leak * (H_top[i, j] - H_bot[i, j])

    # 诊断输出
    z_mid = np.linspace(complex(-W, 0), complex(W, 0), 5)
    print(f"\n中心线水头对比 (c={c_leak}):")
    print(f"{'x':>8} {'h_top0':>10} {'h_top':>10} {'h_bot0':>10}"
          f" {'h_bot':>10} {'leak':>10}")
    for zp in z_mid:
        h_t = top.head(zp)
        h_b = bot.head(zp)
        h_t0 = 20.0 + (10.0 - 20.0) * (zp.real + W) / (2*W)
        h_b0 = 12.0 + (6.0 - 12.0) * (zp.real + W) / (2*W)
        leak = c_leak * (h_t - h_b)
        print(f"{zp.real:8.1f} {h_t0:10.4f} {h_t:10.4f} {h_b0:10.4f}"
              f" {h_b:10.4f} {leak:10.6f}")

    # 绘图
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # 左列：水头分布
    for ax_row, (H_dat, title, vmin, vmax) in enumerate([
        (H_top, 'Top Layer — with Leakage', 9, 20),
        (H_bot, 'Bottom Layer — with Leakage', 6, 13)]):
        ax = axes[ax_row, 0]
        cf = ax.contourf(X, Y, H_dat, levels=25, cmap='Blues_r',
                         vmin=vmin, vmax=vmax)
        cs = ax.contour(X, Y, H_dat, levels=10, colors='navy', linewidths=0.6)
        ax.clabel(cs, fmt='%.1f', fontsize=7)
        plt.colorbar(cf, ax=ax, label='h [L]')
        ax.set_xlim(-W, W); ax.set_ylim(-H, H)
        ax.set_aspect('equal'); ax.set_title(title)

    # 中列：越流水头变化 Δh
    dH_top = H_top - H_top_no_leak
    dH_bot = H_bot - H_bot_no_leak
    for ax_row, (dH, title) in enumerate([
        (dH_top, 'Δh Top (leak − no_leak)'),
        (dH_bot, 'Δh Bottom (leak − no_leak)')]):
        ax = axes[ax_row, 1]
        vmax_d = max(np.nanmax(np.abs(dH_top)), np.nanmax(np.abs(dH_bot)))
        cf = ax.contourf(X, Y, dH, levels=25, cmap='RdBu_r',
                         vmin=-vmax_d, vmax=vmax_d)
        cs = ax.contour(X, Y, dH, levels=8, colors='k', linewidths=0.4)
        ax.clabel(cs, fmt='%.2f', fontsize=6)
        plt.colorbar(cf, ax=ax, label='Δh [L]')
        ax.set_xlim(-W, W); ax.set_ylim(-H, H)
        ax.set_aspect('equal'); ax.set_title(title)

    # 右列：越流强度 γ(x,y)
    ax = axes[0, 2]
    cf = ax.contourf(X, Y, gamma_field, levels=25, cmap='YlOrRd')
    cs = ax.contour(X, Y, gamma_field, levels=8, colors='k', linewidths=0.4)
    ax.clabel(cs, fmt='%.3f', fontsize=6)
    plt.colorbar(cf, ax=ax, label='γ = c·(h_top−h_bot) [1/T]')
    ax.set_xlim(-W, W); ax.set_ylim(-H, H)
    ax.set_aspect('equal'); ax.set_title('Leakage Rate γ(x,y)')

    # 右下: 中心线剖面对比
    ax = axes[1, 2]
    x_1d = np.linspace(-W, W, 100)
    h_t_1d = np.array([top.head(complex(xv, 0)) for xv in x_1d])
    h_b_1d = np.array([bot.head(complex(xv, 0)) for xv in x_1d])
    h_t0_1d = 20.0 + (10.0 - 20.0) * (x_1d + W) / (2*W)
    h_b0_1d = 12.0 + (6.0 - 12.0) * (x_1d + W) / (2*W)
    ax.plot(x_1d, h_t0_1d, 'b--', lw=1, alpha=0.5, label='Top (no leak)')
    ax.plot(x_1d, h_b0_1d, 'r--', lw=1, alpha=0.5, label='Bot (no leak)')
    ax.plot(x_1d, h_t_1d, 'b-', lw=1.5, label='Top (leak)')
    ax.plot(x_1d, h_b_1d, 'r-', lw=1.5, label='Bot (leak)')
    ax.set_xlabel('x [L]'); ax.set_ylabel('h [L]')
    ax.set_title('Centerline Head Profile')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    plt.suptitle(f'Multi-Layer RBF Leakage — c={c_leak}, '
                 f'Two Aquifers Coupled by Leaky Aquitard',
                 fontweight='bold')
    plt.tight_layout()
    fpath = 'example_7_multilayer_rbf_leakage.png'
    fig.savefig(fpath, dpi=150)
    print(f"\n图已保存至 {fpath}")
    plt.show()

