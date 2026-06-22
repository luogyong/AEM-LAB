"""Multi-domain AEM-LAB examples — subdomain decomposition (6, 6a)."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from aem import UnifiedAEMSolver, MultiSubdomainSolver


def _build_two_subdomain_case(K1_left=1.0, K2_left=1.0, beta_left=0.0):
    """构建双域算例：左域矩形[-300,0]×[-200,200]，右域[0,300]×[-200,200]。
    返回 (coord, sdL, sdR, W, H)。"""
    W, H = 300.0, 200.0; N = 40  # ponytail: 提高到 N=40 改善角点精度
    coord = MultiSubdomainSolver()
    sdL = coord.add_subdomain('L', K1=K1_left, K2=K2_left, beta=beta_left, T=1, b=0, x_ref=0, y_ref=0)
    sdL.set_reference_head(10.0)
    sdL.add_boundary_segment([complex(-W, -H+i*2*H/N) for i in range(N+1)], bc_type='head', head=[10.5]*(N+1))
    sdL.add_boundary_segment([-W+H*1j, 0+H*1j], bc_type='impermeable')
    sdL.add_boundary_segment([-W-H*1j, 0-H*1j], bc_type='impermeable')
    sdR = coord.add_subdomain('R', K1=1.0, K2=1.0, beta=0.0, T=1, b=0, x_ref=0, y_ref=0)
    sdR.set_reference_head(10.0)
    sdR.add_boundary_segment([complex(W, -H+i*2*H/N) for i in range(N+1)], bc_type='head', head=[9.5]*(N+1))
    sdR.add_boundary_segment([0+H*1j, W+H*1j], bc_type='impermeable')
    sdR.add_boundary_segment([0-H*1j, W-H*1j], bc_type='impermeable')
    coord.add_interface(sdL, sdR, [0-H*1j, 0+H*1j], n_seg=40)
    sdL.add_well(-150, 60, 4.0); sdR.add_well(150, -40, -3.0)
    return coord, sdL, sdR, W, H

def _build_single_domain_case(W=300.0, H=200.0, N=40):
    """构建等效单域模型（与 _build_two_subdomain_case 物理一致）。"""
    s = UnifiedAEMSolver(k=1.0, T=1, b=0, x_ref=0, y_ref=0); s.set_reference_head(10.0)
    s.add_line_sink_string([complex(-W, -H+i*2*H/N) for i in range(N+1)], mode='head', head=[10.5]*(N+1))
    s.add_line_sink_string([complex(W, -H+i*2*H/N) for i in range(N+1)], mode='head', head=[9.5]*(N+1))
    s.add_line_doublet_string([-W+H*1j, 0+H*1j], mode='wall')
    s.add_line_doublet_string([-W-H*1j, 0-H*1j], mode='wall')
    s.add_line_doublet_string([0+H*1j, W+H*1j], mode='wall')
    s.add_line_doublet_string([0-H*1j, W-H*1j], mode='wall')
    s.add_well(-150, 60, 4.0); s.add_well(150, -40, -3.0)
    return s, W, H

def _plot_overlay(ax, X, Y, H_sub, H_ref, W, H):
    """叠加图: 子域轮廓线(蓝实线) + 单域轮廓线(红虚线)，共用相同 levels。"""
    vmin = min(np.nanmin(H_sub), np.nanmin(H_ref))
    vmax = max(np.nanmax(H_sub), np.nanmax(H_ref))
    levels = np.linspace(vmin, vmax, 15)
    err = H_sub - H_ref
    cf = ax.contourf(X, Y, err, levels=25, cmap='RdBu_r', alpha=0.6)
    cs1 = ax.contour(X, Y, H_sub, levels=levels, colors='navy', linewidths=1.2)
    cs2 = ax.contour(X, Y, H_ref, levels=levels, colors='darkred', linewidths=1.2, linestyles='dashed')
    ax.clabel(cs1, fmt='%.2f', fontsize=6, colors='navy')
    ax.clabel(cs2, fmt='%.2f', fontsize=6, colors='darkred')
    return cf


def example_6(plottype=0):
    """算例6: 双域各向同性验证 — 子域 vs 单域 overlay"""
    print("\n" + "=" * 60)
    print("算例6：双域各向同性 — Subdomain vs Single-Domain Overlay")
    print("=" * 60)
    coord, sdL, sdR, W, H = _build_two_subdomain_case(K1_left=1.0, K2_left=1.0, beta_left=0.0)
    print("\n求解子域模型...")
    coord.solve(max_iter=30, tol=1e-3, verbose=False)
    print("求解单域模型...")
    s_ref, _, _ = _build_single_domain_case(W, H)
    # ponytail: 提高单域求解精度以匹配子域模型（边界误差 0.001）
    s_ref.solve(max_iter=300, tol=1e-9, verbose=False)
    nx, ny = 200, 100
    x = np.linspace(-W, W, nx)
    y = np.linspace(-H, H, ny)
    X, Y = np.meshgrid(x, y)

    # 子域模型水头
    H_sub = np.zeros((ny, nx))
    for i in range(ny):
        for j in range(nx):
            z = complex(x[j], y[i])
            H_sub[i, j] = sdL.head(z) if x[j] <= 0 else sdR.head(z)

    # 单域模型水头
    phi_ref = s_ref.phi_total((X + 1j*Y).ravel()).reshape(ny, nx)
    H_ref = s_ref.phi_to_head(np.real(phi_ref))

    # 统计误差（排除角点10m范围）
    margin = 10.0
    mask = ((np.abs(X + W) > margin) & (np.abs(X - W) > margin) &
            (np.abs(Y + H) > margin) & (np.abs(Y - H) > margin))

    err = (H_sub - H_ref)[mask]
    print(f"网格: {nx}×{ny}={nx*ny}, 统计点: {mask.sum()} (排除角点{margin:.0f}m)")
    print(f"RMSE={np.sqrt(np.mean(err**2)):.5f}  max|err|={np.max(np.abs(err)):.5f}")

    # 绘图（显示全域）
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    cf1 = ax1.contourf(X, Y, H_sub, levels=25, cmap='Blues_r')
    cs1 = ax1.contour(X, Y, H_sub, levels=10, colors='navy', linewidths=0.8)
    ax1.clabel(cs1, fmt='%.1f', fontsize=7); plt.colorbar(cf1, ax=ax1, label='Subdomain h')
    ax1.plot([0,0],[-H,H],'k--',lw=1,alpha=0.5)
    ax1.plot(-150,60,'rv',ms=8); ax1.plot(150,-40,'g^',ms=8)
    ax1.set_xlim(-W,W); ax1.set_ylim(-H,H); ax1.set_aspect('equal')
    ax1.set_title('Subdomain (2 domains, both K=1)')

    cf2 = _plot_overlay(ax2, X, Y, H_sub, H_ref, W, H)
    plt.colorbar(cf2, ax=ax2, label='dh')
    ax2.plot([0,0],[-H,H],'k--',lw=1,alpha=0.5)
    ax2.plot(-150,60,'rv',ms=8); ax2.plot(150,-40,'g^',ms=8)
    ax2.set_xlim(-W,W); ax2.set_ylim(-H,H); ax2.set_aspect('equal')
    ax2.set_title('Overlay: Subdomain (solid blue) vs Single (dashed red)')
    plt.suptitle(f'Validation: 2-subdomain vs AEM (RMSE={np.sqrt(np.mean(err**2)):.3f})', fontweight='bold')
    plt.tight_layout()
    fpath = 'example_6_isotropic_overlay.png'
    fig.savefig(fpath, dpi=150); print(f"图已保存至 {fpath}")
    plt.show()


def example_6a(plottype=0):
    """算例6a: 双域各向异性 — 左域 K1=10,K2=1,beta=30deg"""
    print("\n" + "=" * 60)
    print("算例6a：双域各向异性 — K1=10.K2 (左) vs 各向同性 (右)")
    print("=" * 60)
    coord, sdL, sdR, W, H = _build_two_subdomain_case(K1_left=10.0, K2_left=1.0, beta_left=np.radians(30))
    print("\n求解...")
    coord.solve(max_iter=30, tol=1e-3, verbose=True)
    z_test = np.linspace(0-180j, 0+180j, 20)
    print(f"界面水头偏差: {np.max(np.abs(sdL.head(z_test)-sdR.head(z_test))):.4e}")
    print(f"左边界: {np.mean(sdL.head(np.linspace(-W-180j,-W+180j,10))):.4f} (目标10.5)")
    print(f"右边界: {np.mean(sdR.head(np.linspace(W-180j,W+180j,10))):.4f} (目标9.5)")

    # 绘图 — 使用 MultiSubdomainSolver 自带的 plot 方法
    coord.plot(xlim=(-W-50, W+50), ylim=(-H-50, H+50),
               title=f'K1=10·K2 β=30° (left) | isotropic (right)',
               plottype=plottype, num_levels=20,
               savefig='example_6a_anisotropic.png')

