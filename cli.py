"""AEM-LAB CLI — run examples from the command line."""

import sys

from examples.basic import (
    example_single_circular_lake, example_single_elliptic_lake,
    example_multi_circular_lakes, example_single_inhomogeneity,
    example_head_well, example_elliptical_pond, example_line_sinks,
    example_line_sink_chain, example_line_dipole, example_polygon_area_sink,
    example_line_doublet, example_flux_specified_lakes, example_lake_vs_dipole,
)
from examples.multi_ellipse import (
    example_elliptic_lakes, example_impermeable_ellipses,
    example_inhomogeneities, example_mixed_all, example_ten_elliptic_lakes,
)
from examples.multi_domain import example_6, example_6a
from examples.multi_layer import example_7
from examples.high_order import example_8

def print_help():
    """打印元素用法、参数说明，以及"元素-元素"相交兼容性表。"""
    print("""
╔══════════════════════════════════════════════════════════════╗
║           AEM 多椭圆解析元素法 — 命令行帮助                  ║
╚══════════════════════════════════════════════════════════════╝

用法
────
  python cli.py [<key> [<key> ...]] [-p N]
  python cli.py all
  python cli.py -h | --help
  aem-lab [<key> ...]              # if installed via pip

  -p / --plottype N   绘图类型  0=Φ+Ψ (默认)  1=h+Ψ  2=Φ  3=h  4=Ψ
  -h / --help         显示本帮助
  all                 运行所有示例
  <key>               示例代号，详见 -h 输出末尾

────────────────────────────────────────────────────────────────
0. 求解器入口  UnifiedAEMSolver
────────────────────────────────────────────────────────────────
  UnifiedAEMSolver(uniform_flow_Q0=0.0, uniform_flow_angle=0.0,
                   k=1.0, T=1.0, b=0.0,
                   x_ref=1e6, y_ref=0.0)

  uniform_flow_Q0    背景均匀流流量 Q₀                [L²/T]
  uniform_flow_angle 流向角 α (弧度)
  k                  渗透系数                         [L/T]
  T                  含水层厚度 (默认 1.0)            [L]
  b                  底板高程 (默认 0)                [L]
  x_ref, y_ref       参考点坐标 (用于 set_reference_head)

  set_reference_head(h_ref)        设置远场参考水头
  solve(max_iter, tol, verbose)    Bandilla 混合迭代求解
  check_all_intersections()        几何冲突检测（含 INFO/INTERSECT 分级）
  check_boundary_error()           边界条件残差检验
  plot(xlim, ylim, ..., plottype)  绘制流网

────────────────────────────────────────────────────────────────
1. 面积元素 — area elements
────────────────────────────────────────────────────────────────

▶ 圆形湖 CircularLake (§8.16) — 定水头边界
  add_circular_lake(x, y, radius, head, order=10)
    x, y      圆心坐标
    radius    半径
    head      湖面水头（定水头边界）
    order     Fourier 展开阶数（默认 10）

▶ 椭圆湖 EllipticLake (§8.21) — 定水头边界
  add_elliptic_lake(z_c, a, b, phi, head, order=10)
    z_c       椭圆中心 (complex)
    a, b      半长 / 半短轴
    phi       长轴方位角 (弧度)
    head      湖面水头
    order     Taylor 展开阶数（默认 10）

▶ 不透水椭圆 ImpermeableEllipse (§8.21.2) — Q_n=0 边界
  add_impermeable_ellipse(z_c, a, b, phi, order=10)
    z_c, a, b, phi, order  同上

▶ 椭圆非均质体 EllipticalInhomogeneity (§8.21.3 / .4) — k 跳跃边界
  add_inhomogeneity(z_c, a, b, phi, k_in, k_out, order=10)
    k_in      内部渗透系数
    k_out     外部渗透系数（通常 = solver.k）

▶ 椭圆池塘 EllipticalPond (§8.22) — 定入渗强度 N（已知，无待定系数）
  add_elliptical_pond(z_c, a, b, phi=0.0, N=0.0)
    N         入渗强度 [L/T]，正 = 补给

▶ 多边形面汇 PolygonAreaSink (§8.26) — 定抽取率 γ（已知）
  add_polygon_area_sink(vertices, gamma=0.0)
    vertices  顶点列表 [z₁,...,z_n] (逆时针；顺时针自动反转)
    gamma     区域内常数抽取率 γ₀ (正=抽水, 负=入渗补给)

────────────────────────────────────────────────────────────────
2. 线元素 — line elements
────────────────────────────────────────────────────────────────

▶ 定强度线汇 (§8.23.7) — σ 已知
  add_line_sink(z1, z2, sigma=0.0)

▶ 定水头线汇 (§8.23.8) — 中心水头已知, σ 由求解决定
  add_line_sink_head(z1, z2, head)

▶ 定阻力线汇 (§8.23.9) — σ=(b/(kcφ₀))(Φ_a−Φ₀)
  add_line_sink_resistance(z1, z2, phi_stream, width, c)
    phi_stream  溪流水头 (势函数 Φ₀)
    width       溪床宽度 b
    c           溪床阻力系数

▶ 部分贯入线汇 (§8.23.10) — 悬挂式溪流
  add_line_sink_partial(z1, z2, phi_stream, width, depth, H_aquifer=None)
    depth       贯入深度 d (0 < d < H)
    H_aquifer   含水层厚度 H (None → 取 solver.T)

▶ 组合线汇（polyline） — 首尾相连 n 段线汇
  add_line_sink_string(vertices, mode='strength', **kwargs)
    mode       'strength' | 'head' | 'resistance' | 'partial'
    kwargs     标量 / 长度 n / 长度 n+1 (节点值)

▶ 线偶极 (§8.24) — μ 已知, 流函数沿线段跳跃
  add_line_dipole(z1, z2, mu1=0.0, mu2=0.0)
    mu1, mu2   端点偶极密度

▶ 线偶极（由等效线汇构造，§8.25 关系）
  add_line_dipole_from_linesink(z1, z2, sigma, mu_0=None)

▶ 线偶极串 (§8.25) — 节点 μ 连续
  add_line_dipole_string(vertices, mu_values, add_tail_wells=False)

────────────────────────────────────────────────────────────────
3. 点元素 — point elements
────────────────────────────────────────────────────────────────

▶ 点井 / 点源 (§8.6) — Q 已知
  add_well(x, y, Q)
    Q          抽取率 (正=抽水, 负=补给)

▶ 定水头井 — 井壁 r_w 处水头已知, Q 由求解决定
  add_head_well(x, y, head, r_w=0.1)

────────────────────────────────────────────────────────────────
4. 元素-元素相交/重叠兼容性表
────────────────────────────────────────────────────────────────
  分级:
    ✓     物理可重叠 (求解器正确处理)
    INFO  几何重叠但可叠加 (γ/N 在重叠区线性相加, 仅提示)
    ⚠     可解但物理无意义 (湖内非含水层)
    ✗     物理冲突, 禁用
    —     概念无关 (例如点井之间空间相交不构成问题)

  面积-面积:
                  圆形湖  椭圆湖  不透水椭圆  非均质体  椭圆池塘  多边形面汇
  圆形湖           ✓       INFO      ✗         ✗         INFO       INFO
  椭圆湖           INFO    ✓         ✗         ✗         INFO       INFO
  不透水椭圆       ✗       ✗         ✗         ✗         ✗          ✗
  非均质体         ✗       ✗         ✗         ✗         ✗          ✗
  椭圆池塘         INFO    INFO      ✗         ✗         INFO       INFO
  多边形面汇       INFO    INFO      ✗         ✗         INFO       INFO

  说明:
    INFO  Φ 线性叠加, 重叠区 γ 或 N 累加 — 物理合理 (如降雨入渗
          与池塘共存)
    ✗     不透水椭圆要求 Q_n=0；非均质体要求 k 跳跃 — 这两类不能
          被另一面积源汇穿越/包含

  线-面、点-面 (元素包含在面积元素内部):
                  非均质体  椭圆池塘  多边形面汇  圆形湖/椭圆湖  不透水椭圆
  点井             ✓ (Cauchy)  ✓        ✓          ⚠ (湖内非真实) ✗
  定水头井         ✓           ✓        ✓          ⚠              ✗
  线汇 (任何模式)  ✓           ✓        ✓          ⚠              ✗
  线偶极           ✓           ✓        ✓          ⚠              ✗

  说明:
    非均质体内的井/线汇  —  求解器通过 Cauchy 积分自动协调边界
    池塘 / 面汇 内       —  纯叠加 (例如灌溉田里抽水井)
    不透水椭圆内         —  违反 Q_n=0, 禁用

  线-线、面-线 边界交叉:
    线汇/线偶极 跨越 面积元素边界  —  破坏边界 Cauchy 假设, 应避免
    线汇/线偶极 端点落在 面积元素边界上  —  数值不稳定, 应避免

  当前 check_all_intersections() 仅检测 *面-面* 几何相交并按上表
  发出 [INTERSECT] / [INFO] 提示。点/线在面内不会自动告警。

────────────────────────────────────────────────────────────────
5. 示例代号
────────────────────────────────────────────────────────────────
  0a  单一圆形湖 (§8.16)
  0b  单一椭圆湖 (§8.21)
  0c  五圆形湖系统 (§8.16)
  0d  单一椭圆非均质体 (§8.21.4)
  0e  定水头井（h_w 给定）
  0f  椭圆形池塘 (§8.22)
  0g  线汇四模式 (§8.23)
  0h  组合线汇 polyline (§8.23)
  0i  线偶极 (§8.24–§8.25)
  0j  多边形面汇 (§8.26)
  0k  线双偶极（防渗墙/高渗裂隙）
  0l  定流量边界（求水头+自洽验证）
  0m  湖与偶极相互作用 (§8.24–§8.25)
  1   三椭圆湖系统 (§8.21)
  2   不透水椭圆绕流 (§8.21.2)
  3   椭圆非均质体 (§8.21.3)
  4   全类型混合系统
  5   十椭圆湖 (图 8.37 型)
  6   双域各向同性验证 — 子域 vs 单域 overlay
  6a  双域各向异性 — K1=10·K2 β=30° (左) vs 各向同性 (右)
  7   双层 RBF 越流耦合 — 多层间水头差驱动的空间变化越流
  8   高阶 vs 低阶 LineSink — 矩形边界+内部井（多数据集叠加演示）
  all 运行全部
""")


EXAMPLES = {
    '0a': ('单一圆形湖 (§8.16)',              example_single_circular_lake),
    '0b': ('单一椭圆湖 (§8.21)',              example_single_elliptic_lake),
    '0c': ('五圆形湖系统 (§8.16)',            example_multi_circular_lakes),
    '0d': ('单一椭圆非均质体 (§8.21.4)',      example_single_inhomogeneity),
    '0e': ('定水头井（h_w 给定）',             example_head_well),
    '0f': ('椭圆形池塘 (§8.22)',              example_elliptical_pond),
    '0g': ('线汇四模式 (§8.23)',              example_line_sinks),
    '0h': ('组合线汇（polyline）(§8.23)',      example_line_sink_chain),
    '0i': ('线偶极 (§8.24–§8.25)',             example_line_dipole),
    '0j': ('多边形面汇 (§8.26)',               example_polygon_area_sink),
    '0k': ('线双偶极（防渗墙/高渗裂隙）',       example_line_doublet),
    '0l': ('定流量边界（求水头+自洽验证）',     example_flux_specified_lakes),
    '0m': ('湖与偶极相互作用 (§8.24–§8.25)',   example_lake_vs_dipole),
    '1':  ('三椭圆湖系统 (§8.21)',            example_elliptic_lakes),
    '2':  ('不透水椭圆绕流 (§8.21.2)',       example_impermeable_ellipses),
    '3':  ('椭圆非均质体 (§8.21.3)',          example_inhomogeneities),
    '4':  ('全类型混合系统',                   example_mixed_all),
    '5':  ('十椭圆湖（图 8.37 型）',           example_ten_elliptic_lakes),
    '6':  ('双域各向同性验证 — overlay',         example_6),
    '6a': ('双域各向异性 — K1=10·K2 β=30°',       example_6a),
    '7':  ('双层 RBF 越流耦合',                       example_7),
    '8':  ('高阶 vs 低阶 LineSink + 多数据集叠加',     example_8),
}

ALL_KEYS = list(EXAMPLES.keys())


def main():
    """Parse CLI args and run selected examples."""
    args = sys.argv[1:]

    if any(a in ('-h', '--help', 'help') for a in args):
        print_help()
        sys.exit(0)

    plottype = 0
    filtered_args = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in ('--plottype', '-p'):
            if i + 1 < len(args):
                try:
                    plottype = int(args[i + 1])
                except ValueError:
                    print("⚠ plottype 必须是整数 (0-4)，使用默认值 0。")
                    plottype = 0
                i += 2
            else:
                print("⚠ --plottype 缺少参数，使用默认值 0。")
                i += 1
        else:
            filtered_args.append(a)
            i += 1

    if not filtered_args or 'all' in filtered_args:
        selected = ALL_KEYS
    else:
        selected = []
        for a in filtered_args:
            a = a.strip().lower()
            if a in EXAMPLES:
                selected.append(a)
            else:
                print(f"⚠ 未知示例 '{a}'，跳过。可用: {ALL_KEYS + ['all']}")

    if not selected:
        print("未选择任何有效示例，退出。")
        sys.exit(0)

    print()
    print("╔" + "=" * 60 + "╗")
    print("║" + " " * 10 + "椭圆解析元素法 (AEM) 地下水流模拟" + " " * 12 + "║")
    print("║" + " " * 6 + "Strack §8.21 + Bandilla (2007) 混合迭代" + " " * 8 + "║")
    print("╚" + "=" * 60 + "╝")
    print(f"运行示例: {', '.join(selected)}, plottype={plottype}")

    for key in selected:
        name, func = EXAMPLES[key]
        print(f"\n▶ 运行 [{key}] {name}")
        func(plottype=plottype)


if __name__ == '__main__':
    main()
