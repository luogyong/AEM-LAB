"""
Run all 22 examples and save output figures to examples/results/.

Usage: cd F:/program/github/AEM-LAB && python examples/results/run_all.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Change to results dir so all savefig output lands here
os.chdir(os.path.dirname(__file__))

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

EXAMPLES = [
    ('0a', 'single_circular_lake', example_single_circular_lake),
    ('0b', 'single_elliptic_lake', example_single_elliptic_lake),
    ('0c', 'multi_circular_lakes', example_multi_circular_lakes),
    ('0d', 'single_inhomogeneity', example_single_inhomogeneity),
    ('0e', 'head_well', example_head_well),
    ('0f', 'elliptical_pond', example_elliptical_pond),
    ('0g', 'line_sinks', example_line_sinks),
    ('0h', 'line_sink_chain', example_line_sink_chain),
    ('0i', 'line_dipole', example_line_dipole),
    ('0j', 'polygon_area_sink', example_polygon_area_sink),
    ('0k', 'line_doublet', example_line_doublet),
    ('0l', 'flux_specified_lakes', example_flux_specified_lakes),
    ('0m', 'lake_vs_dipole', example_lake_vs_dipole),
    ('1',  'elliptic_lakes', example_elliptic_lakes),
    ('2',  'impermeable_ellipses', example_impermeable_ellipses),
    ('3',  'inhomogeneities', example_inhomogeneities),
    ('4',  'mixed_all', example_mixed_all),
    ('5',  'ten_elliptic_lakes', example_ten_elliptic_lakes),
    ('6',  '6', example_6),
    ('6a', '6a', example_6a),
    ('7',  '7', example_7),
    ('8',  '8', example_8),
]

results = []
for key, name, func in EXAMPLES:
    print(f'\n{"="*60}')
    print(f'[{key}] {name}')
    print('='*60)
    try:
        plt.close('all')
        func(plottype=0)
        # Save any remaining open figures
        for fignum in plt.get_fignums():
            fig = plt.figure(fignum)
            ax = fig.get_axes()[0] if fig.get_axes() else None
            title = ax.get_title() if ax else ''
            safe_title = title.replace(' ', '_').replace('\n', '_')[:60] if title else f'example_{key}_{name}'
            # Sanitize Windows-illegal filename characters
            for ch in r'<>:"/\|?*·°':
                safe_title = safe_title.replace(ch, '_')
            fname = f'{key}_{safe_title}.png'
            fig.savefig(fname, dpi=150, bbox_inches='tight')
            print(f'  Saved: {fname}')
        plt.close('all')
        results.append((key, 'OK', ''))
    except Exception as e:
        results.append((key, 'FAIL', str(e)[:100]))
        print(f'  FAIL: {e}')

print(f'\n{"="*60}')
print('Summary')
print('='*60)
ok = sum(1 for r in results if r[1] == 'OK')
print(f'Passed: {ok}/{len(results)}')
for r in results:
    status = '✅' if r[1] == 'OK' else '❌'
    print(f'  {status} [{r[0]}] {r[2]}')

print('\nGenerated files:')
for f in sorted(os.listdir('.')):
    if f.endswith('.png'):
        size = os.path.getsize(f)
        print(f'  {f}  ({size/1024:.0f} KB)')
