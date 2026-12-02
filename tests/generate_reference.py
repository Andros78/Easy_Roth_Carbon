"""
Régénère les fichiers de référence utilisés par test_regression.py.

A n'utiliser QUE lorsqu'un changement de résultats est voulu et vérifié
(correction de bug, changement de formule...). Sinon le test de non-régression perd son intérêt.

Usage (depuis la racine du projet) :
    py -3 tests/generate_reference.py              # tous les cas
    py -3 tests/generate_reference.py RothC_10_N   # un seul mode
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from RothC import RothCModel_C  # noqa: E402

INPUT = os.path.join(ROOT, 'tests', 'data', 'example_input.xlsx')
REF_DIR = os.path.join(ROOT, 'tests', 'reference')
CASES = [(mode, init) for mode in ('RothC_26.3', 'RothC_10_N') for init in ('spin', 'weihermuller')]
N_YEAR = 30


def run_case(mode, init_mode):
    model = RothCModel_C(
        time_fact=12, excel_file=INPUT, excel_sheet='example', output_folder='unused/',
        output_yearly_name='unused', output_monthly_name='unused', n_year=N_YEAR,
        mode=mode, init_mode=init_mode, dev_mode=True,
    )
    model.run()
    return model


def reference_path(mode, init_mode):
    return os.path.join(REF_DIR, f'example_{mode}_{init_mode}.csv')


if __name__ == '__main__':
    only = sys.argv[1:]
    for mode, init in CASES:
        if only and mode not in only:
            continue
        model = run_case(mode, init)
        model.output_months.to_csv(reference_path(mode, init), index=False, float_format='%.12g')
        print(f'{mode} / {init}: final SOC = {model.output_months["SOC_t_C_ha"].iloc[-1]:.6f} -> {reference_path(mode, init)}')
