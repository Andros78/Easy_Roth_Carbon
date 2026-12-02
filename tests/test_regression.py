"""
Tests de non-régression et tests unitaires du modèle RothC.

Lancer depuis la racine du projet :
    py -3 -m pytest tests -v
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')  # pas de fenêtre graphique pendant les tests

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from RothC import RothCModel_C  # noqa: E402
from pedotransfer_functions import calc_Mis, calculate_theta_s, calculate_alpha, calculate_n, equation_wc, calc_M_i  # noqa: E402
from generate_reference import CASES, INPUT, run_case, reference_path  # noqa: E402


def make_model(excel_file=INPUT, **kwargs):
    params = dict(time_fact=12, excel_file=excel_file, excel_sheet='example', output_folder='unused/',
                  output_yearly_name='unused', output_monthly_name='unused', n_year=5, dev_mode=True)
    params.update(kwargs)
    return RothCModel_C(**params)


def write_input(tmp_path, transform):
    """Copie l'entrée d'exemple en appliquant une modification sur le DataFrame."""
    df = pd.read_excel(INPUT, sheet_name='example')
    df = transform(df)
    path = tmp_path / 'input.xlsx'
    df.to_excel(path, sheet_name='example', index=False)
    return str(path)


# --------------------------------------------------------------------------- non-régression

@pytest.mark.parametrize('mode,init_mode', CASES)
def test_regression_against_reference(mode, init_mode):
    """Les sorties mensuelles (pools, SOC, émissions) doivent être identiques à la référence."""
    model = run_case(mode, init_mode)
    expected = pd.read_csv(reference_path(mode, init_mode))
    result = model.output_months

    assert list(result.columns) == list(expected.columns)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result.values.astype(float), expected.values.astype(float), rtol=1e-9, atol=1e-9)


def test_spin_reaches_measured_soc():
    model = make_model(init_mode='spin')
    assert model.spin_converged is True
    pools = model.dpm + model.rpm + model.bio + model.hum + model.iom
    assert abs(pools - model.soc) <= 0.01
    assert 'Spin-up reached equilibrium' in model.error_journal


# --------------------------------------------------------------------------- point 6 : échec du spin-up

def test_spin_failure_is_reported(capsys):
    # SOC irréaliste : les apports nécessaires dépassent la borne de 100 t C/ha/an -> pas de convergence.
    # Une seule tentative (max_attempts=0) pour que le test reste rapide.
    model = make_model(init_mode='weihermuller')
    model.soc = 5000.0
    assert model.run_equilibrium(max_attempts=0) is False
    assert model.spin_converged is False
    assert 'ERROR: spin-up did NOT converge' in model.error_journal
    assert 'did NOT converge' in capsys.readouterr().out


# --------------------------------------------------------------------------- point 2 : valeurs par défaut

def test_missing_clay_uses_percent_default_and_logs(tmp_path):
    model = make_model(excel_file=write_input(tmp_path, lambda df: df.drop(columns=['Clay'])), init_mode='weihermuller')
    assert model.clay == 27.0  # en %, pas 0.27
    assert 'clay not found' in model.error_journal
    # les autres paramètres restent lus dans le fichier
    assert model.depth == 30.0 and model.soc == 42.0


# --------------------------------------------------------------------------- point 9 : limon et densité apparente

def test_silt_and_bulk_density_read_from_input(tmp_path):
    def add_cols(df):
        df['Silt'] = np.nan
        df['Bulk_density'] = np.nan
        df.loc[0, 'Silt'] = 35
        df.loc[0, 'Bulk_density'] = 1.45
        return df
    model = make_model(excel_file=write_input(tmp_path, add_cols), init_mode='weihermuller')
    assert model.silt == 35.0 and model.bulk_density == 1.45
    assert 'silt not found' not in model.error_journal


def test_silt_and_bulk_density_defaults_are_logged():
    model = make_model(init_mode='weihermuller')
    assert model.silt == 10.0 and model.bulk_density == 1.3
    assert 'silt not found' in model.error_journal
    assert 'bulk_density not found' in model.error_journal


# --------------------------------------------------------------------------- point 1 : pedotransfer

def test_calc_Mis_passes_clay_and_silt_in_the_right_order():
    clay, silt, bd, oc, depth = 30, 10, 1.3, 1.0, 30
    ts = calculate_theta_s(clay, silt, oc, bd, 1.0)
    a = calculate_alpha(clay, silt, oc, bd, 1.0)
    n = calculate_n(clay, silt, oc, bd, 1.0)
    wc_fc = equation_wc(0.01, ts, a, n, 50)
    expected = [calc_M_i(equation_wc(0.01, ts, a, n, h), wc_fc, depth) for h in (1000, 15000, 1e6)]

    result = calc_Mis(silt=silt, clay=clay, bulk_density=bd, oc=oc, soil_thickness=depth)
    np.testing.assert_allclose(result, expected)
    Mb, M, Mc = result
    assert 0 > Mb > M > Mc  # déficits négatifs, de plus en plus secs


# --------------------------------------------------------------------------- point 8 : paramètres de config

def test_rmf_min_is_used_in_van_genuchten_mode(tmp_path):
    # sol couvert (PC=1) : il peut sécher au-delà du point de flétrissement -> rm_moist atteint rmf_min
    # (un sol nu est limité à Mc/1.8 et n'atteint pas rmf_min, comme en RothC 26.3)
    def covered(df):
        df['PC'] = 1
        return df
    path = write_input(tmp_path, covered)
    m1 = make_model(excel_file=path, mode='RothC_10_N', init_mode='weihermuller', rmf_min=0.1)
    m2 = make_model(excel_file=path, mode='RothC_10_N', init_mode='weihermuller', rmf_min=0.3)
    assert min(m1.details['rm_moist']) == pytest.approx(0.1)
    assert min(m2.details['rm_moist']) == pytest.approx(0.3)


def test_bare_soil_limits_drying_in_van_genuchten_mode():
    model = make_model(mode='RothC_10_N', init_mode='weihermuller')
    pc = model.df['PC'].tolist()
    swc_bare = [s for s, p in zip(model.details['swc'], pc) if p == 0]
    assert swc_bare and min(swc_bare) >= model.vg_Mc / 1.8 - 1e-9


def test_swc_init_is_used_as_initial_deficit():
    # sans remise à zéro, le déficit initial change le premier mois
    dry = make_model(init_mode='weihermuller', swc_init=-20, swc_reset_month=None)
    wet = make_model(init_mode='weihermuller', swc_init=0, swc_reset_month=None)
    balance = dry.df['Rain'][0] - 0.75 * dry.df['ETP'][0]
    bare_factor = 1 if dry.df['PC'][0] == 1 else 1 / 1.8
    assert dry.details['swc'][0] == pytest.approx(max(-20 + min(balance, 0) if balance < 0 else min(-20 + balance, 0),
                                                      dry.tsmd_max * bare_factor))
    assert dry.details['swc'][0] < wet.details['swc'][0]


def test_swc_init_is_overridden_by_reset_in_first_month():
    # données commençant en janvier + remise à zéro en janvier : swc_init n'a pas d'effet
    dry = make_model(init_mode='weihermuller', swc_init=-20, swc_reset_month=1)
    wet = make_model(init_mode='weihermuller', swc_init=0, swc_reset_month=1)
    assert dry.details['swc'] == wet.details['swc']


def test_swc_init_must_be_a_deficit():
    with pytest.raises(ValueError):
        make_model(init_mode='weihermuller', swc_init=10)


# --------------------------------------------------------------------------- point 4 : remise à zéro de l'humidité

def test_swc_reset_follows_month_column():
    model = make_model(init_mode='weihermuller', swc_reset_month=1)
    swc = model.details['swc']
    months = model.df['Month'].tolist()
    # en janvier, le déficit repart de 0 avant d'ajouter le bilan du mois
    n_january = 0
    for i, m in enumerate(months):
        if m == 1:
            n_january += 1
            balance = model.df['Rain'][i] - 0.75 * model.df['ETP'][i]
            bare_factor = 1 if model.df['PC'][i] == 1 else 1 / 1.8
            expected = max(min(0.0, balance), model.tsmd_max * bare_factor)
            assert swc[i] == pytest.approx(expected)
    assert n_january == len(months) // 12


def test_swc_reset_can_be_disabled():
    with_reset = make_model(init_mode='weihermuller', swc_reset_month=1)
    without = make_model(init_mode='weihermuller', swc_reset_month=None)
    assert with_reset.details['swc'] != without.details['swc']
    assert 'reset to 0' not in without.error_journal


# --------------------------------------------------------------------------- sorties

def test_outputs_written_with_renamed_columns(tmp_path):
    out = str(tmp_path) + '/'
    model = RothCModel_C(time_fact=12, excel_file=INPUT, excel_sheet='example', output_folder=out,
                         output_yearly_name=out + 'res_year', output_monthly_name=out + 'res_month',
                         n_year=3, init_mode='weihermuller')
    model.run()
    years = pd.read_excel(out + 'res_year.xlsx')
    assert 'C_emission' in years.columns and 'Cumul_C_emission' in years.columns
    assert 'C_t_emissions' not in years.columns
    for f in ['res_month.xlsx', 'details.xlsx', 'carbon_stocks_per_pool.png', 'journal.txt',
              'emisiones_C_mensuales.png', 'emisiones_C_anuales.png']:
        assert os.path.exists(out + f), f
