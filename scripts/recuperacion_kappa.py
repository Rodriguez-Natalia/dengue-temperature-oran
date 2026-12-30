"""Recovery experiment for kappa (Supplementary Section S5, Table S8, column "Refitted").

The true kappa of each season is its kappa_ref and the true climate is the observed
one: with them the model gives the "observed" infections of the season (July-June),
equal to the reported cases. kappa is then refitted to those infections as in the
calibration (Brent's method), but with observed weather in which a shift (-2, -1,
+1 or +2 °C) is added to the mean and minimum temperature of every day from 1 October
to 31 March. Without a shift the true kappa is recovered.

The state and breeding-site humidity on 1 July come from the chain fitted to the
reported cases (target x1 of ``calibracion_objetivo.py``). The column kappa' of
Table S8 is the compensating kappa of Table 4 (synthetic temperature, prescribed
kappa), not computed here.

Usage (from the repository root; under a minute with 8 workers)::

    python scripts/recuperacion_kappa.py --workers 8
"""
import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq

from epidemi.core.utils_changed_model import change_k, oran

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibracion_objetivo as co        # noqa: E402  chain fitted to the reported cases

beta_day = 3
TEMP = [2010, 2013, 2016, 2021]
DESPLAZAMIENTOS = [-2.0, -1.0, 0.0, 1.0, 2.0]
FECHAS = np.arange(np.datetime64('2001-01-01'), np.datetime64('2001-01-01') + len(oran), dtype='datetime64[D]')


def clima(T, dt):
    """Observed Tmean and Tmin (from 2001-01-01) with dt added from 1 October of T-1 to 31 March of T."""
    tmean, tmin = oran[:, 2].copy(), oran[:, 0].copy()
    ventana = (FECHAS >= np.datetime64(f'{T-1}-10-01')) & (FECHAS <= np.datetime64(f'{T}-03-31'))
    tmean[ventana] += dt
    tmin[ventana] += dt
    return tmean, tmin


def casos(k, T, dt, estado, H):
    """Infections from July to June of season T with kappa k and the shifted observed weather."""
    tmean, tmin = clima(T, dt)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        G, _, _ = change_k([k]*20, beta_day, [f'{T-1}-07-01', f'{T}-07-02'], '2001-01-01', initial_c=estado,
                           ci=None, tmin=tmin, tmean=tmean, initial_H=H)
    return G[:-1].sum()


def recuperar(args):
    T, dt, (k_true, estado, H) = args
    objetivo = casos(k_true, T, 0.0, estado, H)          # "observed" infections: true climate, true kappa
    grid = k_true*np.geomspace(0.02, 30, 41)
    vals = np.array([casos(k, T, dt, estado, H) for k in grid]) - objetivo
    for a, b, va, vb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if va < 0 <= vb:
            k_cal = brentq(lambda k: casos(k, T, dt, estado, H) - objetivo, a, b, xtol=0.05)
            return T, dt, objetivo, k_cal/k_true
    return T, dt, objetivo, np.nan                         # no kappa reproduces the infections


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--workers', type=int, default=1, help='parallel processes')
    a = p.parse_args()

    _, cadena = co.cadena(1)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(recuperar, [(T, dt, cadena[T]) for T in TEMP for dt in DESPLAZAMIENTOS]))
    tabla = {(T, dt): v for T, dt, _, v in res}
    objetivos = {T: obj for T, dt, obj, _ in res if dt == 0.0}

    print('Target infections (observed weather, kappa_ref): '
          + ', '.join(f'{T}: {objetivos[T]:.1f}' for T in TEMP))
    print('\nTable S8, refitted kappa / kappa_ref (--: no kappa reproduces the infections)')
    print('shift (°C)' + ''.join(f'{T:>8}' for T in TEMP))
    for dt in DESPLAZAMIENTOS:
        print(f'{dt:+10.1f}' + ''.join(f'{"--":>8}' if np.isnan(tabla[(T, dt)]) else f'{tabla[(T, dt)]:8.2f}'
                                       for T in TEMP))
