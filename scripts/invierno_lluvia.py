"""Winter temperature and winter rainfall (Supplementary Fig. S7).

Each of the seasons 2010, 2013, 2016 and 2021 keeps its synthetic temperature, its
observed rainfall outside July-September, humidity and imported cases, its state on
1 July of the observed-climate chain and kappa = kappa_ref. Its July-September
rainfall is replaced by that of each of the 23 winters observed in Orán in 2000-2022,
and its July-September temperature is shifted by dT = -2, -1, 0, +1 or +2 °C.

For each winter, the effect of dT is the mean seasonal cases with dT divided by the
mean cases with the same rainfall and dT = 0 (300 realizations, seed [7000, T, r],
the realizations of the response surfaces). Fig. S7 shows the mean of this ratio over
the winters of each class of July-September rainfall; the script prints those values
and the largest Monte Carlo coefficient of variation of the ratios (paired bootstrap).

Usage (from the repository root; about 16 minutes with 8 workers)::

    python scripts/invierno_lluvia.py --workers 8
"""
import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import epidemi
from epidemi.core.utils_changed_model import change_k, oran

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import escenario_temporada as esc        # noqa: E402  generator, kappa_ref and observed-climate states

beta_day = 3
TEMP = [2010, 2013, 2016, 2021]
DT = [-2.0, -1.0, 0.0, 1.0, 2.0]
INVIERNOS = list(range(2000, 2023))
N_INV = 92                                 # days from 1 July to 30 September
FECHAS_OBS = np.arange(np.datetime64('2001-01-01'), np.datetime64('2001-01-01') + len(oran), dtype='datetime64[D]')
DIARIA = pd.read_csv(os.path.join(os.path.dirname(epidemi.__file__), 'data', 'oran_diaria_98_22.txt'),
                     sep=r'\s+', parse_dates=['day']).set_index('day')['rain']
LLUVIA_INV = {Y: DIARIA.loc[f'{Y}-07-01':f'{Y}-09-30'].values for Y in INVIERNOS}
MM = np.array([LLUVIA_INV[Y].sum() for Y in INVIERNOS])
CLASES = [('0-5 mm', MM <= 5), ('5-15 mm', (MM > 5) & (MM <= 15)), ('15-30 mm', (MM > 15) & (MM <= 30)),
          ('> 30 mm', MM > 30)]


def lluvia(T, Y):
    """Observed rainfall of season T (from 1 July of T-1 to 2 July of T) with the July-September rainfall of winter Y."""
    r = oran[(FECHAS_OBS >= np.datetime64(f'{T-1}-07-01')) & (FECHAS_OBS <= np.datetime64(f'{T}-07-02')), 3].copy()
    r[:N_INV] = LLUVIA_INV[Y]
    return r


def tarea(args):
    """Seasonal cases of realizations rs of season T: array (dT, winter, realization)."""
    T, rs, (estado, H) = args
    lluvias = [lluvia(T, Y) for Y in INVIERNOS]
    ini = f'{T-1}-07-01'
    out = np.zeros((len(DT), len(INVIERNOS), len(rs)))
    for j, r in enumerate(rs):
        for i, d in enumerate(DT):
            tmean, tmin = esc.temperatura_temporada(T, r, d_warm=0.0, d_cold=d, bloque_frio='jul_sep')
            for k, ll in enumerate(lluvias):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    G, _, _ = change_k([esc.kappa_ref[T]]*20, beta_day, [ini, f'{T}-07-02'], ini, initial_c=estado,
                                       ci=None, tmin=tmin, tmean=tmean, rain=ll, initial_H=H)
                out[i, k, j] = G[:-1].sum()          # July-June
    return T, rs.start, out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--n', type=int, default=300, help='number of realizations')
    p.add_argument('--workers', type=int, default=1, help='parallel processes')
    a = p.parse_args()

    estados = esc.estados_observados()
    bloques = [range(i, min(i + 25, a.n)) for i in range(0, a.n, 25)]
    partes = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for T, inicio, out in ex.map(tarea, [(T, rs, estados[T]) for T in TEMP for rs in bloques]):
            partes.setdefault(T, {})[inicio] = out
    tot = {T: np.concatenate([v[i] for i in sorted(v)], axis=2) for T, v in partes.items()}

    i0 = DT.index(0.0)
    print(f'Fig. S7: mean cases with dT / mean cases with dT = 0 and the same rainfall, averaged over the winters '
          f'of each class ({a.n} realizations, seed [7000, T, r], kappa_ref)')
    for T in TEMP:
        efecto = tot[T].mean(2)/tot[T][i0].mean(1)             # (dT, winter)
        print(f'\n{T}' + ' '*21 + ''.join(f'{d:+7.0f}' for d in DT))
        for nombre, m in CLASES:
            print(f'  {nombre:<9} ({m.sum():2d} winters)' + ''.join(f'{v:7.2f}' for v in efecto[:, m].mean(1)))

    rng = np.random.default_rng(3)
    idx = rng.integers(0, a.n, size=(500, a.n))
    cv = []
    for T in TEMP:
        for d in (-2.0, -1.0, 1.0, 2.0):
            for k in range(len(INVIERNOS)):
                num, den = tot[T][DT.index(d), k], tot[T][i0, k]
                rb = num[idx].mean(1)/den[idx].mean(1)
                cv.append(100*rb.std()/rb.mean())
    print(f'\nLargest Monte Carlo coefficient of variation of the ratios (paired bootstrap): {max(cv):.1f}%')
