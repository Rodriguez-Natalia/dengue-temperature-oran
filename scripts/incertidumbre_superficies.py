"""Monte Carlo error of the response surfaces and bootstrap intervals of the summer shifts
(Sections 2.5 and 3.2).

For each season (2010, 2013, 2016, 2021) and kappa = kappa_ref, three response
surfaces are simulated on the grid dT = -2, -1, 0, +1, +2 °C: summer (October-March)
x autumn (April-June) and summer x previous autumn (April-June of season T-1;
two-season runs, as in ``otono_procesos.py``), shown in Fig. 5, and summer x winter
(July-September). Realization r uses the seed [7000, T, r] in every point, so
the points are paired.

The uncertainty of each ratio R (mean cases of a point / mean cases of the baseline)
is estimated by a paired bootstrap of the realizations (500 resamples, seed 3). The
script prints the largest coefficient of variation of R in each surface, and R with
its 95% interval for a summer 2 °C cooler and 2 °C warmer (rest of the year
unperturbed).

Usage (from the repository root; about 20 minutes with 8 workers)::

    python scripts/incertidumbre_superficies.py --workers 8
"""
import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from epidemi.core.utils_changed_model import change_k

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import escenario_temporada as esc        # noqa: E402  single-season scenarios
import otono_procesos as op              # noqa: E402  two-season runs (previous autumn)

beta_day = 3
TEMP = [2010, 2013, 2016, 2021]
DT = [-2.0, -1.0, 0.0, 1.0, 2.0]
PUNTOS = list(product(DT, DT))           # (summer shift, shift of the other window)
SUPERFICIES = ('summer x winter', 'summer x autumn', 'summer x previous autumn')


def previo(T, d_verano, d_otono, r, estado, H):
    """Cases of season T with the summer and the previous autumn shifted (run from the start of season T-1)."""
    tmean, tmin = op.temperaturas(T, d_otono, r, d_verano=d_verano)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        G, _, _ = change_k(op.lista_k(T), beta_day, [op.inicio(T), f'{T}-07-02'], '2001-01-01', initial_c=estado,
                           ci=None, tmin=tmin, tmean=tmean, initial_H=H)
    return op.casos_T(T, G)


def tarea(args):
    """Seasonal cases of realizations rs of season T: array (surface, point, realization)."""
    T, rs, (estado, H), (estado_prev, H_prev) = args
    k = esc.kappa_ref[T]
    out = np.zeros((3, len(PUNTOS), len(rs)))
    for j, r in enumerate(rs):
        for i, (dv, do) in enumerate(PUNTOS):
            for s, bloque in enumerate(('jul_sep', 'abr_jun')):
                tmean, tmin = esc.temperatura_temporada(T, r, d_warm=dv, d_cold=do, bloque_frio=bloque)
                out[s, i, j] = esc.casos_temporada(k, T, tmean, tmin, estado, H).sum()
            out[2, i, j] = previo(T, dv, do, r, estado_prev, H_prev)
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
        for T, inicio, out in ex.map(tarea, [(T, rs, estados[T], estados[T - 1]) for T in TEMP for rs in bloques]):
            partes.setdefault(T, {})[inicio] = out
    tot = {T: np.concatenate([v[i] for i in sorted(v)], axis=2) for T, v in partes.items()}

    idx = np.random.default_rng(3).integers(0, a.n, size=(500, a.n))

    def cociente(z1, z0):
        """R, CV (%) and 95% interval of the ratio of means (paired bootstrap)."""
        rb = z1[idx].mean(1)/z0[idx].mean(1)
        return z1.mean()/z0.mean(), 100*rb.std()/rb.mean(), np.percentile(rb, [2.5, 97.5])

    i00 = PUNTOS.index((0.0, 0.0))
    print(f'Largest coefficient of variation of R (%), kappa_ref, {a.n} realizations')
    for T in TEMP:
        cv = [max(cociente(tot[T][s, i], tot[T][s, i00])[1] for i in range(len(PUNTOS))) for s in range(3)]
        print(f'  {T}: ' + ' | '.join(f'{n} {v:.1f}' for n, v in zip(SUPERFICIES, cv)))

    print('\nSummer -2 and +2 °C (kappa_ref): R [95% interval]')
    for T in TEMP:
        txt = []
        for dv in (-2.0, 2.0):
            R, _, (lo, hi) = cociente(tot[T][0, PUNTOS.index((dv, 0.0))], tot[T][0, i00])
            txt.append(f'{dv:+.0f} °C: {R:.3f} [{lo:.3f}, {hi:.3f}]')
        print(f'  {T}: ' + ' | '.join(txt))
