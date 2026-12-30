"""Robustness to the calibration target (Supplementary Section S5, Table S7).

The chain of kappa_ref is refitted with observed climate and the model unchanged so
that simulated infections (July-June) equal 1, 2 or 3 times the reported cases
(seasons 2011 and 2015 keep the placeholder kappa = 150). Then the summer contrast
(+1 °C from October to March) is repeated at 0.5, 1 and 2 times the kappa_ref of each
target, from the state on 1 July of its own chain, for the seasons 2010, 2013, 2016
and 2021.

The synthetic temperatures are those of the robustness analyses (Supplementary
Fig. S10): realization r of season T uses the seed [8000, T, r]. R is the mean of
the perturbed cases divided by the mean of the same realizations without
perturbation, at the same kappa.

With 4 times the reported cases no kappa reproduces season 2012 and the chain stops
(``--factors 4`` shows it).

Usage (from the repository root; a few minutes with 8 workers)::

    python scripts/calibracion_objetivo.py --workers 8
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibracion_kappa as cal          # noqa: E402  observed-climate chain
import escenario_temporada as esc        # noqa: E402  synthetic temperature and epidemic

esc.SEMILLA = 8000                       # realizations of the robustness analyses
TEMP = [2010, 2013, 2016, 2021]
MULTIPLOS = [0.5, 1, 2]
K_GRID = np.geomspace(2, 20000, 45)
AJUSTADAS = [T for T in cal.TEMPORADAS if T not in cal.PLACEHOLDER]


def cadena(factor):
    """Chain of kappa with target factor x reported cases: {T: (kappa, state on 1 July, H)}.
    Stops at the first season without a root."""
    out, estado, H = {}, cal.ic_fija, None
    for T in cal.TEMPORADAS:
        if T in cal.PLACEHOLDER:
            k = cal.K_PLACEHOLDER
        else:
            objetivo = factor*cal.casos_clinicos[T]
            total = lambda kk: cal.correr_temporada(kk, T, estado, H)[0] - objetivo
            vals = np.array([total(kk) for kk in K_GRID])
            k = np.nan
            for a, b, va, vb in zip(K_GRID[:-1], K_GRID[1:], vals[:-1], vals[1:]):
                if va < 0 <= vb:
                    k = brentq(total, a, b, xtol=0.5)
                    break
            if np.isnan(k):
                print(f'target x{factor}: no kappa reproduces {T} (max simulated '
                      f'{vals.max() + objetivo:.0f}, target {objetivo:.0f}); the chain stops', flush=True)
                return factor, out
        out[T] = (k, estado, H)
        _, estado, H = cal.correr_temporada(k, T, estado, H)
    return factor, out


def tarea(args):
    """Baseline and summer +1 °C of realizations rs of season T, for every target and multiple."""
    T, rs, contextos = args
    out = {}
    for r in rs:
        temps = {'base': esc.temperatura_temporada(T, r), 'verano +1': esc.temperatura_temporada(T, r, d_warm=1.0)}
        for f, (k, estado, H) in contextos.items():
            for m in MULTIPLOS:
                for nombre, (tmean, tmin) in temps.items():
                    out.setdefault((f, m, nombre), []).append(
                        esc.casos_temporada(m*k, T, tmean, tmin, estado, H).sum())
    return T, out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--factors', type=int, nargs='+', default=[1, 2, 3], help='targets (x reported cases)')
    p.add_argument('--n', type=int, default=300, help='number of realizations')
    p.add_argument('--workers', type=int, default=1, help='parallel processes')
    a = p.parse_args()

    with ProcessPoolExecutor(a.workers) as ex:
        cadenas = dict(ex.map(cadena, a.factors))

    print('\nRefitted kappa_ref')
    print('season ' + ''.join(f'{"x" + str(f):>10}' for f in a.factors))
    for T in AJUSTADAS:
        print(f'{T:<7}' + ''.join(f'{cadenas[f][T][0]:10.1f}' if T in cadenas[f] else f'{"-":>10}'
                                  for f in a.factors))
    if 1 in cadenas:
        for f in a.factors:
            if f == 1:
                continue
            cociente = {T: cadenas[f][T][0]/cadenas[1][T][0] for T in AJUSTADAS if T in cadenas[f]}
            resto = [v for T, v in cociente.items() if T != 2012]
            if resto:
                print(f'x{f} / x1: {min(resto):.2f}-{max(resto):.2f}'
                      + (f' (2012: {cociente[2012]:.1f})' if 2012 in cociente else ''))

    validos = [f for f in a.factors if all(T in cadenas[f] for T in TEMP)]
    bloques = [range(i, min(i + 25, a.n)) for i in range(0, a.n, 25)]
    tareas = [(T, rs, {f: cadenas[f][T] for f in validos}) for T in TEMP for rs in bloques]
    tot = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for T, out in ex.map(tarea, tareas):
            for (f, m, nombre), x in out.items():
                tot.setdefault((f, m, T, nombre), []).extend(x)

    print(f'\nTable S7: R of a summer 1 °C warmer ({a.n} realizations, seed [8000, T, r])')
    print('                    ' + ''.join(f'{T:>8}' for T in TEMP))
    R = {}
    for f in validos:
        print(f'target x{f}')
        print(f'  kappa_ref         ' + ''.join(f'{cadenas[f][T][0]:8.0f}' for T in TEMP))
        for m in MULTIPLOS:
            for T in TEMP:
                R[(f, m, T)] = np.mean(tot[(f, m, T, 'verano +1')])/np.mean(tot[(f, m, T, 'base')])
            print(f'  R, {m:g} kappa_ref' + ' '*(7 - len(f'{m:g}')) + ''.join(f'{R[(f, m, T)]:8.2f}' for T in TEMP))
    if 1 in validos and len(validos) > 1:
        cambio = [R[(f, 1, T)]/R[(1, 1, T)] - 1 for f in validos if f != 1 for T in TEMP]
        print(f'\nChange of R at kappa_ref relative to target x1: {100*min(cambio):+.0f}% to {100*max(cambio):+.0f}%')
