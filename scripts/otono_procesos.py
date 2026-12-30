"""Decomposition of the effect of the previous autumn by process (Supplementary Table S6).

For season T, a shift of -2 or +2 °C is added to the synthetic temperature of the
previous autumn (April-June of season T-1) and passed to one process at a time
(``epidemi/core/process_model.py``): oviposition rate theta(T), aquatic stages,
adults, transmission or evaporation; the other processes read the temperature of the
baseline. Summer is unperturbed and kappa = kappa_ref.

Each realization runs seasons T-1 and T from the state on 1 July of T-1 of the
observed-climate chain, with synthetic temperature from 1 July of T-2 (the 2009 block
starts on 1 January 2007, with observed weather until June 2008) and kappa_ref of
each season. Realization r uses the seed [7000, T, r], the realizations of the
response surfaces (Fig. 5e-h). R is the mean of the cases of season T divided by the
mean of the baseline. "All processes" applies the shift to every process, as in
Fig. 5e-h.

Usage (from the repository root; about 8 minutes with 8 workers)::

    python scripts/otono_procesos.py --workers 8
"""
import argparse
import calendar
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from epidemi.core.utils_changed_model import change_k, oran
from epidemi.core.process_model import change_k_canales, CANALES

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import escenario_temporada as esc        # noqa: E402  generator, kappa_ref and observed-climate states

beta_day = 3
SEMILLA = 7000
TEMP = [2010, 2013, 2016, 2021]
DESPLAZAMIENTOS = [-2.0, 2.0]
NOMBRES = {'oviposicion': 'Oviposition rate theta(T)', 'acuatica': 'Aquatic stages', 'adultas': 'Adults',
           'transmision': 'Transmission', 'evaporacion': 'Evaporation'}
TMIN_OBS, TMEAN_OBS = oran[:, 0], oran[:, 2]
FECHAS_OBS = np.arange(np.datetime64('2001-01-01'), np.datetime64('2001-01-01') + len(oran), dtype='datetime64[D]')


def inicio(T):
    """Start of the run: 1 July of T-2 (start of season T-1), or 1 January 2007 for the 2009 block."""
    return '2007-01-01' if T - 1 == 2009 else f'{T-2}-07-01'


def lista_k(T):
    """kappa_ref(T-1) during season T-1 (the 2009 block from 2007) and kappa_ref(T) from 1 July of T-1."""
    n_prev = 3 if T - 1 == 2009 else 1
    return [esc.kappa_ref[T - 1]]*n_prev + [esc.kappa_ref[T]]*(20 - n_prev)


def temperaturas(T, d_otono, r, d_verano=0.0):
    """Full series (from 2001-01-01) with synthetic temperature from 1 July of T-2 to 2 July of T,
    d_otono added to April-June of T-1 (the previous autumn) and d_verano to October-March of season T."""
    np.random.seed([SEMILLA, T, r])
    tmean, tmin = TMEAN_OBS.copy(), TMIN_OBS.copy()
    desde, hasta = np.datetime64(f'{T-2}-07-01'), np.datetime64(f'{T}-07-02')
    for anio in (T - 2, T - 1, T):
        pert = np.zeros(36)
        if anio == T - 1:
            pert[9:18] = d_otono
            pert[27:] = d_verano
        elif anio == T:
            pert[:9] = d_verano
        medias = esc.PB.tmean.values + np.repeat(esc.DELTAS.loc[anio].values, 9) + pert
        escala = esc.PG.scale.values*np.repeat(esc.LAMBDAS.loc[anio].values, 9)
        tn, _, tm = esc.GEN[calendar.isleap(anio)].generate_year(
            medias, esc.PB.std_tmean.values, esc.PB.std_tmax.values, esc.PB.std_tmin.values, esc.PG.Shape.values,
            escala)
        f = np.arange(np.datetime64(f'{anio}-01-01'), np.datetime64(f'{anio+1}-01-01'), dtype='datetime64[D]')
        sel = (f >= desde) & (f <= hasta)
        idx = (f[sel] - np.datetime64('2001-01-01')).astype(int)
        tmean[idx], tmin[idx] = np.asarray(tm)[sel], np.asarray(tn)[sel]
    return tmean, tmin


def casos_T(T, G):
    """Infections of season T (1 July of T-1 to 30 June of T) from a run that starts at inicio(T)."""
    f = np.arange(np.datetime64(inicio(T)), np.datetime64(inicio(T)) + len(G), dtype='datetime64[D]')
    return G[(f >= np.datetime64(f'{T-1}-07-01')) & (f <= np.datetime64(f'{T}-06-30'))].sum()


def correr(T, d_otono, procesos, r, estado, H):
    """Cases of season T with the previous autumn shifted by d_otono only in `procesos`."""
    tm0, tn0 = temperaturas(T, 0.0, r)
    tm1, tn1 = temperaturas(T, d_otono, r) if procesos else (tm0, tn0)
    tmc = {c: (tm1 if c in procesos else tm0) for c in CANALES}
    tnc = {c: (tn1 if c in procesos else tn0) for c in CANALES}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        G, _, _ = change_k_canales(lista_k(T), beta_day, [inicio(T), f'{T}-07-02'], '2001-01-01', estado, tmc, tnc,
                                   initial_H=H)
    return casos_T(T, G)


def verificar(T, estado, H):
    """With every process perturbed, the variant gives exactly the result of change_k."""
    tm, tn = temperaturas(T, 2.0, 0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        G, _, _ = change_k(lista_k(T), beta_day, [inicio(T), f'{T}-07-02'], '2001-01-01', initial_c=estado, ci=None,
                           tmin=tn, tmean=tm, initial_H=H)
    return casos_T(T, G) == correr(T, 2.0, CANALES, 0, estado, H)


def tarea(args):
    T, rs, (estado, H) = args
    escenarios = [('base', 0.0, ())] + [(('todos', d), d, CANALES) for d in DESPLAZAMIENTOS] \
        + [((c, d), d, (c,)) for d in DESPLAZAMIENTOS for c in CANALES]
    return T, {nombre: [correr(T, d, procesos, r, estado, H) for r in rs] for nombre, d, procesos in escenarios}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--n', type=int, default=300, help='number of realizations')
    p.add_argument('--workers', type=int, default=1, help='parallel processes')
    a = p.parse_args()

    estados = esc.estados_observados()
    contexto = {T: estados[T - 1] for T in TEMP}           # state and H on 1 July of T-1
    assert all(verificar(T, *contexto[T]) for T in TEMP), 'the per-process variant does not reproduce change_k'

    bloques = [range(i, min(i + 25, a.n)) for i in range(0, a.n, 25)]
    tot = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for T, out in ex.map(tarea, [(T, rs, contexto[T]) for T in TEMP for rs in bloques]):
            for nombre, x in out.items():
                tot.setdefault((T, nombre), []).extend(x)

    R = {(T, nombre): np.mean(x)/np.mean(tot[(T, 'base')]) for (T, nombre), x in tot.items()}
    print(f'Table S6: R of season T ({a.n} realizations, seed [7000, T, r], kappa_ref)')
    print(' '*28 + ''.join(f'{T:>8}' for T in TEMP))
    for d in DESPLAZAMIENTOS:
        print(f'previous autumn {d:+.0f} °C')
        for c in CANALES:
            print(f'  {NOMBRES[c]:<26}' + ''.join(f'{R[(T, (c, d))]:8.2f}' for T in TEMP))
        prod = {T: np.prod([R[(T, (c, d))] for c in CANALES]) for T in TEMP}
        print(f'  {"Product of the five":<26}' + ''.join(f'{prod[T]:8.2f}' for T in TEMP))
        print(f'  {"All processes":<26}' + ''.join(f'{R[(T, ("todos", d))]:8.2f}' for T in TEMP))

    # Share of each process on a logarithmic scale: log R(process) / log R(all processes)
    print('\nShare of the effect on season T, log R(process) / log R(all), range over seasons and both shifts')
    for c in CANALES:
        s = [np.log(R[(T, (c, d))])/np.log(R[(T, ('todos', d))]) for T in TEMP for d in DESPLAZAMIENTOS]
        print(f'  {NOMBRES[c]:<26} {np.round(100*min(s)) + 0.0:5.0f}% to {np.round(100*max(s)) + 0.0:4.0f}%')
    dif = [abs(np.prod([R[(T, (c, d))] for c in CANALES])/R[(T, ('todos', d))] - 1)
           for T in TEMP for d in DESPLAZAMIENTOS]
    print(f'Product of the five vs all processes: {100*min(dif):.0f}-{100*max(dif):.0f}%')
