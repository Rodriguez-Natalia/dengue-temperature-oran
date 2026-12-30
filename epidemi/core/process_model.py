"""Variant of the model in which each process reads its own temperature series.

Used to decompose the effect of the previous autumn by process (Supplementary
Table S6, ``scripts/otono_procesos.py``): the chosen process receives the perturbed
temperature and the others the temperature of the baseline. With the same series in
every process, `change_k_canales` gives exactly the same result as
`utils_changed_model.change_k` (same code and operations; the script checks it).

Processes (keys of the temperature dictionaries):

- 'oviposicion': theta(T) in oviposition, beta_day*theta(T)*V (Eq. 1).
- 'acuatica': development and mortality of wet eggs, larvae and pupae (m_E, m_L,
  mu_L, m_P, mu_P), larval maturation threshold (Tmin < 13.4) and cold loss
  (Tmin < Temp_ACUATICA).
- 'adultas': adult mortality muerte_V(T) and cold mortality (Tmin < MATAR_VECTORES).
- 'transmision': biting theta(T) and the threshold Tmin < NO_INFECCION in both
  directions, the infection counter and extrinsic incubation (sigma_V).
- 'evaporacion': water level of breeding sites (hume).
"""
import numpy as np
import pandas as pd

import epidemi.core.utils_changed_model as UCM
from epidemi.core.utils_changed_model import (
    MIObh, MIObv, bite_rate, mu_Dry, mu_Wet, Remove_infect, Remove_expose, MATAR_VECTORES, NO_INFECCION,
    Temp_ACUATICA, RATE_CASOS_IMP, MU_MOSQUITO_JOVEN, MADURACION_MOSQUITO, MU_MOSQUITA_ADULTA, Hmax, hogares,
    poblacion, oran, egg_wet, C_Gillet, hume, theta_T, rate_mx, muerte_V, runge, SUPERVIVENCIA_ACUATICA,
    MUERTE_FRIO_ADULTAS,
)

CANALES = ('oviposicion', 'acuatica', 'adultas', 'transmision', 'evaporacion')


def modelo_canales(v, t, EV, H_t, TM, TN, Rain, CasosImp, beta_day, Kmax):
    """As `utils_changed_model.modelo`, with Tmean (TM) and Tmin (TN) per process (dictionaries of series)."""

    dv = np.zeros(13)

    tt = int(t)

    E_D 	=	v[0]
    E_W		=	v[1]
    L		=	v[2]
    P		=	v[3]
    M		=	v[4]
    V		=	v[5]
    V_S		=	v[6]
    V_E		=	v[7]
    V_I		=	v[8]
    H_S		=	v[9]
    H_E		=	v[10]
    H_I		=	v[11]
    H_R		=	v[12]

    Tm_ovi = TM['oviposicion'][tt]
    Tm_acu, Tn_acu = TM['acuatica'][tt], TN['acuatica'][tt]
    Tm_adu, Tn_adu = TM['adultas'][tt], TN['adultas'][tt]
    Tm_tra, Tn_tra = TM['transmision'][tt], TN['transmision'][tt]

    rain    = Rain[tt]

    beta_day_theta_0 = beta_day*theta_T(Tm_ovi)

    fR      = egg_wet(rain)

    KL      = hogares*( Kmax*H_t/Hmax + 1.0 )

    m_E_C_G = 0.24*rate_mx(Tm_acu, 10798.,100000.,14184.)*C_Gillet(L,KL)

    m_L     = 0.2088*rate_mx(Tm_acu, 26018.,55990.,304.6)

    if (Tn_acu < 13.4):
        m_L = 0.

    mu_L    = 0.01 + 0.9725*np.exp(- (Tm_acu - 4.85)/2.7035)

    C_L     = 1.5*(L/KL)

    m_P		=	0.384*rate_mx(Tm_acu, 14931.,-472379.,148.)

    mu_P	=	0.01 + 0.9725*np.exp(- (Tm_acu - 4.85)/2.7035)

    b_theta_pV	=	bite_rate*theta_T(Tm_tra)*MIObv

    if ( Tn_tra < NO_INFECCION):
        b_theta_pV = 0.

    mu_V    = muerte_V(Tm_adu)*MU_MOSQUITA_ADULTA

    if ( Tn_adu < MATAR_VECTORES):
        mu_V = MUERTE_FRIO_ADULTAS

    m_M     = MADURACION_MOSQUITO

    mu_M    = MU_MOSQUITO_JOVEN

    b_theta_pH		=	bite_rate*theta_T(Tm_tra)*MIObh
    if ( Tn_tra < NO_INFECCION ):
        b_theta_pH = 0.

    sigma_H			=	1./Remove_expose
    gama			=	1./Remove_infect

    deltaI = RATE_CASOS_IMP*CasosImp[tt]

    if (Tn_acu < Temp_ACUATICA):
        mu_frio = 1. - SUPERVIVENCIA_ACUATICA
    else:
        mu_frio = 0.

    dv[0]	=	beta_day_theta_0*V - fR*E_D - mu_Dry*E_D

    dv[1]	=	fR*E_D - m_E_C_G*E_W - mu_Wet*E_W - mu_frio*E_W

    dv[2]	=	m_E_C_G*E_W - m_L*L - ( mu_L + C_L )*L - mu_frio*L

    dv[3]	=	m_L*L - m_P*P - mu_P*P - mu_frio*P

    dv[4]	=	m_P*P - m_M*M - mu_M*M

    dv[5]	=	0.5*m_M*M - mu_V*V

    dv[6]	=	0.5*m_M*M - b_theta_pV*(H_I/poblacion)*V_S - mu_V*V_S

    dv[7]	=	b_theta_pV*(H_I/poblacion)*V_S - EV - mu_V*V_E

    dv[8]	=	EV - mu_V*V_I

    dv[9]	=	- b_theta_pH*(H_S/poblacion)*V_I

    dv[10]	=	b_theta_pH*(H_S/poblacion)*V_I - sigma_H*H_E

    dv[11]	=	sigma_H*H_E - gama*H_I + deltaI

    dv[12]	=	gama*H_I - deltaI

    return dv


def nuevos_casos(Tmean_t, Tmin_t, v):
    """As `utils_changed_model.nuevos_casos`."""
    if Tmin_t < NO_INFECCION:
        return 0.
    return bite_rate*theta_T(Tmean_t) * MIObh * v[8] * v[9]/poblacion


def change_k_canales(k, beta_day, temporada, i_date, initial_c, tmean_c, tmin_c, initial_H=None):
    """`utils_changed_model.change_k` with one temperature series per process.

    Args:
        k, beta_day, temporada, i_date, initial_c, initial_H: as in `change_k`
            (imported cases from the package series; observed rainfall and humidity,
            indexed from 2001-01-01).
        tmean_c, tmin_c (dict): process -> full series indexed from `i_date` (keys of
            CANALES; Tmin is not used by 'oviposicion' or 'evaporacion').

    Returns:
        (G_T, aedes, tabla), as `change_k`.
    """
    i_temporada = (np.datetime64(temporada[0]) - np.datetime64(i_date)).astype(int)
    f_temporada = (np.datetime64(temporada[1]) - np.datetime64(i_date)).astype(int) + 1

    i_ci = (np.datetime64(temporada[0]) - np.datetime64('2001-01-01')).astype(int)
    f_ci = (np.datetime64(temporada[1]) - np.datetime64('2001-01-01')).astype(int) + 1

    TM = {c: tmean_c[c][i_temporada:f_temporada] for c in CANALES}
    TN = {c: tmin_c[c][i_temporada:f_temporada] for c in CANALES if c in tmin_c}
    Tm_tra, Tn_tra, Tm_eva = TM['transmision'], TN['transmision'], TM['evaporacion']

    HR = oran[i_ci:f_ci,4]
    Rain = oran[i_ci:f_ci,3]

    DAYS = np.size(Tm_tra)

    casosIMP = UCM.load_data_file('serie_ci_2001_2022.txt')[i_ci:f_ci]

    v = np.array(initial_c, dtype=float)[:13].copy()

    H_t  = 24. if initial_H is None else float(initial_H)

    dias = DAYS-1
    V_time = np.zeros((dias,13))
    V_time[0,:] = v

    aedes = np.empty(dias)
    aedes[0] = v[5]/poblacion

    G_T = np.empty(dias)
    G_T[0] = nuevos_casos(Tm_tra[0], Tn_tra[0], v)

    inicio = np.datetime64(temporada[0])
    fin = np.datetime64(temporada[1])
    fechas = np.arange(inicio, fin + 1, dtype='datetime64[D]')

    años = fechas.astype('datetime64[Y]')
    meses = fechas.astype('datetime64[M]')
    mes_num = (meses - años).astype(int) + 1
    dia_num = (fechas - meses).astype(int) + 1

    julio = np.where((mes_num == 6) & (dia_num == 30))[0]
    julio = julio[0:-1]

    valor = 0
    Kmax = k[valor]

    for t in range(1,dias):
        h = 1.
        G_T[t]	=  nuevos_casos(Tm_tra[t], Tn_tra[t], v)

        sigma_V     =	1./(1. + (0.1216*Tm_tra[int(t)]*Tm_tra[int(t)] - 8.66*Tm_tra[int(t)] + 154.79) )

        EV = sigma_V*v[7]
        H_t     = hume(H_t,Rain[int(t)], Tm_eva[int(t)], HR[int(t)])

        v = runge(modelo_canales,t,h,v,args=(EV,H_t,TM,TN,Rain,casosIMP,beta_day,Kmax))

        v[v < 0.] = 0.

        V_time[t,:] = v
        aedes[t] = v[5]/poblacion

        if t in julio:
            valor = valor + 1
        Kmax = k[valor]

    labels = ["ED","EW","L","P","M","V","V_S","V_E","V_I","H_S","H_E","H_I","H_R"]
    tabla = pd.DataFrame(V_time, columns=labels)

    return G_T, aedes, tabla
