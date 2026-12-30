"""Days with dry breeding sites under observed weather (Section 2.2, after Eq. 8).

When the water level of breeding sites W (Eq. 7) is zero, the larval carrying capacity
K_L equals the number of households whatever the value of kappa. The water level is
computed with observed rainfall, mean temperature and humidity from 1 January 2007
(initial level 24 mm, as in ``change_k``), and the days of the 2009-2022 seasons
(July 2008 to June 2022) are counted. Only the water-level equation is used; no
epidemic is simulated.

Usage (from the repository root; a few seconds)::

    python scripts/criaderos_secos.py
"""
import pandas as pd

from epidemi.core.utils import hume, Hmax, load_data_file

datos = load_data_file('ORAN_2001_2022.txt')                    # tmin tmax tmean rain hr, daily from 2001-01-01
clima = pd.DataFrame(datos[:, :5], index=pd.date_range('2001-01-01', periods=len(datos)),
                     columns=['tmin', 'tmax', 'tmean', 'rain', 'hr']).loc['2007-01-01':'2022-06-30']
W, h = [], 24.
for lluvia, tmean, hr in zip(clima.rain, clima.tmean, clima.hr):
    h = hume(h, lluvia, tmean, hr)
    W.append(h)
W = pd.Series(W, index=clima.index).loc['2008-07-01':]/Hmax     # seasons 2009-2022
seco = W[W == 0]
dic_may = W[W.index.month.isin([12, 1, 2, 3, 4, 5])]

print(f'Days with dry breeding sites: {len(seco)} of {len(W)} ({100*len(seco)/len(W):.1f}%)')
print('By month:', seco.groupby(seco.index.month).size().to_dict())
print('Seasons:', sorted({d.year + 1 if d.month >= 7 else d.year for d in seco.index}))
print(f'December-May: minimum W/Wmax = {dic_may.min():.2f}')
