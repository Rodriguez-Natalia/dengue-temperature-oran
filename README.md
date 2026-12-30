This folder contains the main code and data needed to reproduce the results of our
manuscript on temperature effects in a vector-host dengue model for San Ramón de la
Nueva Orán (Argentina).

Installation (Python >= 3.10):

    pip install -r requirements.txt
    pip install .

Contents:

    epidemi/core/   vector-host model, temperature generator and thermal interventions
    epidemi/data/   daily weather of Orán (Servicio Meteorológico Nacional), reported
                    cases (National Ministry of Health of Argentina) and assumed
                    imported cases
    parametros/     parameters of the temperature generator and reference kappa

Scripts (run from the repository root, e.g. python scripts/calibracion_kappa.py):

    calibracion_kappa.py          reference kappa of each season (Table 3)
    escenario_temporada.py        one temperature scenario of a season (basis of all experiments)
    calibracion_objetivo.py       Table S7
    recuperacion_kappa.py         Table S8
    otono_procesos.py             Table S6
    invierno_lluvia.py            Fig. S7
    incertidumbre_superficies.py  Monte Carlo error of the response surfaces (Sections 2.5 and 3.2)
    criaderos_secos.py            days with dry breeding sites (Section 2.2)

The longer scripts accept --workers N to run in parallel.
