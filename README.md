This folder contains the main code and data needed to reproduce the results of our
manuscript on temperature effects in a vector-host dengue model for San Ramón de la
Nueva Orán (Argentina).

INSTALLATION (Python >= 3.10)

    pip install -r requirements.txt
    pip install .

CONTENTS

epidemi/core/utils_changed_model.py
    Vector-host model (13 compartments, fourth-order Runge-Kutta with a daily step).
    change_k(k, beta_day, temporada, i_date, ...) runs the model between two dates with
    daily temperature, rainfall, humidity and imported cases, and one larval carrying
    capacity kappa per July-June season. It returns the daily new infections, the adult
    mosquitoes per person (V/H) and the daily state.

epidemi/core/temperature_generator.py
    Ten-day-block stochastic temperature generator (TemperatureGenerator). Draws anchor
    days every 3 days (Tmean normal, amplitude gamma), interpolates between them and
    adds noise scaled so that the daily variance matches the observed one.

epidemi/core/thermal_interventions.py
    Changes of day-to-day variability and of minimum temperature applied to a synthetic
    realization.

epidemi/core/utils.py
    Model constants, temperature- and rainfall-dependent rates, breeding-site water
    level, Runge-Kutta step and data loading.

epidemi/core/process_model.py
    Variant of the model in which each process (oviposition, aquatic stages, adults,
    transmission, evaporation) reads its own temperature series. With the same series
    in every process it gives exactly the result of change_k.

epidemi/data/
    Daily weather of Orán (Servicio Meteorológico Nacional): ORAN_2001_2022.txt (model
    input) and oran_diaria_98_22.txt (generator parameters, 2000-2022).
    Assumed imported cases: serie_ci_2001_2022.txt.
    Monthly reported cases per season, 2009-2022: new_clinic_cases.txt. Cases for
    2009-2017 were provided by the National Ministry of Health of Argentina
    (Gutierrez et al. 2022, Infectious Disease Modelling 7(4), 823-834,
    https://doi.org/10.1016/j.idm.2022.10.004); from 2018 onwards they come from the
    open dengue surveillance data of the Ministry of Health
    (http://datos.salud.gob.ar/dataset/vigilancia-de-dengue-y-zika).

parametros/
    parametros_bloques_mv_2000_2022.txt  normal parameters of each ten-day block
    gamma_bloques_mv_2000_2022.txt       gamma parameters of the amplitude (Tmean - Tmin)
    generador_config.json                spacing and noise factor
    deltas_trimestrales_2000.txt         quarterly delta of each year (observed mean temperature)
    lambdas_trimestrales_2000.txt        quarterly lambda of each year (observed minimum temperature)
    kappa_ref.txt                        reference kappa of each season (written by calibracion_kappa.py)

scripts/calibracion_kappa.py
    Fits kappa_ref of each season with observed climate, so that simulated infections
    (July-June) equal the reported cases.

        python scripts/calibracion_kappa.py

scripts/escenario_temporada.py
    Building block of every experiment in the paper. It generates the synthetic
    temperature of a season, applies a perturbation (for example +1 °C from October to
    March) and runs the epidemic from the state on 1 July of the observed-climate chain,
    with paired realizations (seed [7000, season, r]). It prints the baseline and
    perturbed mean cases and their ratio R.

        python scripts/escenario_temporada.py --season 2016 --d_warm 1 --n 300

    For example, season 2016 with +1 °C from October to March and kappa = kappa_ref gives
    R = 8.677 with 300 realizations (about 20 s).

SCRIPTS FOR SPECIFIC RESULTS

Each script prints the values reported in the manuscript. Times are with 8 parallel
processes (--workers 8); without --workers the scripts run in a single process.

scripts/calibracion_objetivo.py  (Supplementary Section S5, Table S7)
    Refits the chain of kappa_ref so that simulated infections equal 1, 2 or 3 times
    the reported cases and repeats the summer contrast (+1 °C) at 0.5, 1 and 2 times
    the kappa_ref of each target, with the realizations of the robustness analyses
    (seed [8000, season, r]). A few minutes.

        python scripts/calibracion_objetivo.py --workers 8

scripts/recuperacion_kappa.py  (Supplementary Section S5, Table S8)
    Recovery experiment: kappa is refitted with observed weather in which -2 to +2 °C
    is added from 1 October to 31 March, so that the true value is kappa_ref. Under a
    minute.

        python scripts/recuperacion_kappa.py --workers 8

scripts/otono_procesos.py  (Supplementary Table S6)
    Decomposition of the effect of the previous autumn (-2 and +2 °C in April-June of
    the previous season) by process, with epidemi/core/process_model.py. About 8
    minutes.

        python scripts/otono_procesos.py --workers 8

scripts/invierno_lluvia.py  (Supplementary Fig. S7)
    Winter temperature (-2 to +2 °C in July-September) crossed with the July-September
    rainfall of each of the 23 winters of 2000-2022; prints the mean effect for each
    class of winter rainfall. About 16 minutes.

        python scripts/invierno_lluvia.py --workers 8

scripts/incertidumbre_superficies.py  (Sections 2.5 and 3.2)
    Simulates the response surfaces of Fig. 5 and the summer x winter surface at
    kappa_ref and estimates, by a paired bootstrap, the Monte Carlo error of each ratio and the 95% intervals of a
    summer 2 °C cooler and warmer. About 20 minutes.

        python scripts/incertidumbre_superficies.py --workers 8

scripts/criaderos_secos.py  (Section 2.2)
    Days with dry breeding sites (water level zero) under observed weather in the
    2009-2022 seasons. A few seconds.

        python scripts/criaderos_secos.py

Seasons run from July to June and are named by the year in which they end.
