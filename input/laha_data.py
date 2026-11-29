"""CaO-doped ThO2 sintering data of Laha and Das (1971): writes the training and test pickles to input/Exp_data_Laha/.

Source
------
S. N. Laha, A. R. Das, "Isothermal grain growth and sintering in pure ThO2 and ThO2-CaO compositions",
J. Nucl. Mater. 39 (1971) 285-291, https://doi.org/10.1016/0022-3115(71)90147-4

Compositions 0, 2.31, 4.25 and 8.8 mol% CaO, isothermal holds of 5-120 min at 1300, 1400, 1500, 1550 and 1600 C.
Values were digitized from the plotted markers and are approximate.
  Fig. 2a-d  porosity [%] vs hold time at all five temperatures; relative density = 1 - porosity
  Fig. 1a-d  grain size [um] vs hold time at 1500, 1550 and 1600 C
Laha and Das report that duplicate density measurements agree within 1 %; they give no grain-size uncertainty.

Initial state (t = 0)
---------------------
rho(0)  1 - the midpoint of the initial-porosity range reported for each composition (Sec. 7): 0.371-0.379, 0.307-0.319,
        0.330-0.338 and 0.321-0.326 for 0, 2.31, 4.25 and 8.8 mol% CaO.
G(0)    The paper states only that the initial grain size is "less than 2 um" (p. 288). G(0) = 2 um is this upper
        bound. The same value is grain0 in input/case_setup_Laha.yaml.

Train/test split
----------------
Train  0 and 4.25 mol% CaO at 1300, 1500 and 1600 C
Test   0 and 4.25 mol% at 1400 and 1550 C (temperature interpolation);
       2.31 mol% at all five temperatures (composition interpolation);
       8.8 mol% at all five temperatures (composition extrapolation, beyond the trained 0-4.25 mol%)

Output
------
case_train_inter1315160p4p.pkl  training conditions
case_comb_inter1315160p4p.pkl   training conditions, then test conditions (test mode rolls out all of them)
The suffix names the training set: temperatures 13, 15, 16 (1300, 1500, 1600 C) and compositions 0p, 4p (0 and
4.25 mol% CaO). Each pickle is a dict
  {case name: case dict, ..., 'cases_train': [names], 'cases_test': [names]}
with case names 'case_<x>CaO_<T in C>' (x = CaO content with 'p' for the decimal point, e.g. 2p31) and case dicts
  'Temperature'  hold temperature [C]
  'mol% ThO2'    100 - CaO content (solver/labels.py stores it as the base-oxide content x_base; no model uses it)
  'mol% CaO'     CaO content [mol%] (the composition input of the models)
  'time_rho'     density observation times [s]
  'rho'          relative density [fraction of theoretical density]
  'time_grain'   grain-size observation times [s]   (1500-1600 C only)
  'grain'        grain size [m]                      (1500-1600 C only)
Entry 0 of each series is the initial state at t = 0.

Usage: python input/laha_data.py
"""

from pathlib import Path
import pickle

import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "Exp_data_Laha"
SUFFIX = "inter1315160p4p"


# ----------------------------------------------------------------------------------------------------------------------
# Digitized data: CaO content [mol%] -> initial porosity range [fraction] and, per hold temperature [C],
# time [min], porosity [%], grain size [um]
# ----------------------------------------------------------------------------------------------------------------------
RAW_DATA = {
    0.00: {
        "initial_porosity_range": [0.371, 0.379],
        "porosity": {
            1300: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [32.05, 30.90, 29.87, 29.03, 27.92, 26.40],
            },
            1400: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [27.47, 25.98, 24.72, 23.95, 22.84, 21.89],
            },
            1500: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [21.05, 19.83, 19.14, 18.95, 17.92, 17.38],
            },
            1550: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [18.91, 18.15, 17.42, 16.81, 16.27, 15.74],
            },
            1600: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [15.01, 14.56, 14.17, 14.10, 14.02, 13.94],
            },
        },
        "grain": {
            1500: {
                "time_min": [10, 30, 60, 120],
                "grain_um": [3.60, 3.90, 4.70, 5.40],
            },
            1550: {
                "time_min": [10, 30, 60, 120],
                "grain_um": [5.10, 7.00, 7.70, 8.80],
            },
            1600: {
                "time_min": [10, 30, 60, 120],
                "grain_um": [5.90, 7.40, 8.90, 10.40],
            },
        },
    },
    2.31: {
        "initial_porosity_range": [0.307, 0.319],
        "porosity": {
            1300: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [27.90, 27.17, 26.29, 25.68, 24.45, 22.73],
            },
            1400: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [24.80, 23.50, 22.81, 21.96, 21.54, 20.35],
            },
            1500: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [21.47, 20.43, 19.28, 19.05, 18.17, 17.40],
            },
            1550: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [20.05, 19.21, 18.13, 17.71, 17.29, 16.64],
            },
            1600: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [17.33, 16.14, 15.37, 15.11, 14.49, 14.15],
            },
        },
        "grain": {
            1500: {
                "time_min": [30, 60, 120],
                "grain_um": [4.21, 5.65, 5.98],
            },
            1550: {
                "time_min": [30, 60, 120],
                "grain_um": [5.60, 6.35, 8.07],
            },
            1600: {
                "time_min": [30, 60, 120],
                "grain_um": [6.19, 7.08, 8.90],
            },
        },
    },
    4.25: {
        "initial_porosity_range": [0.330, 0.338],
        "porosity": {
            1300: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [30.28, 29.59, 28.64, 28.07, 27.15, 25.97],
            },
            1400: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [25.82, 24.33, 23.34, 22.58, 21.51, 20.48],
            },
            1500: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [21.39, 20.33, 19.14, 18.53, 17.12, 15.52],
            },
            1550: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [20.21, 19.22, 18.04, 16.32, 14.76, 14.38],
            },
            1600: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [17.47, 16.09, 15.14, 14.60, 13.50, 12.24],
            },
        },
        "grain": {
            1500: {
                "time_min": [30, 60, 120],
                "grain_um": [4.43, 5.29, 6.21],
            },
            1550: {
                "time_min": [30, 60, 120],
                "grain_um": [4.75, 6.03, 7.07],
            },
            1600: {
                "time_min": [30, 60, 120],
                "grain_um": [5.72, 6.47, 8.83],
            },
        },
    },
    8.80: {
        "initial_porosity_range": [0.321, 0.326],
        "porosity": {
            1300: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [30.89, 30.66, 30.39, 30.13, 29.94, 29.79],
            },
            1400: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [29.22, 28.65, 27.92, 27.39, 26.44, 24.96],
            },
            1500: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [21.04, 19.33, 17.70, 16.56, 14.20, 10.86],
            },
            1550: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [19.14, 17.51, 15.61, 14.47, 12.49, 9.41],
            },
            1600: {
                "time_min": [5, 10, 20, 30, 60, 120],
                "porosity_pct": [17.28, 15.30, 13.48, 12.38, 10.25, 7.40],
            },
        },
        "grain": {
            1500: {
                "time_min": [30, 60, 120],
                "grain_um": [4.18, 4.60, 5.40],
            },
            1550: {
                "time_min": [30, 60, 120],
                "grain_um": [4.57, 5.40, 7.30],
            },
            1600: {
                "time_min": [30, 60, 120],
                "grain_um": [4.89, 6.58, 8.79],
            },
        },
    },
}


# ----------------------------------------------------------------------------------------------------------------------
# Initial state (t = 0), see the module docstring; the initial porosity is RAW_DATA[x]["initial_porosity_range"]
# ----------------------------------------------------------------------------------------------------------------------
INITIAL_GRAIN_UM = 2.0                                      # upper bound of the reported initial grain size


# ----------------------------------------------------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------------------------------------------------
def composition_label(x):
    """Composition part of a case name: 2.31 -> '2p31'."""
    return f"{x:.2f}".replace(".", "p")


def build_cases():
    """One case per composition and hold temperature, in SI units, with the initial state prepended to every series."""
    cases = {}
    for cao_mol_pct, composition in RAW_DATA.items():
        initial_porosity_pct = np.mean(composition["initial_porosity_range"]) * 100.0
        for temperature, porosity in composition["porosity"].items():
            porosity_pct = np.concatenate(([initial_porosity_pct], np.asarray(porosity["porosity_pct"], dtype=float)))
            case = {
                "Temperature": temperature,
                "mol% ThO2": 100.0 - cao_mol_pct,
                "mol% CaO": cao_mol_pct,
                "time_rho": np.concatenate(([0.0], np.asarray(porosity["time_min"], dtype=float) * 60.0)),
                "rho": 1.0 - porosity_pct / 100.0,
            }
            if temperature in composition["grain"]:
                grain = composition["grain"][temperature]
                case["time_grain"] = np.concatenate(([0.0], np.asarray(grain["time_min"], dtype=float) * 60.0))
                grain_um = np.concatenate(([INITIAL_GRAIN_UM], np.asarray(grain["grain_um"], dtype=float)))
                case["grain"] = grain_um * 1.0e-6
            cases[f"case_{composition_label(cao_mol_pct)}CaO_{temperature}"] = case
    return cases


# ----------------------------------------------------------------------------------------------------------------------
# Train/test split (see the module docstring); test conditions by row: composition, temperature
# ----------------------------------------------------------------------------------------------------------------------
CASES_TRAIN = [
    "case_0p00CaO_1300", "case_0p00CaO_1500", "case_0p00CaO_1600",
    "case_4p25CaO_1300", "case_4p25CaO_1500", "case_4p25CaO_1600",
]

CASES_TEST = [
    # temperature interpolation
    "case_0p00CaO_1400", "case_0p00CaO_1550",
    # composition interpolation
    "case_2p31CaO_1300", "case_2p31CaO_1400", "case_2p31CaO_1500", "case_2p31CaO_1550", "case_2p31CaO_1600",
    # temperature interpolation
    "case_4p25CaO_1400", "case_4p25CaO_1550",
    # composition extrapolation
    "case_8p80CaO_1300", "case_8p80CaO_1400", "case_8p80CaO_1500", "case_8p80CaO_1550", "case_8p80CaO_1600",
]


def save_dataset(output_dir=OUTPUT_DIR):
    """Write case_train_<SUFFIX>.pkl and case_comb_<SUFFIX>.pkl to output_dir."""
    cases = build_cases()
    assert sorted(CASES_TRAIN + CASES_TEST) == sorted(cases), "every case must be in exactly one of the two lists"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, names in (("case_train", CASES_TRAIN), ("case_comb", CASES_TRAIN + CASES_TEST)):
        data = {case: cases[case] for case in names}
        data["cases_test"] = CASES_TEST
        data["cases_train"] = CASES_TRAIN
        with open(output_dir / f"{name}_{SUFFIX}.pkl", "wb") as f:
            pickle.dump(data, f)


if __name__ == "__main__":
    save_dataset(OUTPUT_DIR)
    print(f"Wrote case_train_{SUFFIX}.pkl and case_comb_{SUFFIX}.pkl to {OUTPUT_DIR}")
    print(f"Training conditions ({len(CASES_TRAIN)}): {CASES_TRAIN}")
    print(f"Test conditions ({len(CASES_TEST)}): {CASES_TEST}")
    for x, composition in RAW_DATA.items():
        print(f"{x:g} mol% CaO: initial relative density {1.0 - np.mean(composition['initial_porosity_range']):.4f}")
    print(f"Initial grain size: {INITIAL_GRAIN_UM} um")
