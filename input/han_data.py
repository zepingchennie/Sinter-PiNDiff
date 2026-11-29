"""Al-doped ZnO sintering data of Han et al. (2001): writes the training and test pickles to input/Exp_data_Han/.

Source
------
J. Han, P. Q. Mantas, A. M. R. Senos, "Densification and grain growth of Al-doped ZnO",
J. Mater. Res. 16 (2001) 459-468, https://doi.org/10.1557/JMR.2001.0069

Compositions 0, 0.08, 0.32, 0.60 and 1.20 mol% Al (Al/Zn, as reported), isothermal holds at 1100-1400 C.
Values were digitized from the plotted markers and are approximate.
  Fig. 1  relative density [% of theoretical density] vs hold time at 1200 C (10-480 min; for 1.20 mol% the
          10-min point lies below the plotted range and is missing)
  Fig. 2  relative density after a 120-min hold at 1100-1400 C (the single points at 1100, 1300 and 1400 C)
  Fig. 3  grain size [um] vs hold time at 1200 C (10-480 min; the undoped series has no 10-min point, it starts at
          60 min)
So density-time and grain-size-time series exist only at 1200 C; the other temperatures have one density point.
The paper gives no uncertainty for the fired densities or the grain sizes.

Initial state (t = 0)
---------------------
rho(0)  0.60, the green relative density reported for all compositions (p. 459: "0.60 +- 0.1", as printed).
G(0)    The grain size of the green compacts is not reported. G(0) = 0.26 um is the mean particle size of the starting
        ZnO powder. The same value is grain0 in input/case_setup_Han.yaml.

Train/test split
----------------
Train  0, 0.32, 1.20 mol% at 1100 C (120 min), 1200 C (density and grain-size series) and 1400 C (120 min)
Test   0.08 and 0.60 mol% at 1100, 1200 and 1400 C (composition interpolation);
       all five compositions at 1300 C (temperature interpolation)
The training set holds the lowest and the highest composition and temperature, so every test condition is an
interpolation.

Output
------
case_train_AlZnO.pkl  training conditions
case_comb_AlZnO.pkl   training conditions, then test conditions (test mode rolls out all of them)
Each pickle is a dict
  {case name: case dict, ..., 'cases_train': [names], 'cases_test': [names]}
with case names 'case_<x>Al_<T in C>' (x = Al content with 'p' for the decimal point, e.g. 0p08) and case dicts
  'Temperature'  hold temperature [C]
  'mol% Al'      Al content [mol%] (the composition input of the models)
  'mol% ZnO'     100 - Al content (solver/labels.py stores it as the base-oxide content x_base; no model uses it)
  'time_rho'     density observation times [s]
  'rho'          relative density [fraction of theoretical density]
  'time_grain'   grain-size observation times [s]   (1200 C only)
  'grain'        grain size [m]                      (1200 C only)
Entry 0 of each series is the initial state at t = 0.

Usage: python input/han_data.py
"""

from pathlib import Path
import pickle

import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "Exp_data_Han"
SUFFIX = "AlZnO"


# ----------------------------------------------------------------------------------------------------------------------
# Digitized data: Al content [mol%] -> hold temperature [C] -> time [min], relative density [% of theoretical density],
# grain size [um]
# ----------------------------------------------------------------------------------------------------------------------
RAW_DATA = {
    0.00: {
        "density": {
            1100: {"time_min": [120], "relative_density_pct": [94.3]},
            1200: {
                "time_min": [10, 60, 120, 240, 480],
                "relative_density_pct": [93.7, 94.5, 95.0, 95.2, 96.0],
            },
            1300: {"time_min": [120], "relative_density_pct": [96.1]},
            1400: {"time_min": [120], "relative_density_pct": [95.5]},
        },
        "grain": {
            1200: {
                "time_min": [60, 120, 240, 480],     # Fig. 3 shows no 10-min point for undoped ZnO
                "grain_um": [4.90, 5.80, 7.50, 8.85],
            },
        },
    },
    0.08: {
        "density": {
            1100: {"time_min": [120], "relative_density_pct": [92.8]},
            1200: {
                "time_min": [10, 60, 120, 240, 480],
                "relative_density_pct": [92.5, 93.4, 94.5, 95.8, 97.8],
            },
            1300: {"time_min": [120], "relative_density_pct": [99.2]},
            1400: {"time_min": [120], "relative_density_pct": [98.1]},
        },
        "grain": {
            1200: {
                "time_min": [10, 60, 120, 240, 480],
                "grain_um": [1.15, 3.40, 3.80, 4.75, 5.55],
            },
        },
    },
    0.32: {
        "density": {
            1100: {"time_min": [120], "relative_density_pct": [87.7]},
            1200: {
                "time_min": [10, 60, 120, 240, 480],
                "relative_density_pct": [84.6, 92.8, 94.1, 96.7, 98.4],
            },
            1300: {"time_min": [120], "relative_density_pct": [98.7]},
            1400: {"time_min": [120], "relative_density_pct": [98.1]},
        },
        "grain": {
            1200: {
                "time_min": [10, 60, 120, 240, 480],
                "grain_um": [1.05, 1.95, 2.25, 2.95, 3.30],
            },
        },
    },
    0.60: {
        "density": {
            1100: {"time_min": [120], "relative_density_pct": [82.1]},
            1200: {
                "time_min": [10, 60, 120, 240, 480],
                "relative_density_pct": [80.5, 90.0, 92.1, 95.4, 97.8],
            },
            1300: {"time_min": [120], "relative_density_pct": [97.7]},
            1400: {"time_min": [120], "relative_density_pct": [98.0]},
        },
        "grain": {
            1200: {
                "time_min": [10, 60, 120, 240, 480],
                "grain_um": [0.95, 1.65, 1.75, 2.10, 2.50],
            },
        },
    },
    1.20: {
        "density": {
            1100: {"time_min": [120], "relative_density_pct": [74.0]},
            1200: {
                "time_min": [60, 120, 240, 480],     # the 10-min point is below the plotted range of Fig. 1
                "relative_density_pct": [82.0, 84.5, 88.3, 92.0],
            },
            1300: {"time_min": [120], "relative_density_pct": [95.0]},
            1400: {"time_min": [120], "relative_density_pct": [98.0]},
        },
        "grain": {
            1200: {
                "time_min": [10, 60, 120, 240, 480],
                "grain_um": [0.95, 1.35, 1.60, 1.75, 1.90],
            },
        },
    },
}


# ----------------------------------------------------------------------------------------------------------------------
# Initial state (t = 0), see the module docstring
# ----------------------------------------------------------------------------------------------------------------------
INITIAL_RELATIVE_DENSITY = 0.60                             # green density, all compositions
INITIAL_GRAIN_UM = 0.26                                     # mean particle size of the starting powder


# ----------------------------------------------------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------------------------------------------------
def composition_label(x):
    """Composition part of a case name: 0.08 -> '0p08'."""
    return f"{x:.2f}".replace(".", "p")


def build_cases():
    """One case per composition and hold temperature, in SI units, with the initial state prepended to every series."""
    cases = {}
    for al_mol_pct, composition in RAW_DATA.items():
        for temperature, density in composition["density"].items():
            case = {
                "Temperature": temperature,
                "mol% Al": al_mol_pct,
                "mol% ZnO": 100.0 - al_mol_pct,
                "time_rho": np.concatenate(([0.0], np.asarray(density["time_min"], dtype=float) * 60.0)),
                "rho": np.concatenate(([INITIAL_RELATIVE_DENSITY],
                                       np.asarray(density["relative_density_pct"], dtype=float) / 100.0)),
            }
            if temperature in composition["grain"]:
                grain = composition["grain"][temperature]
                case["time_grain"] = np.concatenate(([0.0], np.asarray(grain["time_min"], dtype=float) * 60.0))
                grain_um = np.concatenate(([INITIAL_GRAIN_UM], np.asarray(grain["grain_um"], dtype=float)))
                case["grain"] = grain_um * 1.0e-6
            cases[f"case_{composition_label(al_mol_pct)}Al_{temperature}"] = case
    return cases


# ----------------------------------------------------------------------------------------------------------------------
# Train/test split (see the module docstring)
# ----------------------------------------------------------------------------------------------------------------------
CASES_TRAIN = [
    # density and grain-size series at 1200 C
    "case_0p00Al_1200",
    "case_0p32Al_1200",
    "case_1p20Al_1200",
    # density after 120 min at 1100 C
    "case_0p00Al_1100",
    "case_0p32Al_1100",
    "case_1p20Al_1100",
    # density after 120 min at 1400 C
    "case_0p00Al_1400",
    "case_0p32Al_1400",
    "case_1p20Al_1400",
]

CASES_TEST = [
    # composition interpolation, 1100 C (density after 120 min)
    "case_0p08Al_1100",
    "case_0p60Al_1100",
    # composition interpolation, 1200 C (density and grain-size series)
    "case_0p08Al_1200",
    "case_0p60Al_1200",
    # temperature interpolation, 1300 C (density after 120 min)
    "case_0p00Al_1300",
    "case_0p08Al_1300",
    "case_0p32Al_1300",
    "case_0p60Al_1300",
    "case_1p20Al_1300",
    # composition interpolation, 1400 C (density after 120 min)
    "case_0p08Al_1400",
    "case_0p60Al_1400",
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
    print(f"Initial relative density: {INITIAL_RELATIVE_DENSITY}; initial grain size: {INITIAL_GRAIN_UM} um")
