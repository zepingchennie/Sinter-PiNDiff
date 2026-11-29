"""MgO sintering data of Gupta (1971): writes the training and test pickles to input/Exp_data_Gupta/.

Source
------
T. K. Gupta, "Sintering of MgO: Densification and grain growth", J. Mater. Sci. 6 (1971) 25-32,
https://doi.org/10.1007/BF00550287

The specimens were put into a furnace already at the hold temperature, so every condition is an isothermal hold.
Values were digitized from the plotted markers and are approximate; times are rounded to the nominal hold times.
  Fig. 2  relative density [% of theoretical density] vs hold time (log axis) at 1450, 1500, 1550, 1600 and 1650 C
  Fig. 3  grain size [um] vs the square root of hold time at 1450, 1500, 1550 and 1600 C (no grain-size data at
          1650 C)
Gupta reports that two density methods (several samples, successive measurements on one sample) agree within 5 %.

Initial state (t = 0)
---------------------
rho(0)  The presintered compacts (900 C / 1 h) had 1.66-1.67 g/cm3 (p. 25). The paper does not state the theoretical
        density; with 3.58 g/cm3 for MgO, the midpoint 1.665 g/cm3 is a relative density of 0.465.
G(0)    The grain size after presintering is not reported. G(0) = 0.2 um is the particle size of the calcined powder
        (p. 25 and Fig. 1; calcined at 1050 C / 4 h). Presintering is assumed not to coarsen it: Gupta observes no
        grain growth below 65 % of theoretical density, and his G^2 = kt law (Q = 75.5 kcal/mol) gives
        0.2 -> 0.206 um after 900 C / 1 h. The same value is grain0 in input/case_setup_Gupta.yaml.

Train/test split
----------------
Train  1450, 1550, 1650 C (grain size is observed at 1450 and 1550 C)
Test   1500, 1600 C
The training set holds the lowest and the highest temperature, so both test temperatures are interpolations.

Output
------
case_train_MgO-145-155-165.pkl  training conditions
case_comb_MgO-145-155-165.pkl   training conditions, then test conditions (test mode rolls out all of them)
The suffix lists the training temperatures (1450, 1550, 1650 C). Each pickle is a dict
  {case name: case dict, ..., 'cases_train': [names], 'cases_test': [names]}
with case names 'case_MgO_<T in C>' and case dicts
  'Temperature'  hold temperature [C]
  'mol% MgO'     100.0 (solver/labels.py stores it as the base-oxide content x_base; no model uses it)
  'time_rho'     density observation times [s]
  'rho'          relative density [fraction of theoretical density]
  'time_grain'   grain-size observation times [s]   (only conditions with grain-size data)
  'grain'        grain size [m]                      (only conditions with grain-size data)
Entry 0 of each series is the initial state at t = 0.

Usage: python input/Gupta_data.py
"""

from pathlib import Path
import pickle

import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "Exp_data_Gupta"
SUFFIX = "MgO-145-155-165"


# ----------------------------------------------------------------------------------------------------------------------
# Digitized data: hold temperature [C] -> time [min], relative density [% of theoretical density], grain size [um]
# ----------------------------------------------------------------------------------------------------------------------
RAW_DATA = {
    1450: {
        "density": {
            "time_min": [20, 30, 50, 100, 200, 450],
            "relative_density_pct": [64.05, 68.85, 72.63, 80.00, 88.42, 94.70],
        },
        "grain": {
            "time_min": [100, 450, 1000],
            "grain_um": [8.49, 19.67, 30.90],
        },
    },
    1500: {
        "density": {
            "time_min": [10, 20, 30, 50, 100, 200, 500],
            "relative_density_pct": [66.37, 73.22, 79.82, 87.32, 94.83, 95.64, 97.35],
        },
        "grain": {
            "time_min": [60, 200, 500, 1000],
            "grain_um": [8.97, 16.57, 27.21, 31.77],
        },
    },
    1550: {
        "density": {
            "time_min": [10, 20, 30, 50, 100],
            "relative_density_pct": [69.33, 80.86, 84.40, 94.20, 96.58],
        },
        "grain": {
            "time_min": [30, 60, 100, 200, 500],
            "grain_um": [9.30, 12.08, 15.02, 21.77, 25.49],
        },
    },
    1600: {
        "density": {
            "time_min": [3, 5, 10, 15, 20, 50],
            "relative_density_pct": [68.67, 79.10, 92.87, 95.44, 96.15, 96.70],
        },
        "grain": {
            "time_min": [20, 30, 60, 100, 200, 500, 1000],
            "grain_um": [8.83, 10.85, 13.97, 18.09, 25.47, 30.68, 33.94],
        },
    },
    1650: {
        "density": {
            "time_min": [5, 10, 20, 40],
            "relative_density_pct": [93.42, 96.86, 97.60, 98.25],
        },
    },
}


# ----------------------------------------------------------------------------------------------------------------------
# Initial state (t = 0), see the module docstring
# ----------------------------------------------------------------------------------------------------------------------
INITIAL_DENSITY_G_CM3 = float(np.mean([1.66, 1.67]))       # presintered compacts, 1.66-1.67 g/cm3
THEORETICAL_DENSITY_G_CM3 = 3.58                            # MgO (assumed; not stated in the paper)
INITIAL_RELATIVE_DENSITY = INITIAL_DENSITY_G_CM3 / THEORETICAL_DENSITY_G_CM3
INITIAL_GRAIN_UM = 0.2                                      # calcined powder particle size


# ----------------------------------------------------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------------------------------------------------
def build_cases():
    """One case per hold temperature, in SI units, with the initial state prepended to every series."""
    cases = {}
    for temperature, data in RAW_DATA.items():
        density = data["density"]
        case = {
            "Temperature": temperature,
            "mol% MgO": 100.0,
            "time_rho": np.concatenate(([0.0], np.asarray(density["time_min"], dtype=float) * 60.0)),
            "rho": np.concatenate(([INITIAL_RELATIVE_DENSITY],
                                   np.asarray(density["relative_density_pct"], dtype=float) / 100.0)),
        }
        if "grain" in data:
            grain = data["grain"]
            case["time_grain"] = np.concatenate(([0.0], np.asarray(grain["time_min"], dtype=float) * 60.0))
            grain_um = np.concatenate(([INITIAL_GRAIN_UM], np.asarray(grain["grain_um"], dtype=float)))
            case["grain"] = grain_um * 1.0e-6
        cases[f"case_MgO_{temperature}"] = case
    return cases


# ----------------------------------------------------------------------------------------------------------------------
# Train/test split (temperature interpolation, see the module docstring)
# ----------------------------------------------------------------------------------------------------------------------
CASES_TRAIN = [
    "case_MgO_1450",
    "case_MgO_1550",
    "case_MgO_1650",
]

CASES_TEST = [
    "case_MgO_1500",
    "case_MgO_1600",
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
    print(f"Initial relative density: {INITIAL_RELATIVE_DENSITY:.4f} "
          f"({INITIAL_DENSITY_G_CM3} / {THEORETICAL_DENSITY_G_CM3} g/cm3); initial grain size: {INITIAL_GRAIN_UM} um")
