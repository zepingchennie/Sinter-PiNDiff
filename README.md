# Sinter-PiNDiff

Code, data and trained models for the article

> Z. Chen, A. Aprahamian, K. V. Manukyan, T. Luo, *Retrainable physics-integrated neural differentiable modeling of
> sintering across material systems* (under review; the full reference will be added on publication).

Sinter-PiNDiff predicts the evolution of relative density ρ and grain size G during isothermal sintering. Two small
neural networks learn the densification coefficient D and the grain-growth coefficient k inside coupled rate
equations,

$$
\frac{d\rho}{dt} = \frac{C_0\,\psi(\rho)\,D_\mathrm{nn}(T, \rho, x)}{G^3 R T}, \qquad
\frac{dG}{dt} = \frac{k_\mathrm{nn}(T, \rho, x)}{G^2}, \qquad
\psi(\rho) = \tanh\!\left(\frac{1-\rho}{0.05}\right),
$$

where T is the hold temperature, x the dopant content, C₀ the molar volume and ψ a density-saturation factor. The
equations are integrated with explicit Euler steps on a graded time grid, and the networks are trained end to end
through the whole rollout against sparse measurements. A five-member deep ensemble gives the spread between models.
The same structure is retrained independently for three published data sets: MgO (Gupta 1971), Al-doped ZnO
(Han et al. 2001) and CaO-doped ThO₂ (Laha and Das 1971). The baselines are a multilayer perceptron, a residual
network and a classical Arrhenius fit of the same rate equations.

![Overview of Sinter-PiNDiff](paper_plot/sinter_pindiff_overview.png)

*Overview of Sinter-PiNDiff. For each material system (MgO, Al-doped ZnO, CaO-doped ThO₂), the processing conditions
and the current state enter the model, where neural networks learn the densification and grain-growth kinetics and
the sintering rate equations advance density and grain size, giving the time evolution of ρ(t) and G(t) with
ensemble uncertainty bands.*

![Architecture of Sinter-PiNDiff](paper_plot/sinter_pindiff_architecture.png)

*Architecture of Sinter-PiNDiff (Fig. 2 of the article). (a) Density and grain size are advanced step by step by
recurrent cells that share the network parameters; gradients propagate through the whole rollout. (b) In each cell,
two neural networks map the temperature, density and dopant content to the coefficients k and D, which set the
grain-growth and densification rates of an explicit Euler step.*

![Model comparison for 0.60 mol% Al-doped ZnO at 1200 °C](paper_plot/model_comparison_Al_ZnO.png)

*Predictions for 0.60 mol% Al-doped ZnO at 1200 °C, a composition withheld from training (Fig. 10 of the article).
Circles are test measurements, curves the five-member ensemble means and bands ±3 ensemble standard deviations; E and
E<sub>end</sub> are the trajectory and end-of-hold errors at this condition. Table 4 of the article
([`paper_plot/pindiff_baseline_comparison_table.png`](paper_plot/pindiff_baseline_comparison_table.png)) compares all
models over all test conditions of the three materials.*

## Installation

```bash
conda env create -f environment.yml
conda activate jax_sinter
```

The environment runs on the CPU, which is enough to reproduce the figures and tables. For training on an NVIDIA GPU
(Linux, CUDA 12), also run `pip install "jax-cuda12-plugin[with-cuda]==0.10.1"` in the environment.

## Trained models

The 83 trained runs used in the article are **not among the repository files**. They are in
**release [v1.0](https://github.com/zepingchennie/Sinter-PiNDiff/releases/tag/v1.0)** as the file
`trained_models.zip` (201 MB). To get it, open the release (**Releases** in the right sidebar of the repository page)
and download `trained_models.zip` under **Assets**, or use the `curl` command below. Unpacked in the repository root,
it creates the folder `trained_models/`, which the analysis reads.

## Reproducing the manuscript figures and tables

No training is needed. Download `trained_models.zip` from release v1.0 into the repository root, unpack it there and
run the analysis:

```bash
curl -LO https://github.com/zepingchennie/Sinter-PiNDiff/releases/download/v1.0/trained_models.zip
python -m zipfile -e trained_models.zip .
bash scripts/make_figures_and_tables.sh
```

The analysis takes about half a minute on a CPU. It writes the figures and tables to `paper_plot/` and prints the
numbers quoted in the text. With these runs and the package versions of `environment.yml`, the files in `paper_plot/`
are reproduced byte for byte.
[`scripts/README.md`](scripts/README.md) lists which script makes which figure or table.

To retrain all 83 runs (several hours on one GPU; list the GPU ids to use), then rebuild the figures from them:

```bash
bash scripts/train_all.sh 0 1 2 3
SINTER_RUNS=output bash scripts/make_figures_and_tables.sh
```

## Training and testing a single model

Run the entry scripts from the repository root:

| Script | Model |
|---|---|
| `main.py` | Sinter-PiNDiff; with `--set learn_Para=True --set learn_ND_rho=False --set learn_Nk_g=False` the classical Arrhenius fit |
| `main_mlp.py` | MLP baseline: (t, T, x, ρ₀, G₀) → (ρ, G) |
| `main_resnet.py` | ResNet baseline: a residual network predicts dρ/dt and dG/dt from (T, x, ρ, G) |

Settings are read from `input/case_setup.yaml` and the per-material file `input/case_setup_<material>.yaml`
(`<material>` = `Gupta` for MgO, `Han` for Al-doped ZnO, `Laha` for CaO-doped ThO₂); `--set KEY=VALUE` overrides any
of them. The defaults are the settings of the article's Sinter-PiNDiff, MLP and ResNet runs. For example, to train
Sinter-PiNDiff on Al-doped ZnO and then evaluate it on all training and test conditions:

```bash
python main.py --set ExpData_name=Han --set outFile_name=my_run
python main.py --set ExpData_name=Han --set outFile_name=my_run \
    --set train_model=False --set epochstart=1000 --set pkl_name=case_comb_AlZnO
```

Results are written to `output/output_<Model>_<outFile_name>/`: checkpoints `Model_epoch<N>.hdf5`, training losses
and, in test mode, the rollout `Datamt_test_epoch<N>_pytree.hdf5` of every condition, plus diagnostic plots. All
`.hdf5` files are Python pickles. The settings of every run in the article are given in the scripts in `scripts/`.

## Data

The density and grain-size measurements were digitized from the figures of the original articles:

- MgO: T. K. Gupta, *J. Mater. Sci.* 6 (1971) 25–32, <https://doi.org/10.1007/BF00550287>
- Al-doped ZnO: J. Han, P. Q. Mantas, A. M. R. Senos, *J. Mater. Res.* 16 (2001) 459–468,
  <https://doi.org/10.1557/JMR.2001.0069>
- CaO-doped ThO₂: S. N. Laha, A. R. Das, *J. Nucl. Mater.* 39 (1971) 285–291,
  <https://doi.org/10.1016/0022-3115(71)90147-4>

`input/Gupta_data.py`, `input/han_data.py` and `input/laha_data.py` hold the digitized values, the initial density and
grain size of each condition, and the split into training and test conditions. Running them writes the pickles in
`input/Exp_data_*/` (included).

## Repository layout

| Path | Content |
|---|---|
| `main.py`, `main_mlp.py`, `main_resnet.py` | entry scripts (train or test one model) |
| `solver/` | rate equations, closure networks, baselines, loss and training |
| `utils/` | settings parser, time grid, diagnostic plots |
| `input/` | digitized data, data scripts and settings (YAML) |
| `scripts/` | run scripts for all trained runs of the article, and the figure/table script |
| `analysis/` | the scripts behind every figure and table of the article |
| `trained_models/` | the 83 trained runs of the article; not in the repository: download `trained_models.zip` from release v1.0 and unpack it in the repository root (see `trained_models/README.md` inside) |
| `paper_plot/` | the figures and tables as generated by `analysis/`, and the architecture schematic |

## License

MIT; see [LICENSE](LICENSE).
