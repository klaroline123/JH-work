# UTWDBI

Python code for *Temporal weighting and demand rigidity in assessments of socioeconomic drought in the Pearl River Basin*. The five-month example and the model unit tests run without observed data.

## Verify Table S2.1

From the repository root, use Python 3.10 or later with NumPy installed.

```sh
python -m pip install numpy
python -B analysis/UTWDBI_1_0/verify_example.py
python -B analysis/methods/03_tests/test_models.py
```

The first command after installation checks the UTWDBI and J recursions against direct weighted sums and tests the volume and recovery balances. The expected last line starts with `PASS. Five synthetic months`. The only data file is `analysis/UTWDBI_1_0/example.csv`, the synthetic example in Table S2.1. Fields I0 and I1 denote UTWDBI and J.

## Code map

| Location | Purpose |
|---|---|
| `analysis/UTWDBI_1_0/` | Standalone example and model implementation |
| `analysis/methods/02_models/` and `03_tests/` | Temporal weights, recursions, limits and synthetic tests |
| `analysis/methods/05_memory/` | Recovery, lag effects, root isolation and interval classification |
| `analysis/methods/05_results/` | Spells, trend tests, demand contrasts and HAC regression |
| `analysis/methods/06_paper/` | Transition checks, streamflow indices, residual diagnostics and sensitivity analyses |
| `analysis/checks/` | Threshold perturbations, truncation and extreme spell checks |
| `analysis/scenarios/` | Demand baselines, curtailment, volume scaling, offsets and independent checks |
| `figures/` | Ten main and eleven supplementary notebooks with outputs removed. Fig. 1 is an archive helper for an external map. The published map and GIS inputs are not included. |

## Reproducing the case study

The analysis uses NumPy, pandas, SciPy, statsmodels and threadpoolctl. Plotting also uses Jupyter, Matplotlib, Pillow and fontTools. Historical mapping functions may require pyshp, pyproj, Shapely and scikit-image.

```sh
python -m pip install numpy pandas scipy statsmodels threadpoolctl matplotlib jupyterlab pillow fonttools
```

**Data access.** The original gauge streamflow records cannot be redistributed under the authors' licenses. The repository excludes observed flow series, CEInet extracts, administrative allocation files, intermediate datasets and case-study results. See Table S7.1 for providers and access conditions. Summary tables are printed in the Supplementary Information.

Work in a separate private copy when using licensed inputs. The scenario scripts write results beside the scripts. Set the environment variable `UTWDBI_PROJECT` to the root of the authorized project, or run from that root. The two input directories below are relative to that root.

- `JH-R1/UTWDBI重构/01_inputs/data/` contains the prepared monthly master and basin parameters (`monthly_master.csv` and `basin_parameters.csv`). Discharge is in m³/s and annual withdrawal in m³.
- `JHchugao/修改/训练数据2.csv` contains annual sector totals in km³. Use the same basin identifiers and chronological order as the prepared records.

With that environment variable set, run these commands from the root of the private code copy, in order.

```sh
python -B analysis/scenarios/run_rigidity_stress_test.py
python -B analysis/scenarios/run_experiments.py
```

The first script supplies the baseline checks required by the second. The other study drivers retain the internal project layout and may require prior results, audit manifests or archived files. In an authorized project, `analysis/methods/` corresponds to `JH-R1/UTWDBI重构/`, and `analysis/checks/recalculate.py` corresponds to `rev9_1_work/recalculate.py`. The optional `check_results.py` reads a separate local `analysis/results/` directory.

The notebooks expect a working directory inside the prepared project, identified by `rigidity_baseline_check.csv` and `rev9_work/`. Their loading cells identify the additional figure inputs. A local panel-alignment check runs only when available. Keep licensed files, generated outputs and executed notebook copies outside the public repository.

