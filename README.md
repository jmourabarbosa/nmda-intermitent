# Intermittent rate coding without short-term plasticity can support working memory

Code for the paper: the analysis of the recordings of Panichello et al. (2024), the NMDA rate model (and its
short-term-plasticity variant), and the spiking ring-attractor network.

## Layout

| folder | content |
|---|---|
| `nmdaint/` | **the methods** (no plotting). Read these to check the methodology. |
| `figure_notebooks/` | **one notebook per figure: the analysis behind it**, step by step, with the parameters at the top. Change one and rerun to see what happens. |
| `model_notebooks/` | `rate_model.ipynb`, `spiking_network.ipynb`: example simulations to play with the two models (one to two minutes each) |
| `scripts/` | the few computations too heavy for a notebook; they write `results/` |
| `results/` | outputs of `scripts/` (decoders of the recordings, the tau sweep, the refits at each time constant, spiking-network simulations) |
| `plots/` | drawing only: `draw(...)` of each figure takes the notebook's results (`style.py`: shared style) |
| `tests/` | the On/Off rule on hand-made traces, the parameters, convergence and scores of the simulation-based inference, the synaptic depression, and the GPU code against the CPU code (`pytest tests`) |

### Methods (`nmdaint/`)

| module | what it does |
|---|---|
| `onoff.py` | On/Off states: z score of a trial against its label shuffles, its cluster-mass threshold from the same shuffles, labelling, state statistics, decoding strength (mu_on). Shared by data and rate model; the spiking network uses one pooled threshold. |
| `decoder.py` | decoder of the cued vs the opposite location: ridge classifier with exact leave-one-out (scikit-learn), label shuffles, confidence in the true cue (recordings, spiking network and synthetic neurons) |
| `recordings.py` | the recordings: rates, decoded populations (all, top k, random k units), decoder z and states, error trials |
| `behaviour.py` | Off states and errors: logistic mixed model (lme4, through rpy2), NMDA time constant fitted to the errors |
| `ratemodel.py` | NMDA rate model and STP variant (Brian 2), and the common input with dips of both models |
| `readout.py` | reading the rate model out like the data (trace c dr + eta against 30 noise traces in the place of the shuffles), the data's On/Off statistics (`load_data`), fit loss |
| `fit.py` | fit of the rate model by Bayesian adaptive direct search (PyBADS) |
| `fastmodel.py` | the rate model, its read-out and the fit loss compiled with numba, for the refits of `scripts/refit_tau.py`; optional synaptic depression of the STP model (`tau_d`), for `sbi_model.py` |
| `memory.py` | memory against silence and Off period length: single-dip test, tau_N sweep |
| `sbi_model.py` | the parameters of the rate models (NMDA, STP, STP with depression) for simulation-based inference: limits of the prior, logarithms |
| `mcmc.py` | MCMC of `scripts/sbi_gpu.py`: data vector, likelihood, moves, test of convergence |
| `gpumodel.py` | `fastmodel.evaluate` for many parameter sets at once on the GPU (numba-cuda) |
| `predictions.py` | the monkeys' errors predicted from posterior samples: correlation, slope, R², permutation tests, importance of the parameters |
| `spiking.py` | LIF ring-attractor network (Brian 2) |
| `spiking_readout.py` | reading the network out like the data; On/Off tuning of held-out cells |
| `population.py` | split-half PCA plane (scikit-learn) and Procrustes shape similarity (netrep) of On, Off and pre-cue activity (data and network) |
| `synthetic.py` | validation of the model read-out on synthetic Poisson neurons, also across L2 penalties |

The On/Off statistics have the same names in the data's tables and in the models (`onoff.stats`): `n_on`, `n_off` (states
per trial), `on_mean`, `on_median`, `off_mean`, `off_median` (lengths, ms), `frac_on`, `frac_off` (fractions of the delay).

### Figures

| figure | notebook (`figure_notebooks/`) | runs live (time) | loads from `results/` |
|---|---|---|---|
| 1 | `fig1.ipynb` | rate model, read-out (1 min) | the data's On/Off statistics |
| 2 | `fig2.ipynb` | rate model read out at varying gain (1 min) | the data's On/Off statistics |
| 3 | `fig3.ipynb` | mixed model, tau fit (7 min) | per-trial statistics; tau sweep (optional rerun); refits of both models at each time constant |
| 4 | `fig4.ipynb` | network read-out, tuning, PCA, Procrustes (3 min) | network spike counts; the data's Procrustes and PCA plane |
| S1 | `figS1.ipynb` | read-out and its calibration (1 min) | the data's pre-cue z autocorrelation and one session's delay z |
| S2 | `figS2.ipynb` | synthetic validation of the read-out; synthetic sessions decoded at nine L2 penalties (3 min) | the decoder's accuracy at each penalty |
| S3 | `figS3.ipynb` | rate model, read-out of 7 populations (1 min); optional: data decoder on one session | the data's On/Off statistics |
| S4, S5 | `figS4.ipynb`, `figS5.ipynb` | control without dips, STP model (2-4 min) | the data's On/Off statistics |
| S6 | `figS6.ipynb` | single-dip test (4 min) | per-trial statistics; refits at each time constant |
| SBI | `figSBI.ipynb` | - | posterior of the rate models, its checks and predicted errors (`scripts/sbi_run.py`); per-trial statistics |
| - | `sbi_results.ipynb` | scores and importance of the parameters (2 min) | all tables of `results/sbi/`: converged fits to the recordings, recovery of known time constants; plots in `figures/sbi/` |

## Running

Data: the 25 sessions (`yymmdd.mat`) of Panichello et al. (2024), Dryad doi:10.5061/dryad.kkwh70sct, mirrored at
github.com/jmourabarbosa/panichello. By default they are read from `../panichello/with_errors`
(the files with the stop condition of each trial); set `NMDAINT_DATA` otherwise.

```
pip install -e .                    # Python 3.11-3.13; versions in requirements.txt (netrep is installed from GitHub)
                                    # the mixed model also needs R with lme4 (e.g. apt install r-base-core r-cran-lme4)
jupyter notebook figure_notebooks/  # the figures: about 30 min for all ten

# only to recompute results/ (not needed for the notebooks):
python scripts/recordings.py        # decoders of the recordings, ~15 min on 4 cores (needs the data)
python scripts/off_synchrony.py     # Off states of two halves of the units, ~1 min (needs the data)
python scripts/lambda_cv.py         # decoder accuracy at each L2 penalty, ~1 min on 4 cores (needs the data)
python scripts/tau_sweep.py         # ~30 min on 4 cores, after recordings
python scripts/refit_tau.py         # both models refitted at each time constant, ~12 h on 4 cores, after recordings
python scripts/spiking.py           # network simulations, ~3 h on 4 cores
python scripts/fit.py               # refits of both models, ~2 h on 4 cores (the figures use the published fits)
python scripts/sbi_run.py           # posterior of the rate models by simulation-based inference, ~20 h on 4 cores, after
                                    # recordings; needs pip install -e .[sbi] (emcee, h5py, corner)
# the same until convergence, and the recovery of known time constants, on NVIDIA GPUs: pip install -e .[sbi-gpu]
python scripts/sbi_gpu.py data      # also clean, full, run2, more (recovery); days on one GPU: give each GPU some of the chains
python scripts/sbi_tables.py        # results/sbi/ from the chains, ~1.5 h on 4 cores
python scripts/sbi_noise.py         # tolerance to input noise, 1 min
python scripts/sbi_protocol.py      # measurements that would recover the time constants, 30 min
```

The notebooks only need `results/`, which is committed.
