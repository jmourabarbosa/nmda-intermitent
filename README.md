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
| `results/` | outputs of `scripts/` (decoders of the recordings, the tau sweep, spiking-network simulations) |
| `plots/` | drawing only: `draw(...)` of each figure takes the notebook's results (`style.py`: shared style) |
| `tests/` | the decoder against scikit-learn and exact leave-one-out; the On/Off rule on hand-made traces (`pytest tests`) |

### Methods (`nmdaint/`)

| module | what it does |
|---|---|
| `onoff.py` | On/Off states: z score of a trial against its label shuffles, its cluster-mass threshold from the same shuffles, labelling, state statistics, decoding strength (mu_on). Shared by data and rate model; the spiking network uses one pooled threshold. |
| `decoder.py` | decoder of the cued vs the opposite location: L2 logistic regression with approximate leave-one-out, label shuffles, confidence in the true cue (recordings, spiking network and synthetic neurons) |
| `recordings.py` | the recordings: rates, decoded populations (all, top k, random k units), decoder z and states, error trials |
| `behaviour.py` | Off states and errors: logistic mixed model (GPBoost), NMDA time constant fitted to performance |
| `ratemodel.py` | NMDA rate model and STP variant |
| `readout.py` | reading the rate model out like the data (trace c dr + eta against 30 noise traces in the place of the shuffles), the data's On/Off statistics (`load_data`), fit loss |
| `fit.py` | fit of the rate model by Bayesian adaptive direct search (PyBADS) |
| `memory.py` | memory against time Off: single-dip test, tau_N sweep and its tables |
| `spiking.py` | LIF ring-attractor network (Brian 2) |
| `spiking_readout.py` | reading the network out like the data; On/Off tuning of held-out cells |
| `population.py` | split-half PCA plane (scikit-learn) and Procrustes shape similarity (netrep) of On, Off and pre-cue activity (data and network) |
| `synthetic.py` | validation of the model read-out on synthetic Poisson neurons, also across L2 penalties |

The On/Off statistics have the same names in the data's tables and in the models (`onoff.stats`): `n_on`, `n_off` (states
per trial), `on_mean`, `on_median`, `off_mean`, `off_median` (lengths, ms), `frac_on`, `frac_off` (fractions of the delay).

### Figures

| figure | notebook (`figure_notebooks/`) | runs live (time) | loads from `results/` |
|---|---|---|---|
| 1 | `fig1.ipynb` | rate model, read-out (40 s) | the data's On/Off statistics |
| 2 | `fig2.ipynb` | rate model read out at varying gain (2 min) | the data's On/Off statistics |
| 3 | `fig3.ipynb` | single-dip test, mixed model, tau fit (2 min) | per-trial statistics; tau sweep (optional rerun) |
| 4 | `fig4.ipynb` | network read-out, tuning, PCA, Procrustes (20 min) | network spike counts; the data's Procrustes and PCA plane |
| S1 | `figS1.ipynb` | read-out and its calibration (1 min) | the data's pre-cue z autocorrelation and one session's delay z |
| S2 | `figS2.ipynb` | synthetic validation of the read-out; synthetic sessions decoded at nine L2 penalties (15 min) | the decoder's accuracy at each penalty |
| S3 | `figS3.ipynb` | rate model, read-out of 7 populations (30 s); optional: data decoder on one session | the data's On/Off statistics |
| S4, S5 | `figS4.ipynb`, `figS5.ipynb` | control without dips, STP model (1-3 min) | the data's On/Off statistics |
| S6 | `figS6.ipynb` | mixed model and tau fit with the longest Off period (1 min) | per-trial statistics; tau sweep |

## Running

Data: the 25 sessions (`yymmdd.mat`) of Panichello et al. (2024), Dryad doi:10.5061/dryad.kkwh70sct, mirrored at
github.com/jmourabarbosa/panichello. By default they are read from `../panichello/with_errors`
(the files with the stop condition of each trial); set `NMDAINT_DATA` otherwise.

```
pip install -e .                    # Python 3.11-3.13; versions in requirements.txt (netrep is installed from GitHub)
jupyter notebook figure_notebooks/  # the figures: about 30 min for all ten

# only to recompute results/ (not needed for the notebooks):
python scripts/recordings.py        # decoders of the recordings, ~1.5-4 h on 4 cores (needs the data)
python scripts/off_synchrony.py     # Off states of two halves of the units, ~6 min (needs the data)
python scripts/lambda_cv.py         # decoder accuracy at each L2 penalty, ~2 min on 4 cores (needs the data)
python scripts/tau_sweep.py         # ~20 min, after recordings
python scripts/spiking.py           # network simulations, ~3 h on 4 cores
python scripts/fit.py               # refits of both models, ~2 h on 4 cores (the figures use the published fits)
```

The notebooks only need `results/`, which is committed. `BUGS.md` lists the paper statements the repository cannot reproduce
and the checks against the original code and against the libraries now used.
