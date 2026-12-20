# Known issues

Sources of the original code: `jmourabarbosa/gamma_bursts-` (branches `paper-model`, `paper-model-mongillo`,
`claude/gallant-volta-bkjojq`, `claude/intermittent-rate-coding-paper-ced984`, `session-archive`) and
`jmourabarbosa/panichello` (`analysis-replication`).

## A. Statements of the paper that this repository cannot reproduce

A1. **The pre-cue z SD of 1.06 per decoded population** (Methods, read-out) is not stored by `scripts/recordings.py`
   (only the autocorrelation is). Recomputed at lambda = 10,000: 1.060-1.064 for the seven populations; not
   recomputed at lambda = 1,000.
A2. **"With depression, On states were too short (112 vs 172 ms in the data)"** (Methods, STP model): 172 ms is the
   data's mean On length; 112 ms comes from the STP model with depression, which is not in this repository.

## B. Checks of the refactored code against the original outputs

| step | compared with | result |
|---|---|---|
| read-out table, 25 sessions x 61 decoded populations | `paper_model/data/readout_per_session_data_lam10000.csv` | identical (mu_on to 4e-15) |
| state-length histograms | `readout_histograms_data_lam10000.csv` | identical |
| rate model, NMDA and STP | `paper_model/model.py`, `model_ours_stp.py` | bit-identical traces |
| single-dip test, both models | `single_dip_readout_trials.npz` | identical |
| Procrustes and PCA plane, recordings | `procrustes_paper_handoff/`, `paper/scripts/data/pca/` | identical (PCA plane 4e-8: float64 instead of float32) |
| spiking network, 12 sessions (the original numba code) | `spiking/results/pca_onoff/counts_s*.npz`, `sessions_dips.json` | identical spikes and statistics |
| On/Off tuning, Procrustes and PCA plane, network | `tuning_on_off.npz`, `figures/spiking/*.csv` | identical |
| synthetic validation, 24 sessions | `readout_suppl_handoff/data/synthetic_sessions.csv` | identical |

The checks above used the original decoder penalty, lambda = 10,000, and the original custom code. Four parts were
then moved to published libraries, each checked against the code it replaced (the decoder was kept and tested):

| part | library | result |
|---|---|---|
| mixed model of errors | GPBoost | weights within 0.001, likelihood-ratio p values equal to two significant figures (GPBoost reaches a slightly higher likelihood); session weights differ by up to 0.06 where a slope variance is near zero |
| shape similarity, PCA plane | netrep, scikit-learn, scipy | similarities identical to 1e-7 in all 25 sessions; the axes of the PCA plane may flip sign |
| spiking network | Brian 2, exponential Euler | other random numbers, so other spikes; baseline rates 0.59 Hz (E) and 4.39 Hz (I) against 0.56 and 4.37, memory held in 94% of long trials in both, Fig. 4 statistics within the variation between sessions |
| fit of the rate model | PyBADS, noisy objective | new parameters; loss on 10 new simulation seeds 9.3 +- 0.6 (NMDA) and 10.2 +- 0.5 (STP), against 9.1 +- 0.6 and 10.1 +- 0.5 for the CMA-ES fits |
| decoder | kept (batched Newton, approximate leave-one-out) | `tests/test_decoder.py`: same weights as scikit-learn's `LogisticRegression`, leave-one-out logits within 1e-4 of exact refits |

Analyses that differ from the original on purpose:
the decoder penalty is lambda = 1,000, the rate model is read out with the recordings' rule (z of each trial
against 30 noise traces in the place of its label shuffles and the trial's own On threshold, where the original
pooled the shuffles of all trials; STP refitted, NMDA kept), the spiking network keeps the original pooled rule, the spiking network is decoded with the recordings' decoder instead of its
quadratic approximation (which is no longer close to the full fit at this penalty), the share rho of the read-out noise is measured for each decoded
population (the original used the 20-unit values for the 5- and 50-unit populations), the mixed model of errors
(Fig. 3b) has other predictors, the tau sweep uses the gain of the
other figures (at lambda = 10,000: 0.0512 instead of its own calibration, 0.0487; tau_N 125 instead of 123 ms), stops at 750 ms (the
model does not load the memory with slower traces) and its bootstrap resamples sessions within each monkey
(10,000 resamples), Fig. 2 plots the
statistics against decoding strength, and the errors of Fig. 3b-d are wrong-target responses only (829 of the 2,278
unrewarded trials; the files with the stop condition of each trial show that 1,261 were fixation breaks, 175 target
breaks and 13 stopped by the experimenter). With these errors tau_N is 146 ms (133-186), and ending
Off predicts errors only weakly once total Off time is in the model (beta 0.11 instead of 0.24 without it).

## C. Stated in the Methods instead of fixed

The gain calibration leaves the model's decoding strength 1-5% below the
data's (`readout.gain_curve`: running maximum over 10 gains), and the fit loss varies between simulation seeds
(NMDA 3.3 +- 0.4, STP 4.7 +- 0.3 on all neurons; 37 +- 2 and 51 +- 2 summed over the populations; mean +- SD
of 10 seeds).
