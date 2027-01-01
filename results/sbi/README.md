# MCMC of the rate models, December 2026

Plots: `figure_notebooks/sbi_results.ipynb`. Models: `nmda`, `stp`, `stpd` (STP with depression).

| table | content | script |
|---|---|---|
| `chain_MODEL.csv` | fits to the recordings: every 100th step of the 24 walkers of both runs, and the log-likelihood; the second half of each run is kept | `sbi_tables.py chains` |
| `posterior_MODEL.csv` | 500 samples of the second halves, simulated again with 10,000 trials: On/Off misfit, memory held, log-likelihood gain of the errors, P(correct) per bin of the longest Off period | `sbi_tables.py predictions` |
| `convergence.csv` | test of convergence of every chain (`mcmc.convergence`); for the recordings also after fewer steps | `sbi_tables.py` |
| `recovery_truth.csv` | the known parameters of the recovery (`more`: 0 for `clean`, `full` and `run2`, 1 for `more`) and the data made from them: `x_` without, `data_` with the added differences | `sbi_gpu.py` |
| `recovery.csv` | true value and posterior percentiles of every parameter in every recovery fit | `sbi_tables.py recovery` |
| `recovery_posterior.csv` | 200 posterior samples of every recovery fit | `sbi_tables.py recovery` |
| `noise.csv` | trials with the cued population ahead without dips, per posterior sample and size of the input noise | `sbi_noise.py` |
| `protocol.csv` | share of log tau explained by different measurements | `sbi_protocol.py` |

Sets of fits: `data` (recordings), `clean`, `full`, `run2`, `more` (recovery; see `scripts/sbi_gpu.py`).

How the runs were made (on Tesla A100 and T4 GPUs; the scripts simplify the code of these runs, with the same results on the same random numbers):
- The fits to the recordings started from shorter chains with 2,112 trials per simulation, not from the prior.
- All 6 fits to the recordings converged, and 107 of the 120 recovery fits. The other 13, all STP or STP+D, stopped at 200,000 steps.
- `posterior_MODEL.csv`: the trials were simulated on the GPU; `sbi_tables.py` does it on the CPU, so a new run gives the same samples with other simulation noise.
- The recovery was started in parts on several GPUs, so a new `recovery_truth.csv` would have other random numbers.
- The full chains (30 GB) are not in the repository.
