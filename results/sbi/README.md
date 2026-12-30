# MCMC runs of the rate models (scripts/sbi_run.py), 29-30 December 2026

Run with `scripts/sbi_gpu10k.py`: the trials simulated on the GPU (`nmdaint/gpumodel.py`) and the decoder's noise drawn with numpy's Generator
(`nmdaint/fastnoise.py`), everything else as in `scripts/sbi_run.py`. Settings: `SBI_TRIALS=10000`, `SBI_STEPS=5000`, 2 runs of 24 walkers per model.

- `chain_MODEL.csv`, `posterior_MODEL.csv`: the tables of `scripts/sbi_run.py` (every 20th step; 500 samples with their predictions).
- `chains/MODEL_RUN_10000trials.npz`: every step. `x` (steps x walkers x parameters, logarithms where `log` is true, in the order of `names`) and `log_prob`.
  The first half of the steps is discarded.
- `chains/MODEL_RUN_2112trials_start.npz`: the shorter runs with 2,112 trials whose last step was the start of the runs above.

From about step 170-260 on, the jumps of emcee's `DEMove` also had 1/2, 1/4 and 1/8 of their usual size (`moves` in `scripts/sbi_gpu10k.py`): with the
moves of `scripts/sbi_run.py`, 2-6% were accepted, and 7-23% afterwards.

After 5,000 steps the fit of `stpd` was still improving: its chains are being continued.
