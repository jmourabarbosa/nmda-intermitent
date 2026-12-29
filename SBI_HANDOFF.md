# SBI of the rate models: where it stands and how to continue

Question: which time constants of the NMDA and STP rate models are compatible with the On/Off states, and do those fits predict
the errors? Errors are never used in the fits; only each session's baseline accuracy is set by behaviour.
Branch: `sbi-rate-models`. The paper, the figures and `nmdaint/` are unchanged.

## Start

    git clone -b sbi-rate-models https://github.com/jmourabarbosa/nmda-intermitent && cd nmda-intermitent
    python3.13 -m venv .venv && . .venv/bin/activate
    pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements-sbi.txt
    bash sbi_extra/run_depression.sh        # finishes the depression model, all cores (SBI_JOBS=n for fewer)

Every step saves as it goes and restarts from the saved files. The files needed are in `cache/sbi/` (added with `git add -f`,
because `cache/` is ignored: new files there need `-f` too).

## Files

| | |
|---|---|
| `sbi_group.py` | the inference: `fit`, `more` (simulated and reweighted samples, calibration), `errors`; `nmda`, `stp wide`, `stpd wide` |
| `sbi_model.py`, `sbi_depression.py` | simulator and prior; STP with depression (`stpd`: tau_d 2-1000 ms, U 0.02-0.8, both free) |
| `sbi_plots.py more` | errors predicted by each model, `cache/sbi/errors_more.png` |
| `sbi_extra/` | posteriors of the time constants, comparison of the error predictions, run script |
| `cache/sbi/group*` | rounds of the search (`group`), reweighted batches (`groupmore`), predictions for the errors (`groupheld`) |
| `sbi_run.py`, `sbi_noise.py` | first, per-session version. Its posteriors were wrong (retracted): do not use |

NMDA uses I_0 1.1-1.8; both STP models use `wide`, I_0 0.5-1.8. Session 240221 is left out of the error predictions of all models: its
decoding strength is below what the read-out can reach.

## Finished: NMDA and STP with facilitation only (10,000 simulated samples each)

| | NMDA | STP |
|---|---|---|
| time constant, median (95%) | 137 ms (97-222) | 958 ms (370-2825) |
| effective samples | 237 | 151 |
| misfit of the samples, median (95%) | 1.25 (0.92-2.11) | 1.22 (0.83-1.93) |
| calibration: truth inside 95% / 50% interval | 88% / 38% | 98% / 58% |
| R2 of the average error prediction (95%) | 0.33 (0.19-0.44) | -0.06 (-0.23-0.10) |
| R2 of single samples, median | 0.07 | -0.65 |
| samples in which errors rise with Off length (> 1 point) | 98% | 22% |

The On/Off states do not separate the two models. NMDA predicts the rise of the errors more naturally, but not its size; on the
likelihood of the errors the two are tied (log Bayes factor -0.9, 95% -3.9 to 2.4). NMDA's intervals are somewhat too narrow
(calibration 88%).

## Unfinished: STP with depression, U free

- `fit`: done (10 rounds, 18,000 sets).
- `more`: batches 1 and 2 done; batch 3 stopped at 3,500 of 5,000. Calibration and `errors` not run: no error predictions yet.
- From batches 1 and 2, only 51 effective samples, so rough: tau_f 1029 ms (567-2976), tau_d 19 ms (2-314), U 0.21 (0.04-0.50);
  P(tau_f < 500 ms) = 0.006, P(tau_d > 100 ms) = 0.09.
- **Main problem: low efficiency.** Batches 1 and 2 gave about 20 and 32 effective samples of 5,000, batch 3 only 10 of 3,500, with single
  sets carrying up to 19% of the weight of a batch. More of the same simulations help slowly. Better first: a wider proposal built from
  the weighted samples so far (e.g. a mixture around them plus a broad part), then large batches from it. Not tried yet. Check the
  effective samples after the first 1,000-2,000 simulations before scaling up.
- Speed: about 5,000 simulated samples per hour on 4 cores.
- With 10 parameters against 8, a better On/Off fit alone means little. What to look at: is tau_d constrained away from its
  lower limit, and are the errors predicted better than without depression?

Checks passed: without the use of resources the depression model equals the existing STP simulator trial by trial.

## Rules of the work

As little custom code as possible; no push to `main`; no numbers typed into code that can be calculated; plots with 95% intervals and
models side by side; failed checks are reported plainly (a tight posterior that fails calibration is not a result); results are shown
before anything in the paper, figures or existing code changes.
