#!/bin/bash
# STP with depression: finishes the simulations, calibration and error predictions from the saved files. Safe to restart.
# Run from the root of the repo:  bash sbi_extra/run_depression.sh   (all cores; SBI_JOBS=n for fewer)
export PYTHONPATH=$PWD OMP_NUM_THREADS=1
mkdir -p logs
for k in fit more errors; do
  python -W ignore sbi_group.py $k stpd wide >> logs/stpd_$k.log 2>&1 || { echo "$k failed, see logs/stpd_$k.log"; exit 1; }
  echo "$k done $(date -u +%T)"
done
python -W ignore sbi_plots.py more
python -W ignore sbi_extra/depression_posterior.py
python -W ignore sbi_extra/compare_errors.py
python -W ignore sbi_extra/three_models.py
