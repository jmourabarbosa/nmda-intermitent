"""How much input noise does the memory of the fitted models tolerate? The posterior samples of NMDA and STP+D (results/sbi/posterior_MODEL.csv), without
dips, with input noise of each size of NOISE from the end of the cue on: fraction of N_TRIALS trials in which the cued population is still ahead
AFTER ms later (rates in the last 100 ms). Writes results/sbi/noise.csv (one row per sample, one column per noise). Needs an NVIDIA GPU; 1 min.

usage: python scripts/sbi_noise.py
"""
import numpy as np
import pandas as pd

from nmdaint import gpumodel, paths, sbi_model
from nmdaint.fastmodel import ORDER

NOISE = np.linspace(0, 0.6, 25).round(3)
N_TRIALS, AFTER = 200, 1500

if __name__ == '__main__':
    out = []
    for model in ('nmda', 'stpd'):
        d = pd.read_csv(paths.results('sbi', f'posterior_{model}.csv'))
        P, ahead = gpumodel.rows(model, sbi_model.points(model, d)), {}
        for i, s in enumerate(NOISE):
            P[:, ORDER.index('sigma')] = s
            ahead[s] = (gpumodel.rates(model, P, N_TRIALS, 10 + i, AFTER, noisy=True) > 0).mean(1)
        out.append(pd.DataFrame(ahead).assign(model=model, sample=np.arange(len(d))).set_index(['model', 'sample']))
    pd.concat(out).to_csv(paths.results('sbi', 'noise.csv'), float_format='%.3f')
