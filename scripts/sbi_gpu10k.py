"""One run of scripts/sbi_run.py with the trials simulated on the GPU (nmdaint/gpumodel.py) and everything else as there:
its joblib calls are intercepted, the trials of all their parameter sets simulated together, and the original function
called on them. The six runs can go in parallel, one process each; afterwards `sbi_gpu.py MODEL` predicts and writes the tables.

Environment: SBI_TRIALS, SBI_STEPS: N_TEST and N_STEPS of sbi_run.py; SBI_START: directory with the chains of earlier runs, whose
last step, simulated again, is the start (default: the prior, as in sbi_run.py).

usage: python scripts/sbi_gpu.py MODEL [RUN]
"""
import os
import sys

import emcee
import joblib
import numpy as np

import sbi_run
from nmdaint import fastmodel, fastnoise, gpumodel, paths, sbi_model

JOBS, SETS = int(os.environ.get('SBI_JOBS', 6)), 64   # read-out processes; parameter sets simulated together


def moves(model):
    """The moves of sbi_run.py, with the jumps of DEMove also at 1/2, 1/4 and 1/8 of their usual size (2.38 / sqrt(2 parameters)),
    of which more are accepted."""
    g = 2.38 / np.sqrt(2 * len(sbi_model.PRIOR[model]))
    return [(emcee.moves.DEMove(gamma0=g / k), w) for k, w in ((1, 0.15), (2, 0.3), (4, 0.3), (8, 0.15))] + [(emcee.moves.DESnookerMove(), 0.1)]


def read(f, args, trials, n):
    """f(*args) with the trials already simulated, and the decoder noise of fastnoise.py"""
    cpu = fastmodel.sim, fastmodel.noise
    fastmodel.sim, fastmodel.noise = lambda *a: trials, fastnoise.noise
    sbi_run.N_TEST = n                               # also in the read-out processes
    try:
        return f(*args)
    finally:
        fastmodel.sim, fastmodel.noise = cpu


def parallel(_):
    def run(calls):
        calls, out = [(f, a) for f, a, _ in calls], []
        for b in range(0, len(calls), SETS):
            part = calls[b:b + SETS]                 # arguments: model, parameters (vector or values), seed, ...
            P = [sbi_model.params(a[0], a[1] if isinstance(a[1], dict) else sbi_model.values(a[0], a[1])) for _, a in part]
            sims = gpumodel.trials(part[0][1][0], P, sbi_run.N_TEST, int(part[0][1][2]))
            out += joblib.Parallel(JOBS)(joblib.delayed(read)(*c, s, sbi_run.N_TEST) for c, s in zip(part, sims))
        return out
    return run


def start(model, run, folder):
    """First step of a new chain: the last one of the chain in folder, with its likelihoods simulated again."""
    backend = emcee.backends.HDFBackend(paths.cache('sbi', f'{model}_{run}.h5'))
    if backend.initialized and backend.iteration:
        return
    x = emcee.backends.HDFBackend(os.path.join(folder, f'{model}_{run}.h5'), read_only=True).get_chain()[-1]
    rng = np.random.default_rng((run, 10**6))
    L = np.array(parallel(-1)([joblib.delayed(sbi_run.log_likelihood)(model, q, rng.integers(2**31)) for q in x]))
    backend.reset(*x.shape)
    backend.grow(1, None)
    backend.save_step(emcee.State(x, log_prob=L, random_state=np.random.RandomState(run).get_state()), np.zeros(len(x), bool))


if __name__ == '__main__':
    sbi_run.Parallel = parallel
    sbi_run.N_TEST, sbi_run.N_STEPS = (int(os.environ.get(k, v)) for k, v in (('SBI_TRIALS', sbi_run.N_TEST), ('SBI_STEPS', sbi_run.N_STEPS)))
    if len(sys.argv) > 2:
        sbi_run.MOVES = moves(sys.argv[1])
        if 'SBI_START' in os.environ:
            start(sys.argv[1], int(sys.argv[2]), os.environ['SBI_START'])
        sbi_run.infer(sys.argv[1], int(sys.argv[2]))
    else:                                            # the main part of sbi_run.py; the finished chains are read from cache/sbi/
        src = open(sbi_run.__file__).read().split("if __name__ == '__main__':")[1]
        exec('if True:' + src, vars(sbi_run))
