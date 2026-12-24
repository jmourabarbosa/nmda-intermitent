"""Everything computed from the recordings (about 15 min on 4 cores; sessions are cached in cache/ by joblib.Memory).

results/recordings/
  readout_per_session.csv   On/Off statistics per session, decoded population and random draw (Figs. 2, S2-S4)
  readout_histograms.csv    state-length counts pooled over sessions, per decoded population (model fit)
  state_lengths_per_session.csv  state-length counts of each session, all units (bootstrap of Figs. 3d, S6f)
  per_trial.csv             per-trial Off statistics, cue and stop condition of all trials, all units (Figs. 3a-c, S6)
  precue_acf.csv            autocorrelation of the pre-cue z of each decoded population, random draws averaged (Fig. S1b)
  example_delay_z.npz       delay z of the session closest to the mean decoding strength, with its mixture fit (Fig. S1c)
  procrustes.csv, pca_plane.csv  Procrustes similarity and the PCA plane of an example session (Fig. 4d, e)

usage: python scripts/recordings.py
"""
import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed

from nmdaint import onoff, paths, population, readout, recordings as REC

EXAMPLE_PCA = '221024'
ACF_LAGS = range(31)              # time points (0-300 ms)
LABELS = {kind_k: lab for lab, kind_k in readout.SETS.items()}     # (kind, k) -> the read-out's name of the population


@Memory(paths.CACHE, verbose=0).cache
def run_session(path):
    S = REC.Session(path)
    pre = S.t < 0
    res = dict(name=S.name, rows=[], hists={}, acf={})
    for key, units in S.sets.items():
        conf = S.confidence(units)
        z, st = S.states(conf)
        row, h = S.readout_row(key, conf, z, st)
        res['rows'].append(row)
        res['hists'][key] = h
        lab = LABELS.get((key[0], None if key[0] == 'all' else key[1]))       # None: a size the paper does not use
        if lab:
            res['acf'].setdefault(lab, []).append(readout.autocorrelation(z[:, pre], ACF_LAGS))
        if key[0] == 'all':
            res['z_delay'] = z[:, S.delay].astype(np.float32)
            st_all = st
    res['acf'] = {lab: np.mean(v, 0) for lab, v in res['acf'].items()}      # random draws averaged
    # per trial: correct trials (leave-one-out decoders) and error trials (decoders of all correct trials)
    _, st_err = S.states(S.error_confidence())
    trials = []
    for idx, s, cue, correct in ((S.trial_index, st_all, S.cue, 1), (S.error_index, st_err, S.cue_err, 0)):
        trials.append(pd.DataFrame(dict(session=S.name, trial_index=idx, cue=cue, correct=correct, stop=S.stop[idx],
                                        **onoff.trial_stats(s, S.delay[S.sw]))))
    res['trials'] = pd.concat(trials).sort_values('trial_index')
    # population geometry: states from all units of one half of the units, activity of the other half
    H1, H2 = population.unit_halves(S.n_units)
    _, st = S.states(S.confidence((H1, H1)))
    res['procrustes'], res['pca'] = population.analyse(S.Z[:, S.delay][:, :, H2], S.Z[:, S.t < 0][:, :, H2], S.cue,
                                                       st[:, S.delay[S.sw]], plane=S.name == EXAMPLE_PCA)
    res['cue_ang'] = S.cue_ang
    return res


def main():
    res = sorted(Parallel(n_jobs=4, verbose=5)(delayed(run_session)(f) for f in REC.files()), key=lambda r: r['name'])

    rows = pd.DataFrame([r for s in res for r in s['rows']])
    rows.loc[rows.set == 'all', 'n'] = 0
    rows.to_csv(paths.results('recordings', 'readout_per_session.csv'), index=False)
    counts = {}                                   # state-length counts pooled over sessions and random draws
    for s in res:
        for (kind, k, _), h in s['hists'].items():
            c = counts.setdefault((kind, 0 if kind == 'all' else k), {'on': 0, 'off': 0})
            for st in c:
                c[st] = c[st] + h[st]
    pd.DataFrame([dict(set=kind, n=k, state=st, bin_lo_ms=20 * b, count=int(v[b]))
                  for (kind, k), c in sorted(counts.items()) for st, v in c.items() for b in range(len(v))]).to_csv(
        paths.results('recordings', 'readout_histograms.csv'), index=False)

    pd.DataFrame([dict(session=s['name'], state=st, bin_lo_ms=20 * b, count=int(c)) for s in res
                  for (kind, _, _), h in s['hists'].items() if kind == 'all' for st in ('on', 'off')
                  for b, c in enumerate(h[st])]).to_csv(paths.results('recordings', 'state_lengths_per_session.csv'), index=False)

    trials = pd.concat([s['trials'] for s in res])
    trials['monkey'] = trials.session.map(REC.monkey)
    trials.to_csv(paths.results('recordings', 'per_trial.csv'), index=False)
    pd.DataFrame([dict(session=s['name'], set=lab, lag_ms=10 * k, acf=v[k]) for s in res for lab, v in s['acf'].items()
                  for k in range(len(v))]).to_csv(paths.results('recordings', 'precue_acf.csv'), index=False)
    mu = rows[rows.set == 'all'].set_index('session').mu_on
    ex = min(res, key=lambda s: abs(mu[s['name']] - mu.mean()))
    z = ex['z_delay'].ravel()
    gm = onoff.mixture(z, np.random.default_rng(1))
    np.savez(paths.results('recordings', 'example_delay_z.npz'), session=ex['name'], z=z, mu_on_mean=mu.mean(),
             gmm_weights=gm.weights_, gmm_means=gm.means_.ravel(), gmm_sds=np.sqrt(gm.covariances_.ravel()))

    pd.DataFrame([dict(session=s['name'], **r) for s in res for r in s['procrustes']]).to_csv(
        paths.results('recordings', 'procrustes.csv'), index=False)
    ex = next(s for s in res if s['pca'])
    pd.DataFrame(ex['pca']).assign(session=ex['name'], angle_deg=np.degrees(ex['cue_ang'])).to_csv(
        paths.results('recordings', 'pca_plane.csv'), index=False)


if __name__ == '__main__':
    main()
