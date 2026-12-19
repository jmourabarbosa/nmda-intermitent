"""Population geometry of delay activity in On and Off states, for the recordings and the spiking network alike.

Units are split at random into two halves (seed 1): On/Off states are labelled from all units of the first half;
everything below uses the activity of the other half (z-scored rates, 100 ms windows every 10 ms). Trials are
split into two halves stratified by cue (seed 0).

project: cross-validated PCA of the 8 cue-condition means of delay activity (500-1,400 ms): axes from one trial
half, projection of the other, and vice versa, the second half's axes aligned to the first's by an orthogonal
Procrustes rotation on the condition means (scipy.linalg.orthogonal_procrustes); then each cue's mean position over
its trials' On, and Off, points.

shape_similarity: Procrustes similarity (cos^2 of the angular Procrustes distance of Williams et al. 2021, netrep's
LinearMetric with alpha = 1; equal to 1 - disparity: translation, rotation and uniform scaling allowed) between
the ring of cue means of one trial half and the per-cue centroids of the other half's trial vectors during On, Off
and before the cue (mean activity over those time points), in all held-out units ('full') and in the 7 PCs of the
cue means ('pcs'), averaged over the two halves; chance from 50 shuffles of the cue labels within each half.
Normalised similarity = 1 - disparity / shuffle disparity (0 = chance, 1 = identical shape).

off_synchrony: do the decoders of the two unit halves go Off together? Fraction of the delay time points at which
one half is Off where the other half is Off too, against the same with the other half's states taken from another
trial with the same cue.
"""
import numpy as np
from netrep.metrics import LinearMetric
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA

PERIODS = ('on', 'off', 'pre')


def unit_halves(n_units):
    """Labelling units (half 1) and analysed units (half 2)."""
    pu = np.random.default_rng(1).permutation(n_units)
    return np.sort(pu[:n_units // 2]), np.sort(pu[n_units // 2:])


def off_synchrony(st1, st2, cue, rng, n_perm=100):
    """P(the other half Off | one half Off) over the time points of st1, st2 (trials x times, states of the two
    unit halves), averaged over the two directions: in the same trial, and with the other half's states taken from
    another trial with the same cue (n_perm permutations of the trials within each cue, averaged)."""
    a, b = st1 == -1, st2 == -1
    both = lambda x, y: ((x & y).sum() / x.sum() + (x & y).sum() / y.sum()) / 2
    other = []
    for _ in range(n_perm):
        perm = np.arange(len(cue))
        for c in np.unique(cue):
            idx = np.flatnonzero(cue == c)
            perm[idx] = np.roll(rng.permutation(idx), 1) if len(idx) > 1 else idx
        other.append(both(a, b[perm]))
    return float(both(a, b)), float(np.mean(other))


def trial_halves(cue, rng):
    """Two halves of the trials, stratified by cue."""
    half = np.zeros(len(cue), int)
    for c in range(8):
        idx = rng.permutation(np.flatnonzero(cue == c))
        half[idx[len(idx) // 2:]] = 1
    return half


def cue_means(Zd, cue, trials):
    """Mean delay activity of each cue over the given trials (8, units)."""
    return np.stack([Zd[trials & (cue == c)].mean((0, 1)) for c in range(8)])


def project(Zd, cue, half):
    """Zd: delay activity (trials, times, units). Returns per-trial projections (trials, times, 2) on the first two
    PCs of the cue means of the other trial half, aligned across halves, and the aligned cue means (2, 8, 2)."""
    proj = np.zeros(Zd.shape[:2] + (2,))
    cms = []
    for h in (0, 1):
        C = cue_means(Zd, cue, half != h)
        pca = PCA(2).fit(C)
        cm, P = pca.transform(C), (Zd[half == h] - pca.mean_) @ pca.components_.T
        if h == 1:
            R = orthogonal_procrustes(cm, cms[0])[0]
            cm, P = cm @ R, P @ R
        cms.append(cm)
        proj[half == h] = P
    return proj, np.stack(cms)


def ring_and_centroids(proj, cms, cue, state):
    """For each cue: the ring position (mean of the two halves' cue means), the mean position of its trials over
    their On points and over their Off points, and the number of trials with On / Off points."""
    rows = []
    for c in range(8):
        row = dict(cue=c, ring_pc1=cms.mean(0)[c, 0], ring_pc2=cms.mean(0)[c, 1])
        for nm, v in (('on', 1), ('off', -1)):
            pts = [proj[i][state[i] == v].mean(0) for i in np.flatnonzero(cue == c) if (state[i] == v).any()]
            m = np.mean(pts, 0) if pts else (np.nan, np.nan)
            row.update({f'{nm}_pc1': m[0], f'{nm}_pc2': m[1], f'n_{nm}': len(pts)})
        rows.append(row)
    return rows


def trial_vectors(Zd, Zpre, state):
    """Per-trial mean activity over On points, Off points and pre-cue points (NaN for a trial without any)."""
    out = {'pre': Zpre.mean(1)}
    for p, v in (('on', 1), ('off', -1)):
        m = state == v
        n = m.sum(1)
        x = np.einsum('tk,tku->tu', m.astype(float), Zd) / np.maximum(n, 1)[:, None]
        x[n == 0] = np.nan
        out[p] = x
    return out


def shape_similarity(Zd, Zpre, cue, state, half, k=7, n_shuf=50):
    """{space: {period: (similarity, shuffle mean, trials, shuffle 95th percentile)}} for space 'full' and 'pcs'
    (k PCs of the cue means)."""
    rng = np.random.default_rng(0)
    V = trial_vectors(Zd, Zpre, state)
    ref = {}
    for h in (0, 1):
        C = cue_means(Zd, cue, half != h)
        ref[h] = C, PCA(k).fit(C)
    metric = LinearMetric(alpha=1.0, center_columns=True, score_method='angular')

    def sim(P, cu, hf, space):
        v = []
        for h in (0, 1):
            C, pca = ref[h]
            m = hf == h
            cen = np.array([P[m & (cu == c)].mean(0) if (m & (cu == c)).any() else np.full(P.shape[1], np.nan)
                            for c in range(8)])
            ok = ~np.isnan(cen).any(1)
            if ok.sum() >= 4:
                A, B = (C[ok], cen[ok]) if space == 'full' else (pca.transform(C[ok]), pca.transform(cen[ok]))
                v.append(np.cos(metric.fit(A, B).score(A, B)) ** 2)
        return np.mean(v) if v else np.nan

    res = {'full': {}, 'pcs': {}}
    for p in PERIODS:
        ok = ~np.isnan(V[p]).any(1)
        P, cu, hf = V[p][ok], cue[ok], half[ok]
        for space in res:
            sh = []
            for _ in range(n_shuf):
                c2 = cu.copy()
                for hh in (0, 1):
                    c2[hf == hh] = rng.permutation(c2[hf == hh])
                sh.append(sim(P, c2, hf, space))
            res[space][p] = (float(sim(P, cu, hf, space)), float(np.nanmean(sh)), int(ok.sum()), float(np.nanpercentile(sh, 95)))
    return res


def analyse(Zd, Zpre, cue, state, plane=False):
    """Procrustes table (one row per space and period) and, if asked, the PCA plane of one session. Zd, Zpre: delay
    and pre-cue activity of the analysed units (trials, times, units); state: On/Off states over the delay."""
    half = trial_halves(cue, np.random.default_rng(0))
    rows = [dict(space=sp, period=p, similarity=v[0], shuffle_mean=v[1], n_trials=v[2], shuffle_p95=v[3],
                 normalised=normalised(*v[:2]))
            for sp, d in shape_similarity(Zd, Zpre, cue, state, half).items() for p, v in d.items()]
    return rows, ring_and_centroids(*project(Zd, cue, half), cue, state) if plane else None


def normalised(similarity, shuffle_mean):
    return (similarity - shuffle_mean) / (1 - shuffle_mean)
