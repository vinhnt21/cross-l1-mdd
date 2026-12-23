"""Shared helpers for the extension analyses: records, LOSO tuning, paired utterance bootstrap.

All fits and thresholds use the three speakers that are not held out. The bootstrap resamples
utterances within each speaker with thresholds fixed, as in reanalysis.py, and every method is
evaluated on the same resamples so that differences are paired.
"""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd

from paths import DATA, LOCAL, ORIGINAL, RESULTS, TRAIN_IDS  # noqa: F401
from phone_categories import categorize

CONFIGS = {"ZS": "wav2vec2-xlsr-53-espeak-cv-ft", "A": "A_best", "B": "B_best", "AB": "AB_best"}
SPK = ["HQTV", "PNV", "THV", "TLV"]
GRID = np.round(np.arange(-6, 3.01, 0.25), 2)
SEED, NBOOT = 20261217, 2000


def load_records():
    D = {k: pd.read_csv(ORIGINAL / f"l2arctic_detail_{v}.csv.gz", keep_default_na=False) for k, v in CONFIGS.items()}
    b = D["ZS"]
    c = b[["utt_id", "speaker", "word", "phone", "gold", "perceived"]].copy()
    c["word_index"] = c.groupby("utt_id")["word"].transform(lambda w: (w != w.shift()).cumsum()) - 1
    c["phone_pos"] = c.groupby(["utt_id", "word_index"]).cumcount()
    c = categorize(c.rename(columns={"phone": "ref_phone"})).rename(columns={"ref_phone": "phone"})
    c["prompt"] = c.utt_id.str.split("_", n=1).str[1]
    c["err"] = c.gold != "C"
    c["final"] = b.final_cons.astype(str) == "True"
    for k, d in D.items():
        assert (d[["utt_id", "word", "phone", "gold"]].values == b[["utt_id", "word", "phone", "gold"]].values).all()
        c[f"gop_{k}"] = d.gop.astype(float)
        c[f"fd_{k}"] = d.fd.astype(str) == "True"
        c[f"tol_{k}"] = d.tol.astype(str) == "True"
    return c.reset_index(drop=True)


def f1c(tp, fp, fn):
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1e-12), 0.0)


def f1(p, g):
    return float(f1c((p & g).sum(), (p & ~g).sum(), (~p & g).sum()))


def tune_grid(score, forced, blocked, gold, grid):
    """First grid value with the highest F1 of ~blocked & (score > t | forced)."""
    return float(max(grid, key=lambda t: f1(~blocked & ((score > t) | forced), gold)))


def tune_free(score, gold):
    """Threshold over all observed values (for probability-like scores)."""
    o = np.argsort(-score, kind="stable")
    s, g = score[o], gold[o]
    tp = np.cumsum(g)
    n = np.arange(1, len(g) + 1)
    last = np.r_[s[1:] != s[:-1], True]
    f = np.where(last, 2 * tp / (n + gold.sum()), -1)
    i = int(np.argmax(f))
    return float((s[i] + s[i + 1]) / 2) if i + 1 < len(s) else float(s[i] - 1)


def wauc(score, gold, w):
    """AUC with non-negative integer row weights and midranks for ties."""
    o = np.argsort(score, kind="stable")
    s, g, w = score[o], gold[o], w[o].astype(float)
    grp = np.r_[0, np.cumsum(s[1:] != s[:-1])]
    P = np.bincount(grp, w * g)
    N = np.bincount(grp, w * ~g)
    below = np.cumsum(N) - N
    den = P.sum() * N.sum()
    return float((P * (below + N / 2)).sum() / den) if den else np.nan


class Boot:
    """Paired bootstrap over utterances within speaker for the macro average over speakers."""

    def __init__(self, df, nboot=NBOOT, seed=SEED):
        self.df, self.n = df, nboot
        rng = np.random.default_rng(seed)
        self.idx, self.uid, self.W = {}, {}, {}
        for s in SPK:
            i = np.where((df.speaker == s).to_numpy())[0]
            u, inv = np.unique(df.utt_id.to_numpy()[i], return_inverse=True)
            self.idx[s], self.uid[s] = i, inv
            W = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=nboot)
            self.W[s] = np.vstack([np.ones(len(u), int), W])  # row 0 = the observed sample

    def f1(self, pred, mask=None):
        """[speaker, 1 + nboot] F1 values."""
        g = self.df.err.to_numpy()
        out = []
        for s in SPK:
            i, u = self.idx[s], self.uid[s]
            m = np.ones(len(i), bool) if mask is None else mask[i]
            nu = self.W[s].shape[1]
            cnt = [np.bincount(u, (x & m).astype(float), nu) for x in
                   (pred[i] & g[i], pred[i] & ~g[i], ~pred[i] & g[i])]
            out.append(f1c(*[self.W[s] @ c for c in cnt]))
        return np.array(out)

    def prec_rec(self, pred):
        g = self.df.err.to_numpy()
        r = []
        for s in SPK:
            i = self.idx[s]
            tp = (pred[i] & g[i]).sum()
            r.append((tp / max(pred[i].sum(), 1), tp / g[i].sum()))
        return np.mean(r, 0)

    def auc(self, score, mask=None):
        g = self.df.err.to_numpy()
        out = []
        for s in SPK:
            i, u = self.idx[s], self.uid[s]
            if mask is not None:
                k = mask[i]
                i, u = i[k], u[k]
            out.append([wauc(score[i], g[i], w[u]) for w in self.W[s]])
        return np.array(out)


def summ(x):
    """Macro mean and 95% percentile interval from a [speaker, 1+nboot] array."""
    m = np.nanmean(x, 0)
    return {"est": float(m[0]), "lo": float(np.nanpercentile(m[1:], 2.5)), "hi": float(np.nanpercentile(m[1:], 97.5)),
            "by_speaker": {s: float(v) for s, v in zip(SPK, x[:, 0])}}


def loso_predict(df, score, forced, blocked, grid=None, group=None):
    """LOSO predictions with one threshold, or one per group; returns predictions and thresholds."""
    g, sp = df.err.to_numpy(), df.speaker.to_numpy()
    pred, thr = np.zeros(len(df), bool), {}
    groups = [None] if group is None else list(np.unique(group))
    for s in SPK:
        dev, te = sp != s, sp == s
        thr[s] = {}
        for k in groups:
            q = np.ones(len(df), bool) if k is None else group == k
            d, t = dev & q, te & q
            h = tune_free(score[d], g[d]) if grid is None else tune_grid(score[d], forced[d], blocked[d], g[d], grid)
            pred[t] = ~blocked[t] & ((score[t] > h) | forced[t])
            thr[s][k or "all"] = h
    return pred, thr


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))
