"""Evaluate the decision model of the teacher review tool (demo/) on the four Vietnamese speakers.

Cold start: a logistic regression on GOP, the free-decoding and accent-rule flags and a per-phone error rate.
It is fitted on the 15 non-Vietnamese training speakers with rates taken from the other 14 speakers, so neither
the model nor its threshold uses a Vietnamese label. Test prompts are not among the fitting prompts.
Review: the desk then adds the labels of N reviewed utterances by the other three Vietnamese speakers to the rates,
    rate(p) = (K * r0(p) + errors(p)) / (K + reviewed(p)),
where r0 is the cold-start rate. The regression itself stays fixed. Three reviewers are simulated:
    full      every phone of the utterance gets its annotated label
    flagged   only flagged phones are checked; every other phone is taken as correct
    checked   only flagged phones are checked, and only these are counted
K = 20 was set before the run and other values are reported as a sensitivity check.
Usage: python review-loop.py   -> review-loop.json, demo-model.json
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import mddlib as M

K, DRAWS, STEPS = 20.0, 20, (0, 10, 25, 50, 100, 200, 450)
B = lambda c: (c.astype(str) == "True").to_numpy()
logit = lambda x: np.log(np.clip(x, .005, .995) / (1 - np.clip(x, .005, .995)))
df = M.load_records()
g, sp, ph, utt = df.err.to_numpy(), df.speaker.to_numpy(), df.phone.to_numpy(str), df.utt_id.to_numpy(str)
zs = pd.read_csv(M.LOCAL / "ZS_local.csv.gz", keep_default_na=False)
assert (zs[["utt_id", "phone", "gold"]].values == df[["utt_id", "phone", "gold"]].values).all()
o = pd.read_csv(M.LOCAL / "ZS_other_l1.csv.gz", keep_default_na=False)
og, osp, oph = (o.gold != "C").to_numpy(), o.speaker.to_numpy(), o.phone.to_numpy(str)
assert not set(o.utt_id.str.split("_", n=1).str[1]) & set(df.prompt)
phones = sorted(set(oph) | set(ph))
pid = {p: i for i, p in enumerate(phones)}
oi, vi = np.array([pid[p] for p in oph]), np.array([pid[p] for p in ph])


def rates(idx, err, m=5):
    n = np.bincount(idx, minlength=len(phones))
    return (np.bincount(idx, err.astype(float), len(phones)) + m * err.mean()) / (n + m)


def feats(d, r):
    return np.column_stack([np.clip(d.gop.to_numpy(float), -15, 10), B(d.fd), B(d.tol), logit(r)]).astype(float)


# cold start: rates, regression and threshold from other-L1 speakers only
r0 = rates(oi, og)
rl = np.zeros(len(o))
for s in np.unique(osp):
    rl[osp == s] = rates(oi[osp != s], og[osp != s])[oi[osp == s]]
Xo = feats(o, rl)


def fit(X, y):
    mu, sd = X.mean(0), X.std(0)
    m = LogisticRegression(max_iter=500).fit((X - mu) / sd, y)
    w = m.coef_[0] / sd
    return w, float(m.intercept_[0] - (w * mu).sum())


cv = np.zeros(len(o))
for s in np.unique(osp):
    a = osp == s
    w_, b_ = fit(Xo[~a], og[~a])
    cv[a] = Xo[a] @ w_ + b_
thr = M.tune_free(cv, og)
w, b = fit(Xo, og)
w0, b0 = fit(Xo[:, :3], og)
cv0 = np.zeros(len(o))
for s in np.unique(osp):
    a = osp == s
    x_, y_ = fit(Xo[~a][:, :3], og[~a])
    cv0[a] = Xo[a][:, :3] @ x_ + y_
thr0 = M.tune_free(cv0, og)

boot = M.Boot(df)
res = {"K": K, "draws": DRAWS, "other_utts": int(o.utt_id.nunique()), "other_phones": len(o), "other_err": float(og.mean())}


def evaluate(score, t):
    f, a, p = boot.f1(score > t), boot.auc(score), score > t
    pr, rc = boot.prec_rec(p)
    return {"F1": M.summ(f), "AUC": M.summ(a), "P": float(pr), "R": float(rc), "flag_rate": float(p.mean())}, f, a


def topk(score, k):
    """Precision when the desk shows at most k phones per utterance, and the share of all errors shown."""
    rk = pd.Series(-score).groupby(utt).rank(method="first").to_numpy() <= k
    return [float(np.mean([g[rk & (sp == s)].mean() for s in M.SPK])),
            float(np.mean([g[rk & (sp == s)].sum() / g[sp == s].sum() for s in M.SPK]))]


base = feats(zs, r0[vi])
cold = base @ w + b
audio = base[:, :3] @ w0 + b0
res["audio_only"], fa, aa = evaluate(audio, thr0)
res["cold"], fc, ac = evaluate(cold, thr)
res["cold - audio_only"] = {"F1": M.summ(fc - fa), "AUC": M.summ(ac - aa)}
res["top"] = {n: {k: topk(s, k) for k in (1, 3, 5)} for n, s in (("audio_only", audio), ("cold", cold))}
for k in ("audio_only", "cold", "cold - audio_only", "top"):
    print(k, json.dumps(res[k])[:420])


def point(score):
    p = score > thr
    return [np.mean([M.f1(p[sp == s], g[sp == s]) for s in M.SPK]),
            np.mean([M.wauc(score[sp == s], g[sp == s], np.ones((sp == s).sum())) for s in M.SPK]),
            *topk(score, 3)]


def reviewed_score(n, mode, k, rng, keep=None):
    """Score every test speaker after n reviewed utterances drawn from the other three speakers."""
    out = np.zeros(len(df))
    for s in M.SPK:
        pool = np.unique(utt[sp != s])
        chosen = np.isin(utt, rng.choice(pool, n, replace=False)) if n else np.zeros(len(df), bool)
        flagged = cold > thr
        use = chosen & flagged if mode == "checked" else chosen
        lab = g & flagged if mode != "full" else g
        c = np.bincount(vi[use], minlength=len(phones))
        e = np.bincount(vi[use], lab[use].astype(float), len(phones))
        r = (k * r0 + e) / (k + c)
        te = sp == s
        out[te] = feats(zs[te], r[vi[te]]) @ w + b
    return out


res["loop"] = {}
for mode in ("full", "flagged", "checked"):
    for n in STEPS:
        v = np.array([point(reviewed_score(n, mode, K, np.random.default_rng([M.SEED, n, d]))) for d in range(1 if n in (0, 450) else DRAWS)])
        res["loop"][f"{mode}|{n}"] = dict(zip(("F1", "AUC", "P3", "R3"), v.mean(0).tolist())) | {"F1_min": float(v[:, 0].min()), "F1_max": float(v[:, 0].max())}
        print(mode, n, np.round(v.mean(0), 3), np.round([v[:, 0].min(), v[:, 0].max()], 3), flush=True)
res["K_sensitivity"] = {f"{k}|{n}": point(np.mean([reviewed_score(n, "full", k, np.random.default_rng([M.SEED, n, d])) for d in range(1)], 0))
                        for k in (5, 20, 80) for n in (50, 450)}
print(res["K_sensitivity"])
for mode in ("full", "flagged"):
    s450, f, a = evaluate(reviewed_score(450, mode, K, np.random.default_rng(0)), thr)
    res[f"{mode}450"] = s450
    res[f"{mode}450 - cold"] = {"F1": M.summ(f - fc), "AUC": M.summ(a - ac)}
    print(mode, "450 - cold", res[f"{mode}450 - cold"])

# all speakers read the same prompts, so repeat the full review with rates from other prompts only (five prompt folds)
prompts = np.unique(df.prompt)
fold_of = dict(zip(np.random.default_rng(M.SEED).permutation(prompts), np.arange(len(prompts)) % 5))
fold = df.prompt.map(fold_of).to_numpy()
unshared = np.zeros(len(df))
for s in M.SPK:
    for k in range(5):
        use, te = (sp != s) & (fold != k), (sp == s) & (fold == k)
        c, e = np.bincount(vi[use], minlength=len(phones)), np.bincount(vi[use], g[use].astype(float), len(phones))
        unshared[te] = feats(zs[te], ((K * r0 + e) / (K + c))[vi[te]]) @ w + b
res["full360_unshared"], f, a = evaluate(unshared, thr)
res["full360_unshared - cold"] = {"F1": M.summ(f - fc), "AUC": M.summ(a - ac)}
print("unshared prompts", res["full360_unshared"], res["full360_unshared - cold"])

# the same model on the reference built from plain text, aligned to the annotated phones inside each word
f = M.LOCAL / "ZS_text.csv.gz"
if f.exists():
    t = pd.read_csv(f, keep_default_na=False)
    tr = np.array([r0[pid[p]] if p in pid else og.mean() for p in t.phone])
    t["score"] = feats(t, tr) @ w + b
    gu = df.assign(row=np.arange(len(df)))
    # word_index in the records restarts when the same word repeats, so words are matched through the annotation order
    seq = zs.assign(row=np.arange(len(zs)))
    hit, sc = np.zeros(len(df), bool), np.full(len(df), -np.inf)
    extra = 0
    for u, a in t.groupby("utt_id", sort=False):
        b_ = seq[seq.utt_id == u]
        x, y = a.phone.tolist(), b_.phone.tolist()
        D = np.zeros((len(y) + 1, len(x) + 1))
        D[:, 0], D[0] = np.arange(len(y) + 1), np.arange(len(x) + 1)
        for i in range(1, len(y) + 1):
            for j in range(1, len(x) + 1):
                D[i, j] = min(D[i - 1, j - 1] + (y[i - 1] != x[j - 1]), D[i - 1, j] + 1, D[i, j - 1] + 1)
        i, j, S = len(y), len(x), a.score.to_numpy()
        rows = b_.row.to_numpy()
        while i and j:
            if D[i, j] == D[i - 1, j - 1] + (y[i - 1] != x[j - 1]):
                sc[rows[i - 1]], hit[rows[i - 1]] = S[j - 1], y[i - 1] == x[j - 1]
                i, j = i - 1, j - 1
            elif D[i, j] == D[i - 1, j] + 1:
                i -= 1
            else:
                j -= 1
                extra += 1
    sc = np.where(np.isinf(sc), cold.min() - 1, sc)
    res["text"], ft, at = evaluate(sc, thr)
    res["text"] |= {"same_phone": float(hit.mean()), "phones": len(t)}
    res["text - cold"] = {"F1": M.summ(ft - fc), "AUC": M.summ(at - ac)}
    print("text", res["text"], res["text - cold"])

(M.RESULTS / "review-loop.json").write_text(json.dumps(res, indent=1))
(M.RESULTS / "demo-model.json").write_text(json.dumps({
    "weights": dict(zip(("gop", "fd", "tol", "logit_rate"), w.tolist())), "intercept": b, "threshold": thr, "K": K,
    "rates": dict(zip(phones, r0.tolist())), "default_rate": float(og.mean()),
    "source": f"{o.utt_id.nunique()} utterances, 15 non-Vietnamese L2-ARCTIC speakers, zero-shot recogniser"}, indent=1))
