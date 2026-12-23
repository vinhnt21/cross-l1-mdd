"""Analyses that need only the per-phone records: audio-free baselines, decision-rule ablation,
per-category thresholds, and fusion of GOP with a learner prior.

Usage: python record-analyses.py   -> record-analyses.json, record-predictions.npz
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

import mddlib as M

OUT = M.RESULTS
df = M.load_records()
g, sp = df.err.to_numpy(), df.speaker.to_numpy()
final = df.final.to_numpy()
cat = df.category.to_numpy(str)
boot = M.Boot(df)
no = np.zeros(len(df), bool)
res, P, S = {}, {}, {}


def add(name, pred, score=None, thr=None):
    P[name], r = pred, {"F1": M.summ(boot.f1(pred)), "F1_final": M.summ(boot.f1(pred, final))}
    r["P"], r["R"] = map(float, boot.prec_rec(pred))
    if score is not None:
        S[name] = score
        r["AUC"] = M.summ(boot.auc(score))
    if thr:
        r["thr"] = thr
    res[name] = r
    print(f"{name:22s} F1 {r['F1']['est']:.3f} [{r['F1']['lo']:.3f},{r['F1']['hi']:.3f}] final {r['F1_final']['est']:.3f}"
          + (f" AUC {r['AUC']['est']:.3f}" if score is not None else "") + f" P {r['P']:.3f} R {r['R']:.3f}", flush=True)


# ---- learner priors: smoothed error rates estimated on a set of speakers
phone = df.phone.to_numpy(str)
poskey = (df.prompt + "|" + df.word_index.astype(str) + "|" + df.phone_pos.astype(str) + "|" + df.phone).to_numpy(str)


def rate(key, rows, target, base, m):
    k, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv[rows], minlength=len(k))
    e = np.bincount(inv[rows], g[rows].astype(float), len(k))
    return (e[inv[target]] + m * base[target]) / (n[inv[target]] + m)


def priors(fit, target):
    """P(error | phone) and P(error | prompt position), the latter shrunk to the phone rate."""
    glob = np.full(len(g), g[fit].mean())
    pp = np.zeros(len(g))
    pp[:] = rate(phone, fit, np.arange(len(g)), glob, 5)
    pos = rate(poskey, fit, target, pp, 1)
    return pp[target], pos


# nested: a tuning speaker's prior comes from the other two tuning speakers
nest = {}
for s in M.SPK:
    dev = [t for t in M.SPK if t != s]
    ph, po = np.zeros(len(g)), np.zeros(len(g))
    for t in dev:
        fit = np.where((sp != s) & (sp != t))[0]
        r = np.where(sp == t)[0]
        ph[r], po[r] = priors(fit, r)
    r = np.where(sp == s)[0]
    ph[r], po[r] = priors(np.where(sp != s)[0], r)
    nest[s] = (ph, po)

add("all-error", ~no)
for j, name in enumerate(("phone-prior", "position-prior")):
    score, pred, thr = np.zeros(len(g)), no.copy(), {}
    for s in M.SPK:
        x = nest[s][j]
        dev, te = sp != s, sp == s
        t = M.tune_free(x[dev], g[dev])
        score[te], pred[te], thr[s] = x[te], x[te] > t, t
    add(name, pred, score, thr)

# ---- decision-rule ablation and wide grid
WIDE = np.round(np.arange(-15, 10.01, 0.25), 2)
for k in M.CONFIGS:
    gop, fd, tol = df[f"gop_{k}"].to_numpy(), df[f"fd_{k}"].to_numpy(), df[f"tol_{k}"].to_numpy()
    sg = -gop
    # negated grid visited in the original order so ties resolve as in the benchmark
    p, t = M.loso_predict(df, sg, fd, tol, -M.GRID)
    add(f"{k}|rule", p, sg, {s: -v["all"] for s, v in t.items()})
    p, t = M.loso_predict(df, sg, fd, tol, -WIDE)
    add(f"{k}|rule-wide", p, None, {s: -v["all"] for s, v in t.items()})
    p, t = M.loso_predict(df, sg, no, tol, -WIDE)
    add(f"{k}|gop-only", p, None, {s: -v["all"] for s, v in t.items()})
    add(f"{k}|decode-only", ~tol & fd)
    p, t = M.loso_predict(df, sg, no, no, -WIDE)
    add(f"{k}|gop-only-no-tol", p, None, {s: -v["all"] for s, v in t.items()})
    p, t = M.loso_predict(df, sg, no, tol, -WIDE, group=cat)
    add(f"{k}|gop-cat-thr", p, None, {s: {c: -x for c, x in v.items()} for s, v in t.items()})

# ---- fusion: logistic regression fitted on the three other speakers
logit = lambda x: np.log(x / (1 - x))
for k in M.CONFIGS:
    gop, fd, tol = df[f"gop_{k}"].to_numpy(), df[f"fd_{k}"].to_numpy(), df[f"tol_{k}"].to_numpy()
    for tag in ("audio", "audio+phone", "audio+position"):
        score, pred, thr, coef = np.zeros(len(g)), no.copy(), {}, {}
        for s in M.SPK:
            ph, po = nest[s]
            cols = [np.clip(gop, -15, 10), fd.astype(float), tol.astype(float)]
            if tag != "audio":
                cols.append(logit(np.clip(ph if tag == "audio+phone" else po, .005, .995)))
            X = np.column_stack(cols)
            dev, te = sp != s, sp == s
            mu, sd = X[dev].mean(0), X[dev].std(0)
            sd[sd == 0] = 1
            m = LogisticRegression(C=1.0, max_iter=500).fit((X[dev] - mu) / sd, g[dev])
            z = m.decision_function((X - mu) / sd)
            t = M.tune_free(z[dev], g[dev])
            score[te], pred[te], thr[s], coef[s] = z[te], z[te] > t, t, m.coef_[0].tolist()
        add(f"{k}|{tag}", pred, score, thr)
        res[f"{k}|{tag}"]["coef"] = coef

# ---- paired differences
pairs = [("B|rule", "ZS|rule"), ("B|gop-only", "ZS|gop-only"), ("B|decode-only", "ZS|decode-only"),
         ("A|gop-only", "ZS|gop-only"), ("B|gop-cat-thr", "B|gop-only"), ("ZS|gop-cat-thr", "ZS|gop-only"),
         ("ZS|gop-only", "ZS|rule"), ("B|gop-only", "B|rule"), ("B|gop-cat-thr", "ZS|gop-cat-thr"),
         ("B|audio+phone", "B|audio"), ("ZS|audio+phone", "ZS|audio"), ("B|audio+phone", "ZS|audio+phone"),
         ("B|audio+phone", "phone-prior"), ("ZS|audio+phone", "phone-prior"), ("ZS|rule", "phone-prior"),
         ("A|rule", "phone-prior"), ("B|rule", "phone-prior"), ("B|rule", "position-prior"),
         ("B|audio+phone", "B|rule"), ("B|audio+position", "B|audio+phone"), ("A|audio+phone", "ZS|audio+phone")]
FB = {k: boot.f1(v) for k, v in P.items()}
AB = {k: boot.auc(S[k]) for k in {x for p in pairs for x in p} if k in S}
res["diffs"] = {}
for a, b in pairs:
    r = {"F1": M.summ(FB[a] - FB[b])}
    if a in AB and b in AB:
        r["AUC"] = M.summ(AB[a] - AB[b])
    res["diffs"][f"{a} - {b}"] = r
    print(f"{a} - {b}: F1 {r['F1']['est']:+.3f} [{r['F1']['lo']:+.3f},{r['F1']['hi']:+.3f}]"
          + (f" AUC {r['AUC']['est']:+.3f} [{r['AUC']['lo']:+.3f},{r['AUC']['hi']:+.3f}]" if "AUC" in r else ""))

# ---- per-category F1 (pooled over speakers) for selected methods
res["category_F1"] = {}
for c in np.unique(cat):
    q = cat == c
    res["category_F1"][c] = {"n": int(q.sum()), "err": float(g[q].mean()), "all-error": M.f1(~no[q], g[q]),
                             **{n: M.f1(P[n][q], g[q]) for n in P if n != "all-error"}}
    r = res["category_F1"][c]
    print(c, r["n"], *[f"{n}:{r[n]:.3f}" for n in ("all-error", "phone-prior", "ZS|rule", "B|rule", "B|gop-only", "B|gop-cat-thr", "B|audio+phone")])

(OUT / "record-analyses.json").write_text(json.dumps(res, indent=1))
np.savez_compressed(OUT / "record-predictions.npz", **{f"P:{k}": v for k, v in P.items()}, **{f"S:{k}": v for k, v in S.items()})
