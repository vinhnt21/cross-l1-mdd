"""Summarise the controlled re-training runs: per condition over seeds, with paired bootstrap CIs.

The bootstrap resamples utterances within speaker; for each resample the metric is averaged over
seeds, so the interval covers utterance sampling given these seeds. Seed values are listed too.
Usage: python run-analysis.py   -> run-analysis.json
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import mddlib as M

df = M.load_records()
g, sp = df.err.to_numpy(), df.speaker.to_numpy()
final = df.final.to_numpy()
boot = M.Boot(df)
det = M.LOCAL
prior = np.load(M.RESULTS / "other-l1-prior.npy")
res = {"conditions": {}, "diffs": {}}


def load(tag):
    d = pd.read_csv(det / f"{tag}.csv.gz", keep_default_na=False)
    assert (d[["utt_id", "phone", "gold"]].values == df[["utt_id", "phone", "gold"]].values).all(), tag
    t = lambda c: (d[c].astype(str) == "True").to_numpy()
    return d.gop.to_numpy(float), t("fd"), t("tol"), json.load(open(det / f"{tag}.json"))["per_macro"]


def fused(gop, fd, tol, extra):
    X = np.column_stack([np.clip(gop, -15, 10), fd, tol] + extra).astype(float)
    score, pred = np.zeros(len(g)), np.zeros(len(g), bool)
    for s in M.SPK:
        dev, te = sp != s, sp == s
        mu, sd = X[dev].mean(0), X[dev].std(0)
        m = LogisticRegression(max_iter=500).fit((X[dev] - mu) / sd, g[dev])
        z = m.decision_function((X - mu) / sd)
        score[te], pred[te] = z[te], z[te] > M.tune_free(z[dev], g[dev])
    return score, pred


conds = {"ZS": ["ZS_local"]}
for c in ("disjoint", "overlap", "repeat", "disjoint-canon"):
    tags = [f"{c}-s{s}" for s in (13, 14, 15) if (det / f"{c}-s{s}.json").exists()]
    if tags:
        conds[c] = tags
B = {}
for c, tags in conds.items():
    acc, per = {}, []
    for t in tags:
        gop, fd, tol, p = load(t)
        per.append(p)
        pred, thr = M.loso_predict(df, -gop, fd, tol, -M.GRID)
        wide, wthr = M.loso_predict(df, -gop, fd, tol, -np.round(np.arange(-15, 10.01, .25), 2))
        s1, p1 = fused(gop, fd, tol, [])
        s2, p2 = fused(gop, fd, tol, [prior])
        vals = {"F1": boot.f1(pred), "F1_final": boot.f1(pred, final), "F1_wide": boot.f1(wide), "AUC": boot.auc(-gop),
                "F1_audio": boot.f1(p1), "AUC_audio": boot.auc(s1), "F1_prior": boot.f1(p2), "AUC_prior": boot.auc(s2)}
        for k, v in vals.items():
            acc.setdefault(k, []).append(v)
    B[c] = {k: np.mean(v, 0) for k, v in acc.items()}
    res["conditions"][c] = {"seeds": tags, "PER": float(np.mean(per)), "PER_seeds": per,
                            **{k: {**M.summ(B[c][k]), "seeds": [float(x[:, 0].mean()) for x in v]} for k, v in acc.items()}}
    r = res["conditions"][c]
    print(c, f"PER {r['PER']:.3f}", *[f"{k} {r[k]['est']:.3f} {np.round(r[k]['seeds'], 3)}" for k in ("F1", "AUC", "F1_wide", "F1_audio", "F1_prior", "AUC_prior")])
for a, b in (("disjoint", "ZS"), ("overlap", "ZS"), ("overlap", "disjoint"), ("repeat", "disjoint"), ("repeat", "ZS"), ("disjoint", "disjoint-canon"), ("disjoint-canon", "ZS")):
    if a in B and b in B:
        res["diffs"][f"{a} - {b}"] = d = {k: M.summ(B[a][k] - B[b][k]) for k in B[a]}
        print(f"{a} - {b}", *[f"{k} {d[k]['est']:+.3f} [{d[k]['lo']:+.3f},{d[k]['hi']:+.3f}]" for k in ("F1", "AUC", "F1_audio", "F1_prior")],
              {s: round(v, 3) for s, v in d["F1"]["by_speaker"].items()})
# familiar prompts: gain over the disjoint model on trained prompts minus the same gain on the other prompts
did = []
for t in conds.get("repeat", []):
    seen = {x.split("_", 1)[1] for x in (M.TRAIN_IDS / f"{t}.txt").read_text().split()}
    m = df.prompt.isin(seen).to_numpy()
    assert df[m].prompt.nunique() == 37
    v = {}
    for k in (t, t.replace("repeat", "disjoint")):
        gop, fd, tol, _ = load(k)
        p = M.loso_predict(df, -gop, fd, tol, -M.GRID)[0]
        v[k] = [[boot.f1(p, q), boot.auc(-gop, q)] for q in (m, ~m)]
    a_, b_ = (np.array(v[k]) for k in v)
    did.append([a_[0] - b_[0], a_[1] - b_[1], (a_[0] - b_[0]) - (a_[1] - b_[1])])
if did:
    mean = np.mean(did, 0)
    res["repeat_did"] = {n: {k: {**M.summ(mean[i][j]), "seeds": [float(x[i][j][:, 0].mean()) for x in did]}
                             for j, k in enumerate(("F1", "AUC"))} for i, n in enumerate(("trained", "other", "did"))}
    for n, v in res["repeat_did"].items():
        print(n, {k: [round(w[z], 3) for z in ("est", "lo", "hi")] + np.round(w["seeds"], 3).tolist() for k, w in v.items()})
(M.RESULTS / "run-analysis.json").write_text(json.dumps(res, indent=1))
