"""Robustness of the prior result: hold out the speaker AND the prompt.

For each test cell (speaker s, prompt fold f) every fitted quantity (Vietnamese phone prior, logistic
weights, threshold) uses only other speakers reading other prompts. The other-L1 prior is estimated
only from training utterances whose prompt no Vietnamese speaker reads.

Usage: python robustness.py [EXTRA_DETAIL_TAG ...]   -> robustness.json
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

import mddlib as M

warnings.filterwarnings("ignore", category=FutureWarning)
from apa_tier1.bench import _ph, parse_l2arctic  # noqa: E402
from apa_tier1.finetune import L2_DEV_DEFAULT  # noqa: E402

df = M.load_records()
g, sp = df.err.to_numpy(), df.speaker.to_numpy()
phone = df.phone.to_numpy(str)
pr = df.prompt.to_numpy(str)
prompts = np.unique(pr)
fold_of = dict(zip(np.random.default_rng(M.SEED).permutation(prompts), np.arange(len(prompts)) % 5))
fold = np.array([fold_of[p] for p in pr])
boot = M.Boot(df)
logit = lambda x: np.log(np.clip(x, .005, .995) / (1 - np.clip(x, .005, .995)))


def rate(keys, err, target, m=5, base=None):
    t = pd.DataFrame({"k": keys, "e": err.astype(float)}).groupby("k").e.agg(["sum", "size"])
    b = err.mean() if base is None else base
    r = (t["sum"] + m * b) / (t["size"] + m)
    return pd.Series(target).map(r).fillna(b).to_numpy()


rows = []
for d in sorted((M.DATA / "l2arctic").iterdir()):
    if d.name in M.SPK or d.name in L2_DEV_DEFAULT:
        continue
    for tg in sorted((d / "annotation").glob("*.TextGrid")):
        for r in parse_l2arctic(tg)[1]:
            rows.append((d.name, tg.stem, _ph(r["canon"]), r["label"] != "C"))
T = pd.DataFrame(rows, columns=["speaker", "prompt", "phone", "err"])
out = T[~T.prompt.isin(set(prompts))]
oth = rate(out.phone.to_numpy(str), out.err.to_numpy(), phone)
np.save(M.RESULTS / "other-l1-prior.npy", logit(oth))
res = {"other_l1_prior_utts": int(out.groupby(["speaker", "prompt"]).ngroups), "methods": {}, "diffs": {}}
FF, AA = {}, {}


def run(name, base, prior, model="lr"):
    """base: [n, k] audio features; prior: None, 'other' or 'vn' (nested inside the fitting cells)."""
    score, pred = np.zeros(len(g)), np.zeros(len(g), bool)
    for s in M.SPK:
        for f in range(5):
            dev, te = np.where((sp != s) & (fold != f))[0], np.where((sp == s) & (fold == f))[0]
            Xd, Xt = base[dev], base[te]
            if prior == "other":
                Xd, Xt = np.c_[Xd, logit(oth[dev])], np.c_[Xt, logit(oth[te])]
            elif prior == "vn":
                pd_ = np.zeros(len(dev))
                for t in M.SPK:
                    if t != s:
                        a, b = sp[dev] == t, sp[dev] != t
                        pd_[a] = rate(phone[dev][b], g[dev][b], phone[dev][a])
                Xd, Xt = np.c_[Xd, logit(pd_)], np.c_[Xt, logit(rate(phone[dev], g[dev], phone[te]))]
            mu, sd = Xd.mean(0), Xd.std(0)
            sd[sd == 0] = 1
            m = (LogisticRegression(max_iter=500) if model == "lr" else
                 HistGradientBoostingClassifier(max_leaf_nodes=8, max_iter=80, learning_rate=.08, random_state=0))
            m.fit((Xd - mu) / sd, g[dev])
            fz = lambda X: m.decision_function((X - mu) / sd)
            if model == "lr":
                th = M.tune_free(fz(Xd), g[dev])
            else:  # tune the threshold on out-of-speaker scores, trees overfit their own rows
                z = np.zeros(len(dev))
                for t in M.SPK:
                    if t != s:
                        a = sp[dev] == t
                        mm = HistGradientBoostingClassifier(max_leaf_nodes=8, max_iter=80, learning_rate=.08, random_state=0)
                        z[a] = mm.fit(Xd[~a], g[dev][~a]).decision_function(Xd[a])
                th = M.tune_free(z, g[dev])
            score[te] = fz(Xt)
            pred[te] = score[te] > th
    FF[name], AA[name] = boot.f1(pred), boot.auc(score)
    r = {"F1": M.summ(FF[name]), "AUC": M.summ(AA[name])}
    r["P"], r["R"] = map(float, boot.prec_rec(pred))
    res["methods"][name] = r
    print(f"{name:28s} F1 {r['F1']['est']:.3f} [{r['F1']['lo']:.3f},{r['F1']['hi']:.3f}] AUC {r['AUC']['est']:.3f} "
          f"{ {s: round(v, 3) for s, v in r['F1']['by_speaker'].items()} }", flush=True)


def feats(d, a, b, c):
    t = lambda x: (x.astype(str) == "True").to_numpy(float)
    return np.column_stack([np.clip(d[a].to_numpy(float), -15, 10), t(d[b]), t(d[c])])


sys_ = {k: feats(df, f"gop_{k}", f"fd_{k}", f"tol_{k}") for k in M.CONFIGS}
for tag in sys.argv[1:]:
    d = pd.read_csv(M.LOCAL / f"{tag}.csv.gz", keep_default_na=False)
    assert (d[["utt_id", "phone", "gold"]].values == df[["utt_id", "phone", "gold"]].values).all()
    sys_[tag] = feats(d, "gop", "fd", "tol")
for model in ("lr", "gbt"):
    for k in sys_:
        if model == "gbt" and k not in ("ZS", "B"):
            continue
        for p in (None, "other", "vn"):
            run(f"{model}|{k}|{p or 'audio'}", sys_[k], p, model)
        for p in ("other", "vn"):
            a, b = f"{model}|{k}|{p}", f"{model}|{k}|audio"
            res["diffs"][f"{a} - {b}"] = {"F1": M.summ(FF[a] - FF[b]), "AUC": M.summ(AA[a] - AA[b])}
    for p in ("audio", "other", "vn"):
        a, b = f"{model}|B|{p}", f"{model}|ZS|{p}"
        res["diffs"][f"{a} - {b}"] = {"F1": M.summ(FF[a] - FF[b]), "AUC": M.summ(AA[a] - AA[b])}
    for p in ("other", "vn"):
        a, b = f"{model}|ZS|{p}", f"{model}|B|audio"
        res["diffs"][f"{a} - {b}"] = {"F1": M.summ(FF[a] - FF[b]), "AUC": M.summ(AA[a] - AA[b])}
for k, v in res["diffs"].items():
    print(k, *[f"{m} {v[m]['est']:+.3f} [{v[m]['lo']:+.3f},{v[m]['hi']:+.3f}]" for m in v])
(M.RESULTS / "robustness.json").write_text(json.dumps(res, indent=1))
