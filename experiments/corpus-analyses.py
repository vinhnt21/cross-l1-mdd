"""Analyses that need the corpora: label density, prompt overlap, cross-L1 priors, external systems.

Usage: python corpus-analyses.py   -> corpus-analyses.json
"""
import json
import warnings
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import mddlib as M

warnings.filterwarnings("ignore", category=FutureWarning)
from apa_tier1.bench import _ph, parse_l2arctic  # noqa: E402
from apa_tier1.finetune import L2_DEV_DEFAULT  # noqa: E402

OUT = M.RESULTS
L2 = M.DATA / "l2arctic"
df = M.load_records()
g, sp = df.err.to_numpy(), df.speaker.to_numpy()
final = df.final.to_numpy()
boot = M.Boot(df)
no = np.zeros(len(df), bool)
res = {}

# ---------------------------------------------------------------- training labels
train_rows = []
for d in sorted(L2.iterdir()):
    if d.name in M.SPK:
        continue
    for tg in sorted((d / "annotation").glob("*.TextGrid")):
        for r in parse_l2arctic(tg)[1]:
            train_rows.append((d.name, tg.stem, _ph(r["canon"]), r["label"], r["perceived"]))
T = pd.DataFrame(train_rows, columns=["speaker", "prompt", "phone", "gold", "perceived"])
T["err"] = T.gold != "C"
fit15 = ~T.speaker.isin(L2_DEV_DEFAULT)
assert T[fit15].speaker.nunique() == 15 and T.speaker.nunique() == 20
so = json.load(open(M.DATA / "speechocean/scores.json"))
ids = [l.split()[0] for l in open(M.DATA / "speechocean/train_utt2spk")]
so_rows, so_utt = [], []
for k in ids:
    marked = 0
    for w in so[k]["words"]:
        bad = {int(m["index"]): m["pronounced-phone"] for m in w.get("mispronunciations", [])}
        for i, p in enumerate(w["phones"]):
            so_rows.append((_ph(p), i in bad, bad.get(i, "")))
            marked += i in bad
    so_utt.append(marked > 0)
A = pd.DataFrame(so_rows, columns=["phone", "err", "heard"])
b15 = T[fit15]
res["labels"] = {
    "so_utts": len(ids), "so_phones": len(A), "so_err": float(A.err.mean()), "so_utt_with_err": float(np.mean(so_utt)),
    "so_unk_share": float((A[A.err].heard == "<unk>").mean()),
    "l2_utts": int(b15.groupby(["speaker", "prompt"]).ngroups), "l2_phones": len(b15), "l2_err": float(b15.err.mean()),
    "l2_utt_with_err": float(b15.groupby(["speaker", "prompt"]).err.any().mean()),
    "vn_err": float(g.mean()), "vn_utt_with_err": float(df.groupby("utt_id").err.any().mean())}
rs = lambda t: t.groupby("phone").err.agg(["mean", "size"])
rv, ra, rb = rs(df[["phone", "err"]]), rs(A), rs(b15)
common = rv.index[rv["size"] >= 50]
from scipy.stats import spearmanr  # noqa: E402

res["labels"]["phone_rate_spearman_so_vn"] = float(spearmanr(ra["mean"].reindex(common), rv["mean"][common], nan_policy="omit")[0])
res["labels"]["phone_rate_spearman_l2_vn"] = float(spearmanr(rb["mean"].reindex(common), rv["mean"][common], nan_policy="omit")[0])
res["labels"]["n_phones_compared"] = len(common)

# ---------------------------------------------------------------- prompt overlap
vnp = set(df.prompt)
by = {s: set(t.prompt) for s, t in b15.groupby("speaker")}
seen = set().union(*by.values())
res["overlap"] = {"vn_prompts": len(vnp), "vn_prompts_in_train": len(vnp & seen),
                  "train_utts_on_vn_prompts": sum(len(p & vnp) for p in by.values()),
                  "train_utts": sum(len(p) for p in by.values()),
                  "readers_per_vn_prompt": dict(Counter(sum(q in p for p in by.values()) for q in vnp))}
n_read = df.prompt.map({q: sum(q in p for p in by.values()) for q in vnp}).to_numpy()
rule = {k: M.loso_predict(df, -df[f"gop_{k}"].to_numpy(), df[f"fd_{k}"].to_numpy(), df[f"tol_{k}"].to_numpy(), -M.GRID)[0]
        for k in M.CONFIGS}
res["overlap_gain"] = {}
for name, m in (("unseen", n_read == 0), ("seen", n_read > 0), ("few", n_read <= np.median(n_read)), ("many", n_read > np.median(n_read))):
    if m.sum() < 200:
        continue
    r = {"phones": int(m.sum()), "utts": int(df[m].utt_id.nunique()), "prompts": int(df[m].prompt.nunique()), "err": float(g[m].mean())}
    for k in ("A", "B", "AB"):
        r[f"{k}-ZS F1"] = M.summ(boot.f1(rule[k], m) - boot.f1(rule["ZS"], m))
        r[f"{k}-ZS AUC"] = M.summ(boot.auc(-df[f"gop_{k}"].to_numpy(), m) - boot.auc(-df.gop_ZS.to_numpy(), m))
    res["overlap_gain"][name] = r

# ---------------------------------------------------------------- priors from other L1s
phone = df.phone.to_numpy(str)
logit = lambda x: np.log(np.clip(x, .005, .995) / (1 - np.clip(x, .005, .995)))


def phone_rate(keys, err, m=5):
    base = err.mean()
    n, e = Counter(keys), defaultdict(float)
    for k, x in zip(keys, err):
        e[k] += x
    return {k: (e[k] + m * base) / (n[k] + m) for k in n}, base


def evaluate(name, score, pred):
    S[name], P[name] = score, pred
    r = {"F1": M.summ(boot.f1(pred)), "F1_final": M.summ(boot.f1(pred, final)), "AUC": M.summ(boot.auc(score))}
    r["P"], r["R"] = map(float, boot.prec_rec(pred))
    res["methods"][name] = r
    print(f"{name:26s} F1 {r['F1']['est']:.3f} [{r['F1']['lo']:.3f},{r['F1']['hi']:.3f}] AUC {r['AUC']['est']:.3f} "
          f"P {r['P']:.3f} R {r['R']:.3f}", flush=True)


res["methods"], S, P = {}, {}, {}
prior = {}
for name, (k, e) in {"prior:L2-other-L1": (b15.phone.tolist(), b15.err.to_numpy(float)),
                     "prior:speechocean": (A.phone.tolist(), A.err.to_numpy(float))}.items():
    t, base = phone_rate(k, e)
    prior[name] = np.array([t.get(p, base) for p in phone])
    pred, _ = M.loso_predict(df, prior[name], no, no)
    evaluate(name, prior[name], pred)
for k in M.CONFIGS:
    gop, fd, tol = np.clip(df[f"gop_{k}"].to_numpy(), -15, 10), df[f"fd_{k}"].to_numpy(float), df[f"tol_{k}"].to_numpy(float)
    for tag, extra in (("audio", []), ("audio+other-L1 prior", ["prior:L2-other-L1"]),
                       ("audio+speechocean prior", ["prior:speechocean"])):
        X = np.column_stack([gop, fd, tol] + [logit(prior[e]) for e in extra])
        score, pred, coef = np.zeros(len(g)), no.copy(), {}
        for s in M.SPK:
            dev, te = sp != s, sp == s
            mu, sd = X[dev].mean(0), X[dev].std(0)
            m = LogisticRegression(max_iter=500).fit((X[dev] - mu) / sd, g[dev])
            z = m.decision_function((X - mu) / sd)
            score[te], pred[te], coef[s] = z[te], z[te] > M.tune_free(z[dev], g[dev]), m.coef_[0].tolist()
        evaluate(f"{k}|{tag}", score, pred)
        res["methods"][f"{k}|{tag}"]["coef"] = coef
for k in M.CONFIGS:
    evaluate(f"{k}|rule", -df[f"gop_{k}"].to_numpy(), rule[k])

# ---------------------------------------------------------------- external systems
if (M.LOCAL / "LV60.csv.gz").exists():
    d = pd.read_csv(M.LOCAL / "LV60.csv.gz", keep_default_na=False)
    assert (d[["utt_id", "phone", "gold"]].values == df[["utt_id", "phone", "gold"]].values).all()
    f = lambda c: (d[c].astype(str) == "True").to_numpy()
    p, t = M.loso_predict(df, -d.gop.to_numpy(float), f("fd"), f("tol"), -M.GRID)
    evaluate("LV60|rule", -d.gop.to_numpy(float), p)
    res["methods"]["LV60|rule"]["thr"] = {s: -v["all"] for s, v in t.items()}
    res["methods"]["LV60|rule"]["PER"] = json.load(open(M.LOCAL / "LV60.json"))["per_macro"]
q = pd.read_csv(M.LOCAL / "pronunciada.csv.gz", keep_default_na=False)
# both files list phones in canonical order; word indices differ where a word is said twice in a row
q["k"] = q.groupby("utt_id").cumcount()
key = ["utt_id", "k"]
j = df[["utt_id", "phone"]].assign(k=df.groupby("utt_id").cumcount()).merge(q, on=key, how="left", suffixes=("", "_p"), validate="1:1")
assert (j.phone == j.phone_p).all()
cov = (j.covered.astype(str) == "True").to_numpy()
res["pronunciada"] = {"coverage": float(cov.mean()), "err_covered": float(g[cov].mean()), "err_uncovered": float(g[~cov].mean()),
                      "covered_by_speaker": {s: float(cov[sp == s].mean()) for s in M.SPK}}
sub = df[cov].reset_index(drop=True)
bs = M.Boot(sub)
gs, z0 = sub.err.to_numpy(), np.zeros(len(sub), bool)
FF, AA = {}, {}


def ev2(name, score, pred):
    FF[name], AA[name] = bs.f1(pred), bs.auc(score)
    r = {"F1": M.summ(FF[name]), "F1_final": M.summ(bs.f1(pred, sub.final.to_numpy())), "AUC": M.summ(AA[name])}
    r["P"], r["R"] = map(float, bs.prec_rec(pred))
    res["pronunciada"][name] = r
    print("covered:", f"{name:20s} F1 {r['F1']['est']:.3f} AUC {r['AUC']['est']:.3f} P {r['P']:.3f} R {r['R']:.3f}", flush=True)


for col in ("score", "prob"):
    v = pd.to_numeric(j[col][cov]).to_numpy()
    assert np.isfinite(v).all(), (col, np.isfinite(v).mean())
    p, _ = M.loso_predict(sub, -v, z0, z0)
    ev2(f"Pronunciada {col}", -v, p)
ev2("Pronunciada prob<0.5", -v, v < 0.5)
for k in M.CONFIGS:
    s_ = -sub[f"gop_{k}"].to_numpy()
    p, _ = M.loso_predict(sub, s_, sub[f"fd_{k}"].to_numpy(), sub[f"tol_{k}"].to_numpy(), -M.GRID)
    ev2(k, s_, p)
for a, b in (("Pronunciada score", "ZS"), ("Pronunciada score", "A"), ("B", "Pronunciada score")):
    res["pronunciada"][f"{a} - {b}"] = {"F1": M.summ(FF[a] - FF[b]), "AUC": M.summ(AA[a] - AA[b])}

res["diffs"] = {}
FB, AB = {k: boot.f1(v) for k, v in P.items()}, {k: boot.auc(v) for k, v in S.items()}
for a, b in [("B|audio", "ZS|audio"), ("ZS|audio+other-L1 prior", "ZS|audio"), ("B|audio+other-L1 prior", "B|audio"),
             ("ZS|audio+other-L1 prior", "B|audio"), ("A|audio+other-L1 prior", "A|audio"), ("ZS|audio+speechocean prior", "ZS|audio"),
             ("B|audio+other-L1 prior", "ZS|audio+other-L1 prior"), ("ZS|audio+other-L1 prior", "B|rule"),
             ("ZS|audio+other-L1 prior", "ZS|rule"), ("B|audio+other-L1 prior", "B|rule"), ("LV60|rule", "ZS|rule"),
             ("B|rule", "LV60|rule"), ("A|rule", "prior:L2-other-L1")]:
    if a in FB and b in FB:
        res["diffs"][f"{a} - {b}"] = {"F1": M.summ(FB[a] - FB[b]), "AUC": M.summ(AB[a] - AB[b])}
(OUT / "corpus-analyses.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("labels", "overlap")}, indent=1))
show = lambda d: {k: (f"{v['est']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]" if isinstance(v, dict) and "est" in v else show(v) if isinstance(v, dict) and k != "covered_by_speaker" else v) for k, v in d.items()}
print(json.dumps({k: show(res[k]) for k in ("overlap_gain", "diffs")}, indent=1))
print(json.dumps({k: show(v) for k, v in res["pronunciada"].items() if " - " in k}, indent=1), res["pronunciada"]["coverage"])
