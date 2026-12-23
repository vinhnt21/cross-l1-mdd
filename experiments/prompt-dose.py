"""Full-size model B: is its gain over ZS larger on prompts that more training speakers read?

Usage: python prompt-dose.py   -> prompt-dose.json
"""
import json

import numpy as np

import mddlib as M

from apa_tier1.finetune import L2_DEV_DEFAULT  # noqa: E402

df = M.load_records()
g = df.err.to_numpy()
L2 = M.DATA / "l2arctic"
readers = {}
for d in L2.iterdir():
    if d.name not in M.SPK and d.name not in L2_DEV_DEFAULT:
        for t in (d / "annotation").glob("*.TextGrid"):
            readers[t.stem] = readers.get(t.stem, 0) + 1
n = df.prompt.map(readers).to_numpy()
boot = M.Boot(df)
import pandas as pd  # noqa: E402

sysm = {k: [(df[f"gop_{k}"].to_numpy(), df[f"fd_{k}"].to_numpy(), df[f"tol_{k}"].to_numpy())] for k in ("ZS", "A", "B", "AB")}
for c in ("disjoint", "overlap", "disjoint-canon"):
    for s in (13, 14, 15):
        f = M.LOCAL / f"{c}-s{s}.csv.gz"
        if f.exists() and (M.LOCAL / f"{c}-s{s}.json").exists():
            d = pd.read_csv(f, keep_default_na=False)
            assert (d[["utt_id", "phone", "gold"]].values == df[["utt_id", "phone", "gold"]].values).all()
            b = lambda x: (d[x].astype(str) == "True").to_numpy()
            sysm.setdefault(c, []).append((d.gop.to_numpy(float), b("fd"), b("tol")))
few, many = n < 12, n >= 12
res = {"groups": {k: dict(prompts=int(df[m].prompt.nunique()), readers=[int(n[m].min()), int(n[m].max())], phones=int(m.sum()),
                          err=float(g[m].mean())) for k, m in (("few", few), ("many", many))}}
V = {}
for k, runs in sysm.items():
    acc = []
    for gop, fd, tol in runs:
        p = M.loso_predict(df, -gop, fd, tol, -M.GRID)[0]
        acc.append([[boot.f1(p, m), boot.auc(-gop, m)] for m in (few, many)])
    V[k] = np.mean(acc, 0)  # [group, metric, speaker, boot]


def show(name, a):
    res[name] = {m: M.summ(a[i]) for i, m in enumerate(("F1", "AUC"))}
    print(f"{name:34s}", *[f"{m} {res[name][m]['est']:+.3f} [{res[name][m]['lo']:+.3f},{res[name][m]['hi']:+.3f}]" for m in ("F1", "AUC")])


D = {k: V[k] - V["ZS"] for k in V if k != "ZS"}
for k, d in D.items():
    show(f"{k}: gain few", d[0]), show(f"{k}: gain many", d[1]), show(f"{k}: many - few", d[1] - d[0])
for a, b in (("B", "disjoint"), ("AB", "disjoint"), ("overlap", "disjoint"), ("B", "A")):
    if a in D and b in D:
        show(f"DiD {a} vs {b}", (D[a][1] - D[a][0]) - (D[b][1] - D[b][0]))
print(res["groups"])
(M.RESULTS / "prompt-dose.json").write_text(json.dumps(res, indent=1))
