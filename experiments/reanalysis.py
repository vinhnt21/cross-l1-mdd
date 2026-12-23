"""Re-analyse the per-phone L2-ARCTIC Vietnamese benchmark (zero-shot vs fine-tuned checkpoints).

Inputs are the per-phone detail CSVs written by apa_tier1.bench (one per configuration; rows are
aligned across configurations). The decision rule and the threshold search copy
apa_tier1/bench.py `_pred_phone` and `tune` (lines 269-288): a phone is predicted as an error when
it is not an accepted variant and (GOP < threshold or free decoding reports an error); the
threshold maximises F1 on the three non-held-out speakers over the grid -6..3 step 0.25.

Outputs (in OUT_DIR): reanalysis.json, reanalysis_categories.csv, reanalysis_speakers.csv

Usage: python reanalysis.py
"""
from __future__ import annotations

import importlib.metadata
import json
import platform

import numpy as np
import pandas as pd

import phone_categories as an
from paths import ORIGINAL, RESULTS

SEED = 20261217
B = int(__import__("os").environ.get("BOOT_B", 2000))
CONFIGS = {"zs": "wav2vec2-xlsr-53-espeak-cv-ft", "A": "A_best", "B": "B_best", "AB": "AB_best"}
SPEAKERS = ["HQTV", "PNV", "THV", "TLV"]
GRID = np.round(np.arange(-6, 3.01, 0.25), 2)
CATS = ["C: onset C", "C: other C", "C: other word-final C", "C: word-final /t d/ after V",
        "C: word-final /t d/ after C", "C: word-final /s z/ after V", "C: word-final /s z/ after C",
        "C: /θ ð/ any position", "V: vowel"]


def f1(pred, gold):
    tp = np.sum(pred & gold)
    fp = np.sum(pred & ~gold)
    fn = np.sum(~pred & gold)
    if tp == 0:
        return 0.0, (np.nan if tp + fp == 0 else 0.0), 0.0
    p, r = tp / (tp + fp), tp / (tp + fn)
    return 2 * p * r / (p + r), p, r


def auc(score, gold):
    """Mann-Whitney AUC with average ranks for ties (as apa_tier1.evaluate.auc)."""
    from scipy.stats import rankdata
    pos = gold.sum()
    neg = len(gold) - pos
    if pos == 0 or neg == 0:
        return np.nan
    r = rankdata(score)
    return (r[gold].sum() - pos * (pos + 1) / 2) / (pos * neg)


def predict(gop, fd, tol, thr):
    return ~tol & ((gop < thr) | fd)


def tune(gop, fd, tol, gold):
    return float(max(GRID, key=lambda t: f1(predict(gop, fd, tol, t), gold)[0]))


def diag_ok(d, phones_mod):
    """Correct diagnosis for a true detection (copy of the DA rule in bench.l2_metrics)."""
    ok = np.zeros(len(d), bool)
    for i, (g, m, per) in enumerate(zip(d.gold, d.machine, d.perceived)):
        if g == "D" and m == "D":
            ok[i] = True
        elif g == "S" and isinstance(m, str) and m.startswith("S:") and per in phones_mod.ARPABET_39 \
                and m[2:] in phones_mod.accepted_variants(per, None):
            ok[i] = True
    return ok


def main():
    out = RESULTS
    from apa_tier1 import phones as ph

    D = {k: pd.read_csv(ORIGINAL / f"l2arctic_detail_{v}.csv.gz") for k, v in CONFIGS.items()}
    base = D["zs"]
    for k, d in D.items():
        assert (d[["utt_id", "word", "phone", "gold"]].values == base[["utt_id", "word", "phone", "gold"]].values).all(), k
    # word index / in-word position from row order, then the phone categories used in phone_categories.py
    c = base[["utt_id", "speaker", "word", "phone", "gold"]].copy()
    c["word_index"] = c.groupby("utt_id")["word"].transform(lambda w: (w != w.shift()).cumsum()) - 1
    c["phone_pos"] = c.groupby(["utt_id", "word_index"]).cumcount()
    c = an.categorize(c.rename(columns={"phone": "ref_phone"}))
    cat = c["category"].to_numpy()
    gold = (base.gold != "C").to_numpy()
    spk = base.speaker.to_numpy()
    final = base.final_cons.to_numpy(bool)
    utt = base.utt_id.to_numpy()

    # ---------- LOSO thresholds and predictions
    thr, pred, score, dok, lab = {}, {}, {}, {}, {}
    for k, d in D.items():
        gop, fd, tol = d.gop.to_numpy(float), d.fd.to_numpy(bool), d.tol.to_numpy(bool)
        p = np.zeros(len(d), bool)
        thr[k] = {}
        for s in SPEAKERS:
            dev = spk != s
            t = tune(gop[dev], fd[dev], tol[dev], gold[dev])
            thr[k][s] = t
            p[~dev] = predict(gop[~dev], fd[~dev], tol[~dev], t)
        pred[k], score[k], dok[k] = p, -gop, diag_ok(d, ph)
        lab[k] = (d.machine != "C").to_numpy()

    def fold_metrics(k, idx_by_spk):
        rows = {}
        for s in SPEAKERS:
            i = idx_by_spk[s]
            g, p = gold[i], pred[k][i]
            F, P, R = f1(p, g)
            fi = i[final[i]]
            tr = p & g
            rows[s] = {"F1": F, "P": P, "R": R, "AUC": auc(score[k][i], g),
                       "F1_final": f1(pred[k][fi], gold[fi])[0], "AUC_final": auc(score[k][fi], gold[fi]),
                       "DA": dok[k][i][tr].mean() if tr.any() else np.nan,
                       # machine labels are assigned at the pipeline default threshold, so detections made only by the
                       # tuned threshold carry label "C"; DA_lab restricts DA to detections that have a diagnosis label
                       "DA_lab": dok[k][i][tr & lab[k][i]].mean() if (tr & lab[k][i]).any() else np.nan,
                       "lab_cov": (tr & lab[k][i]).sum() / max(tr.sum(), 1), "err_rate": g.mean()}
        return rows

    full_idx = {s: np.where(spk == s)[0] for s in SPEAKERS}
    point = {k: fold_metrics(k, full_idx) for k in CONFIGS}
    metrics = ["F1", "P", "R", "AUC", "F1_final", "AUC_final", "DA", "DA_lab", "lab_cov"]
    macro = {k: {m: float(np.mean([point[k][s][m] for s in SPEAKERS])) for m in metrics} for k in CONFIGS}

    # ---------- reproduction check against the benchmark's own aggregate
    cvm = pd.read_csv(ORIGINAL / "l2arctic_cv_mean.csv").set_index("config")
    repro = {}
    for k, v in CONFIGS.items():
        r = cvm.loc[v]
        repro[k] = {"F1": [macro[k]["F1"], float(r.MDD_F1)], "F1_final": [macro[k]["F1_final"], float(r.MDD_final_F1)],
                    "AUC": [macro[k]["AUC"], float(r.AUC_gop)], "DA": [macro[k]["DA"], float(r.DA)],
                    "P": [macro[k]["P"], float(r.MDD_P)], "R": [macro[k]["R"], float(r.MDD_R)]}

    # ---------- bootstrap: utterances resampled within each speaker, thresholds fixed
    rng = np.random.default_rng(SEED)
    utt_rows = {s: [np.where(utt == u)[0] for u in pd.unique(utt[spk == s])] for s in SPEAKERS}
    pairs = [("B", "zs"), ("A", "zs"), ("AB", "zs"), ("AB", "B"), ("B", "A")]
    bmac = {k: {m: [] for m in metrics} for k in CONFIGS}
    bcat = {(k, cc, m): [] for k in CONFIGS for cc in CATS for m in ("F1", "AUC", "R")}
    for _ in range(B):
        idx = {}
        for s in SPEAKERS:
            us = utt_rows[s]
            pick = rng.integers(0, len(us), len(us))
            idx[s] = np.concatenate([us[j] for j in pick])
        allidx = np.concatenate([idx[s] for s in SPEAKERS])
        for k in CONFIGS:
            fm = fold_metrics(k, idx)
            for m in metrics:
                bmac[k][m].append(np.nanmean([fm[s][m] for s in SPEAKERS]))
            for cc in CATS:
                j = allidx[cat[allidx] == cc]
                F, _, R = f1(pred[k][j], gold[j])
                bcat[(k, cc, "F1")].append(F)
                bcat[(k, cc, "R")].append(R)
                bcat[(k, cc, "AUC")].append(auc(score[k][j], gold[j]))

    def ci(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    macro_ci = {k: {m: ci(bmac[k][m]) for m in metrics} for k in CONFIGS}
    diffs = {}
    for a, b in pairs:
        diffs[f"{a}-{b}"] = {m: {"diff": macro[a][m] - macro[b][m],
                                 "ci": ci(np.asarray(bmac[a][m]) - np.asarray(bmac[b][m])),
                                 "share_draws_positive": float(np.mean(np.asarray(bmac[a][m]) > np.asarray(bmac[b][m])))}
                             for m in ("F1", "AUC", "F1_final", "DA", "DA_lab")}

    # ---------- per category (pooled over speakers, LOSO predictions)
    crow = []
    for cc in CATS:
        j = np.where(cat == cc)[0]
        for k in CONFIGS:
            F, P, R = f1(pred[k][j], gold[j])
            crow.append({"category": cc, "config": k, "n_phones": len(j), "gold_error_rate": gold[j].mean(),
                         "F1": F, "P": P, "R": R, "AUC": auc(score[k][j], gold[j]),
                         "F1_lo": ci(bcat[(k, cc, "F1")])[0], "F1_hi": ci(bcat[(k, cc, "F1")])[1],
                         "AUC_lo": ci(bcat[(k, cc, "AUC")])[0], "AUC_hi": ci(bcat[(k, cc, "AUC")])[1],
                         "R_lo": ci(bcat[(k, cc, "R")])[0], "R_hi": ci(bcat[(k, cc, "R")])[1]})
    cdf = pd.DataFrame(crow)
    # paired category differences B - zs with CI
    cat_diff = {}
    for cc in CATS:
        for m in ("F1", "AUC", "R"):
            a = np.asarray(bcat[("B", cc, m)])
            b = np.asarray(bcat[("zs", cc, m)])
            pa = cdf[(cdf.category == cc) & (cdf.config == "B")][m].item()
            pb = cdf[(cdf.category == cc) & (cdf.config == "zs")][m].item()
            cat_diff[f"{cc} | {m}"] = {"diff": pa - pb, "ci": ci(a - b)}

    # ---------- per speaker and thresholds
    srow = [{"speaker": s, "config": k, "threshold": thr[k][s], **point[k][s]} for k in CONFIGS for s in SPEAKERS]
    sdf = pd.DataFrame(srow)
    # threshold sensitivity: F1 at the best threshold for the held-out speaker (oracle) vs tuned
    oracle = {}
    for k, d in D.items():
        gop, fd, tol = d.gop.to_numpy(float), d.fd.to_numpy(bool), d.tol.to_numpy(bool)
        oracle[k] = {}
        for s in SPEAKERS:
            i = spk == s
            t = tune(gop[i], fd[i], tol[i], gold[i])
            oracle[k][s] = {"oracle_thr": t, "oracle_F1": f1(predict(gop[i], fd[i], tol[i], t), gold[i])[0],
                            "tuned_F1": point[k][s]["F1"]}
    # share of predicted errors coming from free decoding alone (GOP above threshold)
    fd_share = {}
    for k, d in D.items():
        gop, fd, tol = d.gop.to_numpy(float), d.fd.to_numpy(bool), d.tol.to_numpy(bool)
        t = np.array([thr[k][s] for s in spk])
        only_fd = pred[k] & fd & ~(gop < t)
        fd_share[k] = float(only_fd.sum() / max(pred[k].sum(), 1))

    res = {
        "seed": SEED, "B": B, "n_phones": int(len(base)), "n_utts": int(pd.unique(utt).size),
        "n_speakers": len(SPEAKERS), "gold_error_rate": float(gold.mean()),
        "n_tol": int(base.tol.sum()), "n_final_cons": int(final.sum()),
        "thresholds": thr, "macro": macro, "macro_ci": macro_ci, "reproduction": repro,
        "diffs": diffs, "category_diff_B_minus_zs": cat_diff, "oracle_threshold": oracle,
        "share_pred_from_free_decoding_only": fd_share,
        "versions": {"python": platform.python_version(),
                     **{p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy")}},
    }
    (out / "reanalysis.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    cdf.to_csv(out / "reanalysis_categories.csv", index=False)
    sdf.to_csv(out / "reanalysis_speakers.csv", index=False)
    print(json.dumps({"macro": macro, "reproduction": repro, "thresholds": thr, "fd_share": fd_share}, indent=1))


if __name__ == "__main__":
    main()
