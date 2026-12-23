"""Benchmark phone models on public learner corpora.

L2-ARCTIC (khuyến nghị chính: có 4 người Việt HQTV, PNV, THV, TLV; 150 câu/người chú giải tay):
    python -m apa_tier1.bench l2arctic --root /data/l2arctic --speakers HQTV PNV THV TLV \
        --models facebook/wav2vec2-xlsr-53-espeak-cv-ft facebook/wav2vec2-lv-60-espeak-cv-ft --out bench/
speechocean762 (Apache-2.0, tải thẳng từ Hugging Face; người học L1 tiếng Trung):
    python -m apa_tier1.bench speechocean --split test --limit 1000 --models ... --out bench/

Mỗi model chạy một lần, log-xác suất được lưu vào bench/cache/; sau đó chấm từng model đơn lẻ
và bản gộp (ensemble) mà không phải chạy lại GPU. Kết quả: bench/<dataset>_summary.csv.

Chỉ số (L2-ARCTIC):
  PER        tỉ lệ lỗi âm vị của giải mã tự do so với âm NGƯỜI CHẤM NGHE ĐƯỢC
             (đo trực tiếp "máy có nghe đúng cái người học thực sự nói không"; thấp hơn = tốt hơn)
  MDD P/R/F1 phát hiện âm bị thay/bỏ (định nghĩa TA/FR/FA/TR chuẩn của bài toán MDD).
             Báo 3 dòng: tất cả người; người test với ngưỡng mặc định; người test với ngưỡng
             chọn trên người dev (mặc định dev = HQTV+PNV+THV, test = TLV).
  DA         độ chính xác chẩn đoán: trong các lỗi bắt đúng, máy đoán đúng âm thay thế bao nhiêu
  AUC_gop    điểm GOP tách âm sai khỏi âm đúng tốt đến đâu (không phụ thuộc ngưỡng)
  INS P/R/F1 phát hiện âm thêm vào (schwa, /s/ thừa ...) theo từng khe
  *_final    cùng chỉ số nhưng chỉ tính phụ âm cuối từ
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from .phones import ARPABET_39, CLASS_ID, VOWELS, accepted_variants
from .pipeline import _append_csv, score_utterance
from .scoring import Config

# ---------------------------------------------------------------- TextGrid


def read_textgrid(path) -> dict[str, list[tuple[float, float, str]]]:
    """Đọc TextGrid dạng dài hoặc dạng ngắn (chỉ IntervalTier)."""
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        txt = raw.decode("utf-16")
    else:
        txt = raw.decode("utf-8-sig", errors="replace")
    txt = re.sub(r"\[\s*\d*\s*\]", "", txt)                  # bỏ item [1], intervals [3]
    toks = re.findall(r'"((?:[^"]|"")*)"|(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)', txt)
    vals = [t[0].replace('""', '"') if t[1] == "" else float(t[1]) for t in toks]
    it = iter(vals[2:])                                        # bỏ "ooTextFile" "TextGrid"
    next(it), next(it)                                         # xmin xmax
    n_tiers = int(next(it))
    tiers = {}
    for _ in range(n_tiers):
        cls, name = next(it), next(it)
        next(it), next(it)
        n = int(next(it))
        iv = []
        for _ in range(n):
            a, b = next(it), next(it)
            lab = next(it) if cls == "IntervalTier" else None
            if cls != "IntervalTier":                          # TextTier: (time, mark)
                lab = b
                b = a
            iv.append((float(a), float(b), str(lab)))
        tiers[str(name).strip().lower()] = iv
    return tiers


# ---------------------------------------------------------------- L2-ARCTIC

_ALIAS = {"AX": "AH", "IX": "IH", "AXR": "ER", "UX": "UW", "EL": "L", "EM": "M", "EN": "N"}


def _ph(x: str) -> str:
    p = re.sub(r"[\d*\s]", "", x).upper()
    return _ALIAS.get(p, p)


def parse_l2arctic(tg_path):
    """-> prons [(từ, [âm chuẩn])], gold_phones [{word_index,pos,canon,label,perceived}],
          gold_ins {(word_index, after_pos): [âm thêm]}, perceived_seq [âm nghe được | '*']"""
    tiers = read_textgrid(tg_path)
    words = [(a, b, w.strip()) for a, b, w in tiers["words"] if w.strip() and w.strip().lower() not in ("sil", "sp", "spn")]
    phones = [(a, b, p.strip()) for a, b, p in tiers.get("phones") or tiers.get("ref") or [] if p.strip()]
    prons, gold, ins, perceived = [(w, []) for _, _, w in words], [], {}, []
    last = (0, -1)
    for a, b, lab in phones:
        parts = [x.strip() for x in lab.split(",")]
        mid = (a + b) / 2
        wi = next((k for k, (wa, wb, _) in enumerate(words) if wa <= mid < wb), None)
        if len(parts) >= 3:
            cpl, ppl, typ = _ph(parts[0]), _ph(parts[1]), parts[2].strip().lower()[:1]
        else:
            cpl, ppl, typ = _ph(parts[0]), _ph(parts[0]), "c"
        if typ == "a" or (cpl in ("SIL", "SP", "") and typ != "c"):
            p = ppl if ppl in ARPABET_39 else "*"
            ins.setdefault(last, []).append(p)
            perceived.append(p)
            continue
        if cpl in ("SIL", "SP", "SPN", "") or wi is None or cpl not in ARPABET_39:
            continue
        pos = len(prons[wi][1])
        st = re.findall(r"[0-2]", parts[0])
        prons[wi][1].append(cpl + (st[0] if st and cpl in VOWELS else ""))
        if typ == "s":
            label = "S"
            perceived.append(ppl if ppl in ARPABET_39 else "*")
        elif typ == "d":
            label = "D"
        else:
            label = "C"
            perceived.append(cpl)
        gold.append(dict(word_index=wi, pos=pos, canon=cpl, label=label,
                         perceived=ppl if label == "S" else ("" if label == "D" else cpl)))
        last = (wi, pos)
    return prons, gold, ins, perceived


def l2arctic_items(root, speakers):
    root = Path(root)
    for spk in speakers:
        d = root / spk
        if not d.exists():
            raise FileNotFoundError(f"Không thấy thư mục {d}")
        for tg in sorted((d / "annotation").glob("*.TextGrid")):
            wav = d / "wav" / (tg.stem + ".wav")
            if wav.exists():
                yield dict(utt_id=f"{spk}_{tg.stem}", speaker=spk, audio=str(wav), tg=str(tg))


# ---------------------------------------------------------------- speechocean762

def speechocean_items(split="test", limit=None, local=None):
    from datasets import Audio, load_dataset
    ds = load_dataset(local or "mispeech/speechocean762", split=split)
    ds = ds.cast_column("audio", Audio(decode=False))
    for k, ex in enumerate(ds):
        if limit and k >= limit:
            break
        prons, gold = [], []
        ok = True
        for wi, w in enumerate(ex["words"]):
            ph = [re.sub(r"\d", "", p).upper() for p in w["phones"]]
            if any(p not in ARPABET_39 for p in ph):
                ok = False
            prons.append((w["text"], ph))
            for pos, (p, acc) in enumerate(zip(ph, w["phones-accuracy"])):
                gold.append(dict(word_index=wi, pos=pos, canon=p, acc=float(acc)))
        if not ok:
            continue
        a = ex["audio"]
        yield dict(utt_id=f"so_{split}_{k}", audio_bytes=a.get("bytes"), audio=a.get("path"),
                   prons=prons, gold=gold, word_acc=[w["accuracy"] for w in ex["words"]],
                   utt_acc=ex["accuracy"], text=ex["text"])


# ---------------------------------------------------------------- chạy model, cache

def slug(name: str) -> str:
    """Tên ngắn cho model: tên trên Hub giữ phần cuối; checkpoint cục bộ (…/ckpt_A/best) giữ 2 cấp
    cuối để hai checkpoint khác nhau không trùng tên cache."""
    parts = name.rstrip("/").split("/")
    keep = parts[-2:] if Path(name).exists() and len(parts) >= 2 else parts[-1:]
    return re.sub(r"[^A-Za-z0-9_.-]", "_", "_".join(keep))


def cache_logps(items, models, cache: Path, device=None):
    from .acoustic import PhoneModel, load_audio, load_audio_bytes
    for name in models:
        d = cache / slug(name)
        d.mkdir(parents=True, exist_ok=True)
        todo = [it for it in items if not (d / f"{it['utt_id']}.npz").exists()]
        if not todo:
            continue
        m = PhoneModel(name, device)
        (d / "mapping.txt").write_text(m.mapping_report(), encoding="utf-8")
        print(m.mapping_report())
        for k, it in enumerate(todo):
            wav = load_audio_bytes(it["audio_bytes"]) if it.get("audio_bytes") else load_audio(it["audio"])
            lp, vlp = m.class_logprobs(wav)
            np.savez_compressed(d / f"{it['utt_id']}.npz", logp=lp.astype(np.float32),
                                frame_s=m.ratio / 16000, ipa=m.raw_ipa(vlp))
            if k % 100 == 0:
                print(f"  [{slug(name)}] {k}/{len(todo)}")
        del m


def load_logp(cache: Path, model_names, utt_id, weights=None):
    from .acoustic import ensemble
    zs = [np.load(cache / slug(n) / f"{utt_id}.npz") for n in model_names]
    lps = [z["logp"].astype(np.float64) for z in zs]
    lp = lps[0] if len(lps) == 1 else ensemble(lps, weights)
    return lp, float(zs[0]["frame_s"])


# ---------------------------------------------------------------- chỉ số

def lev(ref, hyp, eq):
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + (0 if eq(ref[i - 1], hyp[j - 1]) else 1),
                          D[i - 1, j] + 1, D[i, j - 1] + 1)
    return int(D[n, m])


def _eq(r, h):
    return r == "*" or h in accepted_variants(r, None)


def _auc(scores, labels):
    from .evaluate import auc
    return auc(scores, [int(x) for x in labels])


def prf(pred, gold):
    pred, gold = np.asarray(pred, bool), np.asarray(gold, bool)
    TR, FR, FA = (pred & gold).sum(), (pred & ~gold).sum(), (~pred & gold).sum()
    P = TR / (TR + FR) if TR + FR else float("nan")
    R = TR / (TR + FA) if TR + FA else float("nan")
    F = 2 * P * R / (P + R) if TR else 0.0
    return float(P), float(R), float(F)


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or x[ok].std() == 0 or y[ok].std() == 0:
        return float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


# ---------------------------------------------------------------- đánh giá

def collect_l2arctic(items, cache, config_models, cfg, weights=None):
    P_rows, I_rows, U_rows = [], [], []
    for it in items:
        prons, gold, gold_ins, perceived = parse_l2arctic(it["tg"])
        lp, fs = load_logp(cache, config_models, it["utt_id"], weights)
        try:
            utt, wr, pr, ir, _ = score_utterance(lp, "", None, cfg, fs, {"utt_id": it["utt_id"]}, prons=prons)
        except Exception as e:
            print(f"[bỏ qua] {it['utt_id']}: {e}")
            continue
        U_rows.append(dict(utt_id=it["utt_id"], speaker=it["speaker"], n=len(perceived),
                           err=lev(perceived, utt["free_decode"].split(), _eq)))
        gmap = {(g["word_index"], g["pos"]): g for g in gold}
        n_in_word = {wi: len(p) for wi, (_, p) in enumerate(prons)}
        for p in pr:
            g = gmap.get((p["word_index"], p["phone_pos"]))
            if g is None:
                continue
            final_cons = p["phone_pos"] == n_in_word[p["word_index"]] - 1 and p["ref_phone"] not in VOWELS
            P_rows.append(dict(utt_id=it["utt_id"], speaker=it["speaker"], word=p["word"], phone=p["ref_phone"],
                               gold=g["label"], perceived=g["perceived"], machine=p["machine_label"],
                               flag=p["flag_level"], gop=p["gop"], fd=p["fd_label"] != "C",
                               tol=bool(p["tolerance"]), final_cons=final_cons))
        for x in ir:
            key = (x["word_index"], x["after_pos"])
            I_rows.append(dict(utt_id=it["utt_id"], speaker=it["speaker"], gold=key in gold_ins,
                               gold_ph=" ".join(gold_ins.get(key, [])), machine=x["machine_label"],
                               flag=x["flag_level"], fd=bool(x["fd_inserted"]),
                               score=x["ins_score"] if x["ins_score"] != "" else -1e9))
    return P_rows, I_rows, U_rows


def _pred_phone(r, thr):
    """thr=None: dùng flag của pipeline; thr=số: báo lỗi nếu gop<thr hoặc giải mã tự do báo."""
    if thr is None:
        return r["flag"] >= 1
    return not r["tol"] and (r["gop"] < thr or r["fd"])


def _pred_ins(r, thr):
    return r["flag"] >= 1 if thr is None else (r["score"] > thr or r["fd"])


def tune(P_rows, I_rows):
    """Chọn ngưỡng tối đa F1 — CHỈ dùng trên tập dev."""
    gold = [r["gold"] != "C" for r in P_rows]
    tg = max(np.round(np.arange(-6, 3.01, 0.25), 2),
             key=lambda t: prf([_pred_phone(r, t) for r in P_rows], gold)[2])
    goldi = [r["gold"] for r in I_rows]
    ti = max(np.round(np.arange(-3, 6.01, 0.25), 2),
             key=lambda t: prf([_pred_ins(r, t) for r in I_rows], goldi)[2]) if any(goldi) else 1.0
    return float(tg), float(ti)


def l2_metrics(P_rows, I_rows, U_rows, thr_g=None, thr_i=None):
    res = {"n_utt": len(U_rows), "n_phones": len(P_rows),
           "PER": round(sum(u["err"] for u in U_rows) / max(sum(u["n"] for u in U_rows), 1), 4)}
    for tag, rows in (("", P_rows), ("_final", [r for r in P_rows if r["final_cons"]])):
        if not rows:
            continue
        gold_err = [r["gold"] != "C" for r in rows]
        P, R, F = prf([_pred_phone(r, thr_g) for r in rows], gold_err)
        res.update({f"MDD{tag}_P": round(P, 3), f"MDD{tag}_R": round(R, 3), f"MDD{tag}_F1": round(F, 3)})
        if thr_g is None:
            res[f"MDD{tag}_F1@strong"] = round(prf([r["flag"] >= 2 for r in rows], gold_err)[2], 3)
        res[f"AUC_gop{tag}"] = round(_auc([-r["gop"] for r in rows], gold_err), 3)
        res[f"err_rate{tag}"] = round(float(np.mean(gold_err)), 3)
    tr = [r for r in P_rows if r["gold"] != "C" and _pred_phone(r, thr_g)]
    ok = 0
    for r in tr:
        m = r["machine"]
        if r["gold"] == "D" and m == "D":
            ok += 1
        elif r["gold"] == "S" and m.startswith("S:") and r["perceived"] in ARPABET_39 \
                and m[2:] in accepted_variants(r["perceived"], None):
            ok += 1
    res["DA"] = round(ok / max(len(tr), 1), 3)
    if I_rows:
        goldi = [r["gold"] for r in I_rows]
        P, R, F = prf([_pred_ins(r, thr_i) for r in I_rows], goldi)
        res.update({"INS_P": round(P, 3), "INS_R": round(R, 3), "INS_F1": round(F, 3)})
        res["AUC_ins"] = round(_auc([r["score"] for r in I_rows], goldi), 3)
        res["n_ins_gold"] = int(sum(goldi))
    return res


def eval_l2arctic(items, cache, config_models, cfg, weights=None, detail_path=None):
    P_rows, I_rows, U_rows = collect_l2arctic(items, cache, config_models, cfg, weights)
    if detail_path:
        Path(detail_path).unlink(missing_ok=True)
        _append_csv(Path(detail_path), P_rows)
    return l2_metrics(P_rows, I_rows, U_rows)


def eval_speechocean(items, cache, config_models, cfg, weights=None, err_thr=1.0, detail_path=None):
    ph_gop, ph_acc, w_s, w_a, u_s, u_a, flags = [], [], [], [], [], [], []
    rows = []
    for it in items:
        lp, fs = load_logp(cache, config_models, it["utt_id"], weights)
        try:
            utt, wr, pr, ir, _ = score_utterance(lp, it["text"], None, cfg, fs, {"utt_id": it["utt_id"]}, prons=it["prons"])
        except Exception as e:
            print(f"[bỏ qua] {it['utt_id']}: {e}")
            continue
        gmap = {(g["word_index"], g["pos"]): g["acc"] for g in it["gold"]}
        for p in pr:
            acc = gmap.get((p["word_index"], p["phone_pos"]))
            if acc is None:
                continue
            ph_gop.append(p["gop"]); ph_acc.append(acc); flags.append(p["flag_level"])
            rows.append(dict(utt_id=it["utt_id"], word=p["word"], phone=p["ref_phone"], acc=acc,
                             gop=p["gop"], flag=p["flag_level"], machine=p["machine_label"]))
        for w in wr:
            if w.get("word_score", "") != "":
                w_s.append(w["word_score"]); w_a.append(it["word_acc"][w["word_index"]])
        if utt["utt_score"] != "":
            u_s.append(utt["utt_score"]); u_a.append(it["utt_acc"])
    if detail_path:
        Path(detail_path).unlink(missing_ok=True)
        _append_csv(Path(detail_path), rows)
    gold_err = [a < err_thr for a in ph_acc]
    res = {"n_utt": len(u_s), "n_phones": len(ph_acc),
           "PCC_phone": round(pearson(ph_gop, ph_acc), 3),
           "PCC_word": round(pearson(w_s, w_a), 3), "PCC_utt": round(pearson(u_s, u_a), 3),
           "AUC_gop": round(_auc([-g for g in ph_gop], gold_err), 3),
           "err_rate": round(float(np.mean(gold_err)), 3)}
    for lvl in (1, 2):
        P, R, F = prf([f >= lvl for f in flags], gold_err)
        res.update({f"MDD_P@{lvl}": round(P, 3), f"MDD_R@{lvl}": round(R, 3), f"MDD_F1@{lvl}": round(F, 3)})
    return res


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["l2arctic", "speechocean"])
    ap.add_argument("--root", help="thư mục L2-ARCTIC (chứa HQTV/, PNV/ ...)")
    ap.add_argument("--speakers", nargs="+", default=["HQTV", "PNV", "THV", "TLV"])
    ap.add_argument("--test-speakers", nargs="*", default=["TLV"],
                    help="L2-ARCTIC: chỉnh ngưỡng trên các người còn lại (dev), báo kết quả trên nhóm này")
    ap.add_argument("--split", default="test")
    ap.add_argument("--local", help="đường dẫn speechocean762 đã tải về (thay cho Hub)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default="bench")
    ap.add_argument("--cache", help="thư mục cache log-xác suất dùng chung giữa nhiều lượt đánh giá")
    ap.add_argument("--detail-dir", help="thư mục lưu CSV chi tiết; dùng chung để tránh sao chép giữa các fold")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-ensemble", action="store_true")
    ap.add_argument("--gop-thr", type=float, default=-1.0)
    ap.add_argument("--ins-thr", type=float, default=1.0)
    a = ap.parse_args(argv)
    a.models = list(dict.fromkeys(a.models))
    out = Path(a.out)
    cache = Path(a.cache) if a.cache else out / "cache"
    detail_dir = Path(a.detail_dir) if a.detail_dir else out
    detail_dir.mkdir(parents=True, exist_ok=True)
    items = list(l2arctic_items(a.root, a.speakers) if a.dataset == "l2arctic"
                 else speechocean_items(a.split, a.limit, a.local))
    if a.dataset == "l2arctic" and a.limit:
        items = items[: a.limit]
    print(f"{len(items)} bản ghi")
    cache_logps(items, a.models, cache, a.device)
    configs = [[m] for m in a.models]
    if len(a.models) > 1 and not a.no_ensemble:
        configs.append(list(a.models))
    cfg = Config(gop_thr=a.gop_thr, ins_thr=a.ins_thr)
    summary = []
    for conf in configs:
        name = " + ".join(slug(m) for m in conf)
        det = detail_dir / f"{a.dataset}_detail_{'+'.join(slug(m) for m in conf)}.csv"
        if a.dataset == "speechocean":
            res = eval_speechocean(items, cache, conf, cfg, detail_path=det)
            summary.append({"config": name, **res})
            print(f"\n== {name}\n" + "  ".join(f"{k}={v}" for k, v in res.items()))
            continue
        P, I, U = collect_l2arctic(items, cache, conf, cfg)
        det.unlink(missing_ok=True)
        _append_csv(det, P)
        test = set(a.test_speakers or []) & set(a.speakers)
        dev = [x for x in a.speakers if x not in test]
        sub = lambda rows, spk: [r for r in rows if r["speaker"] in spk]  # noqa: E731
        runs = [("tất cả · ngưỡng mặc định", a.speakers, None, None)]
        if test and dev:
            tg, ti = tune(sub(P, dev), sub(I, dev))
            t = "+".join(sorted(test))
            runs += [(f"test {t} · ngưỡng mặc định", test, None, None),
                     (f"test {t} · ngưỡng chỉnh trên dev (gop<{tg}, ins>{ti})", test, tg, ti)]
        for label, spk, tg, ti in runs:
            res = l2_metrics(sub(P, spk), sub(I, spk), sub(U, spk), tg, ti)
            summary.append({"config": name, "eval": label, **res})
            print(f"\n== {name} · {label}\n" + "  ".join(f"{k}={v}" for k, v in res.items()))
    path = out / f"{a.dataset}_summary.csv"
    keys = list(dict.fromkeys(k for r in summary for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    print(f"\nĐã ghi {path}")


if __name__ == "__main__":
    main()
