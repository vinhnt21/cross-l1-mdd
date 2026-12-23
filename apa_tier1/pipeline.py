"""Tầng 1 · Máy: chấm toàn bộ bản thu, xuất ứng viên lỗi theo âm, theo từ, theo bản thu.

Cách dùng (một file):
    python -m apa_tier1.pipeline --audio sv01_A1.webm --text "Page one of the notes..." --out out/

Cách dùng (cả lô, file CSV có cột utt_id,audio_path,transcript[,speaker_id,passage_id]):
    python -m apa_tier1.pipeline --manifest manifest.csv --out out/ \
        --models facebook/wav2vec2-xlsr-53-espeak-cv-ft facebook/wav2vec2-lv-60-espeak-cv-ft
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from .ctc import forward_ll, target_emissions
from .g2p import Lexicon, RefPhone, build_reference, flatten
from .phones import CLASSES
from .scoring import Config, accent_tolerance, free_decode_ops, gop_features, ref_targets
from .textgrid import write_textgrid

SR = 16000
VARIANT_MARGIN = 0.5


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def choose_variants(logp, words, cfg: Config):
    """Với từ có nhiều cách đọc trong CMUdict (and: /ən/ ~ /ænd/), chọn cách khớp audio nhất.

    Mỗi cách đọc được phép kèm tối đa 2 âm chèn kiểu epenthesis (schwa, /ɪ/, /s/, /z/) ở
    ranh giới từ, để âm thừa của từ bên cạnh không bị dạng nhược "nuốt" mất.
    """
    multi = [w for w in words if len(w.variants) > 1]
    if not multi:
        return
    from itertools import product

    from .ctc import boundaries, viterbi_align
    from .phones import CLASS_ID
    ref = flatten(words)
    tg = ref_targets(ref)
    blank = logp[:, 0]
    seg, _ = viterbi_align(target_emissions(logp, tg), blank, tg)
    bnd = boundaries(seg, logp.shape[0])
    eps = [(CLASS_ID[c],) for c in cfg.insert_candidates]
    ins_opts = [[]] + [[e] for e in eps] + [list(x) for x in product(eps, repeat=2) if x[0] != x[1]]
    for w in multi:
        idx = [k for k, r in enumerate(ref) if r.word_index == w.index]
        a, b = max(0, idx[0] - 2), min(len(ref) - 1, idx[-1] + 2)
        fr0, fr1 = bnd[a, 0], bnd[b, 1]
        E_cache = {}

        def ll(seq):
            key = tuple(seq)
            if key not in E_cache:
                E_cache[key] = forward_ll(target_emissions(logp[fr0:fr1], seq), blank[fr0:fr1], seq)
            return E_cache[key]

        lo, hi = ref[a].word_index, ref[b].word_index
        scores = []
        for vi in range(len(w.variants)):
            w.chosen = vi
            before = ref_targets([r for r in flatten(words) if lo <= r.word_index < w.index])
            this = ref_targets([r for r in flatten(words) if r.word_index == w.index])
            after = ref_targets([r for r in flatten(words) if w.index < r.word_index <= hi])
            best = -1e30
            for pre in ins_opts:
                for post in ins_opts[:1 + len(eps)]:
                    best = max(best, ll(before + pre + this + post + after))
            scores.append(best)
        best_v = 0  # biến thể 0 (CMUdict) được ưu tiên trừ khi kém rõ rệt
        for vi in range(1, len(scores)):
            if scores[vi] > scores[best_v] + VARIANT_MARGIN:
                best_v = vi
        w.chosen = best_v


def score_utterance(logp: np.ndarray, transcript: str, lex: Lexicon | None, cfg: Config,
                    frame_s: float = 0.02, meta: dict | None = None,
                    prons: list[tuple[str, list[str]]] | None = None):
    """prons: [(từ, [ARPAbet...]), ...] -> dùng đúng phiên âm chuẩn cho sẵn (bộ dữ liệu có
    nhãn như L2-ARCTIC, speechocean762), bỏ qua tra từ điển và bước chọn biến thể."""
    meta = dict(meta or {})
    if prons is not None:
        from .g2p import RefWord
        words = [RefWord(index=i, text=w, variants=[list(p)] if p else []) for i, (w, p) in enumerate(prons)]
        oov = [w for w, p in prons if not p]
    else:
        words, oov = build_reference(transcript, lex)
        choose_variants(logp, words, cfg)
    ref: list[RefPhone] = flatten(words)
    if not ref:
        raise ValueError("Không có âm vị chuẩn (văn bản rỗng hoặc toàn từ ngoài từ điển)")
    ph, gaps, align_q, seg = gop_features(logp, ref, cfg)
    fd, fd_ins, hyp = free_decode_ops(logp, ref)

    phone_rows, ins_rows = [], []
    for i, r in enumerate(ref):
        g = ph[i]
        gop_flag = g["gop"] < cfg.gop_thr
        gop_label = ("D" if g["gop_alt"] == "<del>" else f"S:{g['gop_alt']}") if gop_flag else "C"
        fd_op, fd_heard = fd[i]
        fd_flag = fd_op in ("S", "D")
        fd_label = {"C": "C", "D": "D", "S": f"S:{fd_heard}"}[fd_op]
        label = gop_label if gop_flag else fd_label
        level = int(gop_flag) + int(fd_flag)
        tol = accent_tolerance(ref, i, label[0]) if level else None
        if tol:
            level, label = 0, "C"
        phone_rows.append({
            **meta, "word_index": r.word_index, "word": words[r.word_index].text,
            "phone_pos": r.pos_in_word, "ref_phone": r.phone,
            "stress": "" if r.stress is None else r.stress,
            "start_s": round(g["start"] * frame_s, 3), "end_s": round(g["end"] * frame_s, 3),
            "gop": round(g["gop"], 3), "gop_alt": g["gop_alt"],
            "lpp": round(g["lpp"], 3), "lpr": round(g["lpr"], 3),
            "gop_label": gop_label, "fd_label": fd_label,
            "flag_level": level, "machine_label": label, "tolerance": tol or "",
            "phone_score": round(100 * _sig(g["gop"]), 1),
        })
    for i, r in enumerate(ref):
        gp = gaps[i]
        fdi = fd_ins.get(i, [])
        gop_flag = gp["ins"] > cfg.ins_thr
        level = int(gop_flag) + int(bool(fdi))
        nxt = ref[i + 1] if i + 1 < len(ref) else None
        where = ("word_final" if nxt is None or nxt.word_index != r.word_index else "word_internal")
        ins_rows.append({
            **meta, "word_index": r.word_index, "word": words[r.word_index].text,
            "after_phone": r.phone, "after_pos": r.pos_in_word, "where": where,
            "ins_score": round(gp["ins"], 3), "ins_phone": gp["ins_phone"] or "",
            "fd_inserted": " ".join(fdi), "flag_level": level,
            "machine_label": (f"I:{gp['ins_phone']}" if gop_flag else
                              (f"I:{' '.join(fdi)}" if fdi else "")),
        })
    if -1 in fd_ins:  # âm thừa trước âm đầu tiên
        ins_rows.insert(0, {**meta, "word_index": 0, "word": words[0].text, "after_phone": "<start>",
                            "after_pos": -1, "where": "utt_initial", "ins_score": "", "ins_phone": "",
                            "fd_inserted": " ".join(fd_ins[-1]), "flag_level": 1,
                            "machine_label": f"I:{' '.join(fd_ins[-1])}"})

    # tổng hợp theo từ
    word_rows = []
    for w in words:
        prs = [p for p in phone_rows if p["word_index"] == w.index]
        ins = [x for x in ins_rows if x["word_index"] == w.index]
        if not prs:
            word_rows.append({**meta, "word_index": w.index, "word": w.text, "pron": "", "oov": 1})
            continue
        ins_scores = [x["ins_score"] for x in ins if x["ins_score"] != ""]
        labels = [f"{p['machine_label']}@{p['phone_pos']}" for p in prs if p["flag_level"]]
        labels += [f"{x['machine_label']}@after{x['after_pos']}" for x in ins if x["flag_level"]]
        pen = 1.0 - max([_sig(s) for s in ins_scores], default=0.0) * 0.5
        word_rows.append({
            **meta, "word_index": w.index, "word": w.text,
            "pron": " ".join(w.variants[w.chosen]), "oov": 0,
            "start_s": prs[0]["start_s"], "end_s": prs[-1]["end_s"],
            "min_gop": min(p["gop"] for p in prs),
            "max_ins": max(ins_scores, default=""),
            "n_flag_strong": sum(p["flag_level"] == 2 for p in prs) + sum(x["flag_level"] == 2 for x in ins),
            "n_flag_any": sum(p["flag_level"] > 0 for p in prs) + sum(x["flag_level"] > 0 for x in ins),
            "machine_labels": "; ".join(labels),
            "word_score": round(float(np.mean([p["phone_score"] for p in prs])) * pen, 1),
        })
    scored = [w for w in word_rows if not w.get("oov")]
    utt = {
        **meta, "duration_s": round(logp.shape[0] * frame_s, 2),
        "align_quality": round(align_q, 3), "n_words": len(words), "oov": " ".join(oov),
        "n_phones": len(ref),
        "phone_flag_rate": round(float(np.mean([p["flag_level"] > 0 for p in phone_rows])), 4),
        "utt_score": round(float(np.mean([w["word_score"] for w in scored])), 1) if scored else "",
        "free_decode": " ".join(CLASSES[c] for c, _, _ in hyp),
    }
    tiers = dict(words=[(w["start_s"], w["end_s"], w["word"]) for w in scored],
                 ref=[(p["start_s"], p["end_s"], p["ref_phone"]) for p in phone_rows],
                 machine=[(p["start_s"], p["end_s"], p["machine_label"]) for p in phone_rows if p["flag_level"]],
                 free=[(s * frame_s, (e + 1) * frame_s, CLASSES[c]) for c, s, e in hyp])
    return utt, word_rows, phone_rows, ins_rows, tiers


def _append_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    new = not path.exists()
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest")
    ap.add_argument("--audio")
    ap.add_argument("--text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--lexicon", help="file từ điển bổ sung: TỪ PH1 PH2 ...")
    ap.add_argument("--device", default=None)
    ap.add_argument("--gop-thr", type=float, default=0.0)
    ap.add_argument("--ins-thr", type=float, default=0.0)
    ap.add_argument("--save-logp", action="store_true", help="lưu ma trận log-xác suất (.npz) để chỉnh ngưỡng không cần chạy lại GPU")
    a = ap.parse_args(argv)

    from .acoustic import DEFAULT_MODELS, PhoneModel, ensemble, load_audio
    out = Path(a.out)
    (out / "textgrid").mkdir(parents=True, exist_ok=True)
    if a.manifest:
        with open(a.manifest, encoding="utf-8-sig") as f:
            items = list(csv.DictReader(f))
    elif a.audio and a.text:
        items = [{"utt_id": Path(a.audio).stem, "audio_path": a.audio, "transcript": a.text}]
    else:
        ap.error("cần --manifest hoặc --audio + --text")

    lex = Lexicon(a.lexicon)
    cfg = Config(gop_thr=a.gop_thr, ins_thr=a.ins_thr)
    models = [PhoneModel(m, a.device) for m in (a.models or DEFAULT_MODELS)]
    with (out / "model_mapping.txt").open("w", encoding="utf-8") as f:
        for m in models:
            rep = m.mapping_report()
            print(rep)
            f.write(rep + "\n")
    done = set()
    if (out / "utterances.csv").exists():
        with open(out / "utterances.csv", encoding="utf-8") as f:
            done = {r["utt_id"] for r in csv.DictReader(f)}
    for it in items:
        uid = it["utt_id"]
        if uid in done:
            continue
        t0 = time.time()
        try:
            wav = load_audio(it["audio_path"])
            lps, raws = [], {}
            for m in models:
                lp, vlp = m.class_logprobs(wav)
                lps.append(lp)
                raws[f"ipa_{m.name.split('/')[-1]}"] = m.raw_ipa(vlp)
            logp = lps[0] if len(lps) == 1 else ensemble(lps, a.weights)
            if a.save_logp:
                (out / "logp").mkdir(exist_ok=True)
                np.savez_compressed(out / "logp" / f"{uid}.npz", logp=logp.astype(np.float32))
            meta = {"utt_id": uid, "speaker_id": it.get("speaker_id", ""), "passage_id": it.get("passage_id", "")}
            frame_s = models[0].ratio / SR
            utt, wr, pr, ir, tiers = score_utterance(logp, it["transcript"], lex, cfg, frame_s, meta)
            utt.update(raws)
            utt["seconds"] = round(time.time() - t0, 1)
            write_textgrid(out / "textgrid" / f"{uid}.TextGrid", len(wav) / SR, tiers)
            _append_csv(out / "words.csv", wr)
            _append_csv(out / "phones.csv", pr)
            _append_csv(out / "insertions.csv", ir)
            _append_csv(out / "utterances.csv", [utt])
            print(f"[ok] {uid}: {utt['n_words']} từ, điểm {utt['utt_score']}, "
                  f"căn chỉnh {utt['align_quality']}, {utt['seconds']}s")
        except Exception as e:  # ghi lỗi, chạy tiếp file khác
            _append_csv(out / "errors.csv", [{"utt_id": uid, "error": repr(e)}])
            print(f"[lỗi] {uid}: {e}", file=sys.stderr)
    (out / "config.json").write_text(json.dumps(
        {"models": [m.name for m in models], "weights": a.weights, **cfg.__dict__}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
