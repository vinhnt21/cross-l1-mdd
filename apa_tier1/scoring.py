"""Chấm từng âm: căn chỉnh + GOP (thay/bỏ/thêm) và giải mã tự do (thay/bỏ/thêm).

Hai nguồn tín hiệu độc lập:
  A. GOP không cần phân đoạn (alignment-free, kiểu Cao et al.): so log P(chuỗi chuẩn)
     với log P(chuỗi đã sửa) trong một cửa sổ cục bộ quanh âm đang xét.
       gop      = LL(chuẩn) - max LL(bỏ âm / thay âm)   (âm => nghi lỗi)
       ins      = max LL(chèn âm q vào khe) - LL(chuẩn) (dương => nghi thêm âm)
     Cách này bắt được cả âm THÊM VÀO (schwa, /s/ thừa) - điều căn chỉnh cưỡng bức
     thông thường không làm được vì bị "ép" theo câu đúng.
  B. Giải mã tự do: argmax từng khung -> chuỗi âm máy nghe được, so với chuỗi chuẩn
     bằng Levenshtein -> thay (S), bỏ (D), thêm (I).
Kết quả chỉ là ỨNG VIÊN lỗi; ngưỡng được chốt sau khi so với nhãn chuyên gia (F1, AUC).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ctc import NEG, boundaries, forward_ll, greedy_decode, target_emissions, viterbi_align
from .g2p import RefPhone
from .phones import CLASSES, CLASS_ID, VOWELS, accepted_variants

INSERT_CANDIDATES = ["AH", "IH", "S", "Z"]     # schwa chèn & /s/, /ɪz/ thừa
SUB_TOPN = 6


@dataclass
class Config:
    window: int = 3            # số âm mỗi bên trong cửa sổ GOP
    pad_frames: int = 2
    gop_thr: float = -1.0      # gop < thr  -> nghi thay/bỏ (phương án khác khả dĩ hơn ~e lần)
    ins_thr: float = 1.0       # ins > thr  -> nghi thêm
    refine: bool = True        # tính lại GOP khi đã đưa lỗi lân cận vào chuỗi
    insert_candidates: list[str] = field(default_factory=lambda: list(INSERT_CANDIDATES))


def ref_targets(ref: list[RefPhone]) -> list[tuple[int, ...]]:
    out = []
    for r in ref:
        stressed = None if r.stress is None else r.stress > 0
        out.append(tuple(sorted(CLASS_ID[c] for c in accepted_variants(r.phone, stressed))))
    return out


def gop_features(logp: np.ndarray, ref: list[RefPhone], cfg: Config):
    T = logp.shape[0]
    tg = ref_targets(ref)
    blank = logp[:, 0]
    E = target_emissions(logp, tg)
    seg, vscore = viterbi_align(E, blank, tg)
    bnd = boundaries(seg, T)
    S = len(ref)
    K = cfg.window

    def ll(seq, fr0, fr1):
        Es = target_emissions(logp[fr0:fr1], seq)
        return forward_ll(Es, blank[fr0:fr1], seq)

    phones = []
    for i in range(S):
        a, b = max(0, i - K), min(S - 1, i + K)
        fr0 = max(0, bnd[a, 0] - cfg.pad_frames)
        fr1 = min(T, bnd[b, 1] + cfg.pad_frames)
        base = tg[a:b + 1]
        li = i - a
        ll_ref = ll(base, fr0, fr1)
        # bỏ âm
        alts = {"<del>": ll(base[:li] + base[li + 1:], fr0, fr1) if len(base) > 1 else NEG}
        # thay âm: các lớp nổi bật nhất trong đoạn của âm i (trừ biến thể chấp nhận)
        s0, s1 = bnd[i]
        seg_lp = logp[s0:s1, 1:]
        cand = np.argsort(-seg_lp.max(0))[: SUB_TOPN + len(tg[i])] + 1
        near = set(tg[i])
        if i > 0:
            near |= set(tg[i - 1])
        if i + 1 < S:
            near |= set(tg[i + 1])
        for c in cand:
            if int(c) in near:   # thay bằng âm kề bên thực chất là bỏ âm
                continue
            alt = base[:li] + [(int(c),)] + base[li + 1:]
            alts[CLASSES[int(c)]] = ll(alt, fr0, fr1)
        best_alt = max(alts, key=alts.get)
        gop = ll_ref - alts[best_alt]
        # GOP-SA kinh điển trên các khung đã căn chỉnh (để đối chiếu)
        f0, f1 = seg[i]
        tgt = E[f0:f1 + 1, i]
        comp = logp[f0:f1 + 1].copy()
        comp[:, [0, *tg[i]]] = NEG
        lpp = float(tgt.mean())
        lpr = float((tgt - comp.max(1)).mean())
        phones.append(dict(gop=float(gop), gop_alt=best_alt, lpp=lpp, lpr=lpr,
                           start=int(bnd[i, 0]), end=int(bnd[i, 1])))

    # Chuỗi "đã sửa": âm nghi thay/bỏ được thay bằng phương án tốt nhất, để âm thêm vào
    # không bị đếm trùng với lỗi thay âm bên cạnh (ví dụ think -> [t]ink).
    fixed: list[tuple[int, ...] | None] = []
    for i in range(S):
        alt = phones[i]["gop_alt"]
        if phones[i]["gop"] < cfg.gop_thr:
            fixed.append(None if alt == "<del>" else (CLASS_ID[alt],))
        else:
            fixed.append(tg[i])

    # chèn âm sau âm i (khe i -> i+1); khe cuối câu cũng xét (thêm /s/ cuối câu).
    # Tham lam tối đa 2 âm/khe để bắt được /ɪz/ thừa (page -> pages).
    gaps = []
    for i in range(S):
        a, b = max(0, i - K + 1), min(S - 1, i + K)
        fr0 = max(0, bnd[a, 0] - cfg.pad_frames)
        fr1 = min(T, bnd[b, 1] + cfg.pad_frames)
        left = [x for x in fixed[a:i + 1] if x is not None]
        right = [x for x in fixed[i + 1:b + 1] if x is not None]
        if not left and not right:
            gaps.append(dict(ins=NEG, ins_phone=None))
            continue
        ll_ref = ll(left + right, fr0, fr1)
        gap_lp = logp[seg[i, 1]: (seg[i + 1, 0] + 1 if i + 1 < S else T), 1:]
        extra = list(np.argsort(-gap_lp.max(0))[:3] + 1) if len(gap_lp) else []
        cands = {CLASS_ID[c] for c in cfg.insert_candidates} | {int(x) for x in extra}
        neighbours = set(tg[i]) | (set(tg[i + 1]) if i + 1 < S else set())
        neighbours |= (set(left[-1]) if left else set()) | (set(right[0]) if right else set())
        inserted: list[tuple[int, ...]] = []
        cur = ll_ref
        for _ in range(2):
            best, best_seq = NEG, None
            for q in cands:
                if q in neighbours or (inserted and (q,) == inserted[-1]):
                    continue
                for seq in ([*inserted, (q,)], [(q,), *inserted]) if inserted else ([(q,)],):
                    v = ll(left + seq + right, fr0, fr1)
                    if v > best:
                        best, best_seq = v, seq
            if best_seq is None or best - cur <= (cfg.ins_thr if inserted else -np.inf):
                break
            if not inserted:
                first_gain = best - ll_ref
            inserted, cur = best_seq, best
            if first_gain <= cfg.ins_thr:
                break
        gaps.append(dict(ins=float(cur - ll_ref) if inserted else NEG,
                         ins_phone=" ".join(CLASSES[x[0]] for x in inserted) if inserted else None,
                         _seq=inserted))
    if cfg.refine:
        _refine(logp, tg, phones, gaps, fixed, bnd, cfg)
    for g in gaps:
        g.pop("_seq", None)
    return phones, gaps, float(vscore / max(T, 1)), seg


def _refine(logp, tg, phones, gaps, fixed, bnd, cfg: Config):
    """Vòng 2: chấm lại âm i khi các âm KHÁC trong cửa sổ đã mang giả thuyết lỗi của chúng
    (thay/bỏ/thêm). Tránh trường hợp âm thêm vào bên cạnh làm sai điểm của âm đúng."""
    T, S, K = logp.shape[0], len(tg), cfg.window
    blank = logp[:, 0]
    ins_seq = [g["_seq"] if g["ins"] > cfg.ins_thr else [] for g in gaps]
    changed = {i for i in range(S) if fixed[i] != tg[i]}
    has_ins = {i for i in range(S) if ins_seq[i]}
    if not changed and not has_ins:
        return

    def ll(seq, fr0, fr1):
        return forward_ll(target_emissions(logp[fr0:fr1], seq), blank[fr0:fr1], seq)

    for i in range(S):
        a, b = max(0, i - K), min(S - 1, i + K)
        if not (any(j in changed for j in range(a, b + 1) if j != i)
                or any(j in has_ins for j in range(a, b))):
            continue
        fr0 = max(0, bnd[a, 0] - cfg.pad_frames)
        fr1 = min(T, bnd[b, 1] + cfg.pad_frames)
        left, right = [], []
        for j in range(a, i):                 # ... âm j (đã sửa), âm thêm sau j ...
            if fixed[j] is not None:
                left.append(fixed[j])
            left.extend(ins_seq[j])
        right.extend(ins_seq[i])
        for j in range(i + 1, b + 1):
            if fixed[j] is not None:
                right.append(fixed[j])
            if j < b:
                right.extend(ins_seq[j])
        alts = {"<del>": ll(left + right, fr0, fr1) if (left or right) else NEG}
        near = set(tg[i]) | (set(left[-1]) if left else set()) | (set(right[0]) if right else set())
        near |= (set(tg[i - 1]) if i > 0 else set()) | (set(tg[i + 1]) if i + 1 < S else set())
        s0, s1 = bnd[i]
        cand = np.argsort(-logp[s0:s1, 1:].max(0))[: SUB_TOPN + len(tg[i])] + 1
        for c in cand:
            if int(c) not in near:
                alts[CLASSES[int(c)]] = ll(left + [(int(c),)] + right, fr0, fr1)
        ll_ref = ll(left + [tg[i]] + right, fr0, fr1)
        best_alt = max(alts, key=alts.get)
        phones[i]["gop"] = float(ll_ref - alts[best_alt])
        phones[i]["gop_alt"] = best_alt


def free_decode_ops(logp: np.ndarray, ref: list[RefPhone]):
    """Levenshtein giữa chuỗi chuẩn (tập chấp nhận) và chuỗi giải mã tự do."""
    hyp = greedy_decode(logp)
    tg = ref_targets(ref)
    n, m = len(tg), len(hyp)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0 if hyp[j - 1][0] in tg[i - 1] else 1
            D[i, j] = min(D[i - 1, j - 1] + sub, D[i - 1, j] + 1, D[i, j - 1] + 1)
    i, j = n, m
    per_ref = [None] * n                    # ("C"|"S"|"D", lớp nghe được)
    ins_after: dict[int, list[str]] = {}    # khe sau âm i (-1 = trước âm đầu)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (0 if hyp[j - 1][0] in tg[i - 1] else 1):
            c = hyp[j - 1][0]
            per_ref[i - 1] = ("C" if c in tg[i - 1] else "S", CLASSES[c])
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            per_ref[i - 1] = ("D", "")
            i -= 1
        else:
            ins_after.setdefault(i - 1, []).insert(0, CLASSES[hyp[j - 1][0]])
            j -= 1
    return per_ref, ins_after, hyp


def accent_tolerance(ref: list[RefPhone], i: int, op: str) -> str | None:
    """Những 'lỗi' coi là biến thể giọng chuẩn, không tính lỗi (trả về lý do)."""
    r = ref[i]
    prev = ref[i - 1] if i > 0 and ref[i - 1].word_index == r.word_index else None
    nxt = ref[i + 1] if i + 1 < len(ref) and ref[i + 1].word_index == r.word_index else None
    if op == "D" and r.phone == "R" and prev is not None and prev.phone in VOWELS \
            and (nxt is None or nxt.phone not in VOWELS):
        return "non-rhotic (giọng Anh)"
    if op == "D" and r.phone == "AH" and r.stress == 0 and nxt is not None \
            and nxt.phone in ("N", "L", "M") and r.pos_in_word > 0:
        return "âm tiết hoá (button, little)"
    return None

