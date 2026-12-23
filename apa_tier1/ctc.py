"""Thuật toán CTC viết bằng numpy (không phụ thuộc torchaudio).

Mỗi "nhãn đích" là một TẬP lớp được chấp nhận (ví dụ T = {T, DX, Q}). Xác suất phát
ra nhãn j ở khung t = tổng xác suất các lớp trong tập, nên biến thể giọng Mỹ/Anh
không bị tính là lỗi ngay từ bước căn chỉnh.
"""
from __future__ import annotations

import numpy as np

NEG = -1e30


def target_emissions(logp: np.ndarray, targets: list[tuple[int, ...]]) -> np.ndarray:
    """logp [T, C] (log-xác suất các lớp đã gộp) -> E [T, S] cho từng nhãn đích."""
    T = logp.shape[0]
    E = np.empty((T, len(targets)), dtype=np.float64)
    for j, ids in enumerate(targets):
        E[:, j] = logp[:, ids[0]] if len(ids) == 1 else np.logaddexp.reduce(logp[:, list(ids)], axis=1)
    return E


def _setup(E: np.ndarray, blank: np.ndarray, targets: list[tuple[int, ...]]):
    T, S = E.shape
    L = 2 * S + 1
    emit = np.full((T, L), NEG)
    emit[:, 0::2] = blank[:, None]
    emit[:, 1::2] = E
    skip = np.zeros(L, dtype=bool)
    for j in range(1, S):
        if targets[j] != targets[j - 1]:
            skip[2 * j + 1] = True
    return T, L, emit, skip


def forward_ll(E: np.ndarray, blank: np.ndarray, targets: list[tuple[int, ...]]) -> float:
    """log P(chuỗi nhãn | audio) theo thuật toán forward của CTC (không cần căn chỉnh)."""
    if len(targets) == 0:
        return float(blank.sum())
    T, L, emit, skip = _setup(E, blank, targets)
    alpha = np.full(L, NEG)
    alpha[0] = emit[0, 0]
    alpha[1] = emit[0, 1]
    for t in range(1, T):
        a1 = alpha
        a2 = np.concatenate(([NEG], alpha[:-1]))
        a3 = np.concatenate(([NEG, NEG], alpha[:-2]))
        a3 = np.where(skip, a3, NEG)
        alpha = np.logaddexp(np.logaddexp(a1, a2), a3) + emit[t]
    return float(np.logaddexp(alpha[-1], alpha[-2]) if L > 1 else alpha[-1])


def viterbi_align(E: np.ndarray, blank: np.ndarray, targets: list[tuple[int, ...]]):
    """Căn chỉnh cưỡng bức. Trả về (seg [S,2] khung đầu/cuối của mỗi nhãn, điểm log)."""
    T, L, emit, skip = _setup(E, blank, targets)
    S = len(targets)
    if T < S:
        raise ValueError(f"Audio quá ngắn ({T} khung) cho {S} âm vị")
    delta = np.full(L, NEG)
    delta[0] = emit[0, 0]
    delta[1] = emit[0, 1]
    bp = np.zeros((T, L), dtype=np.int8)
    for t in range(1, T):
        c0 = delta
        c1 = np.concatenate(([NEG], delta[:-1]))
        c2 = np.where(skip, np.concatenate(([NEG, NEG], delta[:-2])), NEG)
        stack = np.stack([c0, c1, c2])
        arg = stack.argmax(0)
        bp[t] = arg
        delta = stack[arg, np.arange(L)] + emit[t]
    l = L - 1 if delta[L - 1] >= delta[L - 2] else L - 2
    score = float(delta[l])
    states = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = l
        l -= int(bp[t, l])
    seg = np.full((S, 2), -1, dtype=np.int64)
    lab = states[states % 2 == 1]
    fr = np.nonzero(states % 2 == 1)[0]
    for f, s in zip(fr, lab):
        j = (s - 1) // 2
        if seg[j, 0] < 0:
            seg[j, 0] = f
        seg[j, 1] = f
    return seg, score


def boundaries(seg: np.ndarray, T: int) -> np.ndarray:
    """Chia các khung blank giữa hai nhãn liền nhau ở điểm giữa -> [S,2] khung (đầu, cuối+1)."""
    S = len(seg)
    b = np.zeros((S, 2), dtype=np.int64)
    for j in range(S):
        left = 0 if j == 0 else (seg[j - 1, 1] + seg[j, 0] + 1) // 2
        right = T if j == S - 1 else (seg[j, 1] + seg[j + 1, 0] + 1) // 2
        b[j] = (left, max(right, left + 1))
    return b


def greedy_decode(logp: np.ndarray) -> list[tuple[int, int, int]]:
    """Giải mã tự do: argmax từng khung, gộp lặp, bỏ blank -> [(lớp, khung_đầu, khung_cuối)]."""
    best = logp.argmax(1)
    out = []
    prev = -1
    for t, c in enumerate(best):
        if c != prev and c != 0:
            out.append([int(c), t, t])
        elif c == prev and c != 0:
            out[-1][2] = t
        prev = c
    return [tuple(x) for x in out]
