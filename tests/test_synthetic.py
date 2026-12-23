"""Kiểm thử Tầng 1 trên dữ liệu tổng hợp (không cần GPU, không cần tải model).

Tạo ma trận log-xác suất giả lập đầu ra CTC của một người đọc có cài sẵn lỗi:
  writes -> R AY T          (bỏ /s/ đuôi ngữ pháp)
  page   -> P EY JH IH Z    (thêm /ɪz/ vào từ không có đuôi -s)
  think  -> T IH NG K       (/θ/ -> [t])
  bed    -> B EH D AH       (chèn schwa sau phụ âm tắc cuối)
  water  -> W AO DX ER      (âm vỗ giọng Mỹ: KHÔNG được tính lỗi)
Chạy:  python -m pytest -q tests   hoặc   python tests/test_synthetic.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apa_tier1.g2p import Lexicon  # noqa: E402
from apa_tier1.phones import CLASS_ID, CLASSES  # noqa: E402
from apa_tier1.pipeline import score_utterance  # noqa: E402
from apa_tier1.scoring import Config  # noqa: E402
from apa_tier1.textgrid import write_textgrid  # noqa: E402

TEXT = "She writes notes on every page and I think the bed and water are fine"
SPOKEN = [
    "SH IY", "R AY T", "N OW T S", "AA N", "EH V R IY", "P EY JH IH Z", "AE N D", "AY",
    "T IH NG K", "DH AH", "B EH D AH", "AE N D", "W AO DX ER", "AA R", "F AY N",
]


def synth_logp(spoken_words, seed=0, peak=0.85, confuse=0.08, frames=(3, 6), gap=(1, 4)):
    rng = np.random.default_rng(seed)
    C = len(CLASSES)
    rows = []

    def frame(main=None, p=peak):
        v = np.full(C, 1e-4)
        if main is None:
            v[0] = 0.97
        else:
            v[CLASS_ID[main]] = p
            v[0] = 1 - p - confuse
            v[rng.integers(1, C)] += confuse
        v += rng.uniform(0, 1e-3, C)
        return np.log(v / v.sum())

    for _ in range(5):
        rows.append(frame())
    for w in spoken_words:
        for ph in w.split():
            n = rng.integers(*frames)
            rows.append(frame(ph))
            for _ in range(n - 1):
                rows.append(frame(ph, p=0.35) if rng.random() < 0.3 else frame())
        for _ in range(rng.integers(*gap)):
            rows.append(frame())
    for _ in range(5):
        rows.append(frame())
    return np.stack(rows)


def run(seed=0):
    lex = Lexicon()
    logp = synth_logp(SPOKEN, seed=seed)
    utt, words, phones, ins, tiers = score_utterance(logp, TEXT, lex, Config(), meta={"utt_id": f"syn{seed}"})
    return utt, {w["word"].lower(): w for w in words}, phones, ins, tiers


def check(seed=0, verbose=False):
    utt, W, phones, ins, tiers = run(seed)
    if verbose:
        for w in W.values():
            print(f"{w['word']:>7} {w['pron']:<16} min_gop={w['min_gop']:7.2f} "
                  f"max_ins={w['max_ins']:7.2f} score={w['word_score']:5.1f}  {w['machine_labels']}")
        print("free decode:", utt["free_decode"])
    assert "D@3" in W["writes"]["machine_labels"], W["writes"]
    # page + /ɪz/ trước "and" (dạng nhược /ən/) là mơ hồ thật: chấp nhận lỗi nằm ở ranh giới
    assert "I:" in W["page"]["machine_labels"] or "I:" in W["and"]["machine_labels"] \
        or W["and"]["machine_labels"].startswith("S:"), (W["page"], W["and"])
    assert "S:T@0" in W["think"]["machine_labels"], W["think"]
    assert "I:AH" in W["bed"]["machine_labels"], W["bed"]
    for ok in ("notes", "every", "water", "fine", "she"):
        assert W[ok]["n_flag_any"] == 0, W[ok]
    return utt, tiers


def test_synthetic_errors_detected():
    for seed in range(5):
        check(seed)


if __name__ == "__main__":
    utt, tiers = check(0, verbose=True)
    with tempfile.TemporaryDirectory(prefix="apa_tier1_synthetic_") as temp_dir:
        write_textgrid(Path(temp_dir) / "syn0.TextGrid", utt["duration_s"], tiers)
    for s in range(1, 20):
        check(s)
    print("OK: all 20 seeds detected the 4 injected errors without false positives")
