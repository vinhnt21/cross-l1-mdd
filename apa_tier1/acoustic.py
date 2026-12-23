"""Nạp model âm vị (wav2vec2 CTC, đầu ra IPA) và tính log-xác suất theo khung.

Không nạp tokenizer của model (tokenizer espeak cần cài phonemizer/espeak); chỉ đọc
vocab.json rồi tự quy từng token IPA về 39 ARPAbet + DX/Q/OTHER (xem phones.py).
Vì vậy mọi model CTC có vocab IPA đều cắm vào được và gộp (ensemble) được với nhau.
"""
from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from .phones import CLASSES, CLASS_ID, ipa_token_to_class

SR = 16000

DEFAULT_MODELS = [
    "facebook/wav2vec2-xlsr-53-espeak-cv-ft",   # zero-shot model of the paper
]
SUGGESTED_EXTRA = [
    "facebook/wav2vec2-lv-60-espeak-cv-ft",     # cùng vocab, tiền huấn luyện 60k giờ tiếng Anh
]


def load_audio(path: str | Path) -> np.ndarray:
    """Đọc mọi định dạng (wav, webm/opus từ trình duyệt, mp3...) -> float32 16 kHz mono."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le",
           "-ac", "1", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def load_audio_bytes(data: bytes) -> np.ndarray:
    """Giải mã audio từ bytes (ví dụ cột audio của datasets) bằng ffmpeg."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-f", "f32le",
           "-ac", "1", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, input=data, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def build_groups(vocab: dict[str, int], blank_id: int):
    """Gom token của vocab model -> lớp (blank, 39 ARPAbet, DX, Q, OTHER)."""
    groups: list[list[int]] = [[] for _ in CLASSES]
    token_class: dict[str, str] = {}
    for tok, i in vocab.items():
        if i == blank_id:
            groups[0].append(i)
            continue
        c = ipa_token_to_class(tok)
        if c is None:
            continue
        token_class[tok] = c
        groups[CLASS_ID[c]].append(i)
    return groups, token_class


def load_vocab(name: str) -> dict[str, int]:
    p = Path(name) / "vocab.json"
    if not p.exists():
        from huggingface_hub import hf_hub_download
        p = Path(hf_hub_download(name, "vocab.json"))
    return json.loads(p.read_text(encoding="utf-8"))


def _logsumexp_groups(logits_ls: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    T = logits_ls.shape[0]
    out = np.full((T, len(groups)), -1e30, dtype=np.float64)
    for c, ids in enumerate(groups):
        if ids:
            out[:, c] = np.logaddexp.reduce(logits_ls[:, ids].astype(np.float64), axis=1)
    # chuẩn hoá lại (bỏ phần xác suất của token đặc biệt như <s>, <unk>)
    out -= np.logaddexp.reduce(out, axis=1, keepdims=True)
    return out


class PhoneModel:
    def __init__(self, name: str, device: str | None = None, chunk_s: float = 20.0,
                 context_s: float = 1.0):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Wav2Vec2ForCTC.from_pretrained(name).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        try:
            self.fe = Wav2Vec2FeatureExtractor.from_pretrained(name)
        except Exception:
            self.fe = Wav2Vec2FeatureExtractor(sampling_rate=SR, do_normalize=True)
        self.vocab = self._load_vocab(name)
        self.id2tok = {i: t for t, i in self.vocab.items()}
        self.blank_id = self.model.config.pad_token_id
        self.chunk_s, self.context_s = chunk_s, context_s
        self.groups, self.token_class = build_groups(self.vocab, self.blank_id)
        self.ratio = int(np.prod(self.model.config.conv_stride))  # 320 mẫu = 20 ms

    @staticmethod
    def _load_vocab(name: str) -> dict[str, int]:
        return load_vocab(name)

    def mapping_report(self) -> str:
        cnt = Counter(self.token_class.values())
        other = sorted(t for t, c in self.token_class.items() if c == "OTHER")
        missing = [c for c in CLASSES[1:] if not self.groups[CLASS_ID[c]] and c != "OTHER"]
        return (f"[{self.name}] {len(self.vocab)} token; blank id={self.blank_id}\n"
                f"  lớp thiếu token (model không thể phát ra): {missing or 'không'}\n"
                f"  {len(other)} token -> OTHER: {' '.join(other[:80])}"
                + (" ..." if len(other) > 80 else "") + f"\n  phân bố: {dict(cnt)}")

    def _run(self, wav: np.ndarray) -> np.ndarray:
        import torch
        x = self.fe(wav, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
        if self.device == "cuda":
            x = x.half()
        with torch.inference_mode():
            lg = self.model(x).logits[0].float()
        return torch.log_softmax(lg, -1).cpu().numpy()

    def vocab_logprobs(self, wav: np.ndarray) -> np.ndarray:
        """log-softmax trên vocab gốc [T, V]; cắt audio dài thành đoạn có ngữ cảnh hai bên."""
        n = len(wav)
        hop = int(self.chunk_s * SR)
        if n <= hop + 2 * int(self.context_s * SR):
            return self._run(wav)
        ctx = int(self.context_s * SR)
        outs = []
        for s in range(0, n, hop):
            e = min(n, s + hop)
            a, b = max(0, s - ctx), min(n, e + ctx)
            lp = self._run(wav[a:b])
            skip = round((s - a) / self.ratio)
            keep = max(1, round((e - s) / self.ratio))
            outs.append(lp[skip:skip + keep])
        return np.concatenate(outs, 0)

    def class_logprobs(self, wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = self.vocab_logprobs(wav)
        return _logsumexp_groups(v, self.groups), v

    def raw_ipa(self, vocab_lp: np.ndarray) -> str:
        ids = vocab_lp.argmax(1)
        out, prev = [], -1
        for i in ids:
            if i != prev and i != self.blank_id:
                tok = self.id2tok.get(int(i), "?")
                if tok not in ("<s>", "</s>", "<unk>", "<pad>"):
                    out.append(tok)
            prev = i
        return " ".join(out)


def ensemble(logps: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    """Gộp nhiều model: trung bình log-xác suất (tích có trọng số), rồi chuẩn hoá lại."""
    T = min(x.shape[0] for x in logps)
    w = np.asarray(weights or [1.0] * len(logps), dtype=np.float64)
    w = w / w.sum()
    m = sum(wi * x[:T] for wi, x in zip(w, logps))
    return m - np.logaddexp.reduce(m, axis=1, keepdims=True)
