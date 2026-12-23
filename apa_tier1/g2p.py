"""Văn bản đọc -> chuỗi âm vị chuẩn (39 ARPAbet) theo CMUdict.

Từ không có trong CMUdict khai báo trong file lexicon bổ sung (mỗi dòng: TỪ  PH1 PH2 ...).
Mọi biến thể phát âm trong CMUdict đều được giữ; pipeline sẽ chọn biến thể khớp
với audio nhất (ví dụ "either" IY1 DH ER0 / AY1 DH ER0).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")


@dataclass
class RefPhone:
    phone: str          # ARPAbet không dấu, ví dụ "S"
    stress: int | None  # 0/1/2 với nguyên âm, None với phụ âm
    word_index: int
    pos_in_word: int    # 0-based
    n_in_word: int


@dataclass
class RefWord:
    index: int
    text: str
    variants: list[list[str]] = field(default_factory=list)  # mỗi biến thể: ["P","EY1","JH"]
    chosen: int = 0


class Lexicon:
    def __init__(self, extra_path: str | Path | None = None):
        import cmudict  # pip install cmudict
        self._d = cmudict.dict()
        self.extra: dict[str, list[list[str]]] = {}
        if extra_path:
            for line in Path(extra_path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                w, *ph = line.split()
                self.extra.setdefault(w.lower(), []).append([p.upper() for p in ph])

    def lookup(self, word: str) -> list[list[str]]:
        w = word.lower()
        if w in self.extra:
            return self.extra[w]
        if w in self._d:
            # bỏ trùng lặp, giữ thứ tự
            seen, out = set(), []
            for v in self._d[w]:
                t = tuple(v)
                if t not in seen:
                    seen.add(t)
                    out.append(list(v))
            return out
        return []


def tokenize(transcript: str) -> list[str]:
    return _WORD_RE.findall(transcript.replace("’", "'"))


def build_reference(transcript: str, lex: Lexicon) -> tuple[list[RefWord], list[str]]:
    words, oov = [], []
    for i, w in enumerate(tokenize(transcript)):
        v = lex.lookup(w)
        if not v:
            oov.append(w)
        words.append(RefWord(index=i, text=w, variants=v))
    return words, oov


def split_stress(p: str) -> tuple[str, int | None]:
    if p[-1].isdigit():
        return p[:-1], int(p[-1])
    return p, None


def flatten(words: list[RefWord]) -> list[RefPhone]:
    out: list[RefPhone] = []
    for w in words:
        if not w.variants:
            continue
        v = w.variants[w.chosen]
        for k, p in enumerate(v):
            ph, st = split_stress(p)
            out.append(RefPhone(ph, st, w.index, k, len(v)))
    return out
