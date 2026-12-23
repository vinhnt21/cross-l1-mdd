"""Ghi Praat TextGrid (định dạng dài) để chuyên gia mở cùng audio ở Tầng 2."""
from __future__ import annotations

from pathlib import Path


def _fill(intervals, xmax):
    out, cur = [], 0.0
    for s, e, lab in sorted(intervals):
        s, e = max(s, cur), min(e, xmax)
        if e <= s:
            continue
        if s > cur + 1e-6:
            out.append((cur, s, ""))
        out.append((s, e, lab))
        cur = e
    if cur < xmax - 1e-6:
        out.append((cur, xmax, ""))
    return out or [(0.0, xmax, "")]


def write_textgrid(path, xmax: float, tiers: dict[str, list[tuple[float, float, str]]]):
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "",
             "xmin = 0", f"xmax = {xmax:.4f}", "tiers? <exists>", f"size = {len(tiers)}", "item []:"]
    for k, (name, iv) in enumerate(tiers.items(), 1):
        iv = _fill(iv, xmax)
        lines += [f"    item [{k}]:", '        class = "IntervalTier"', f'        name = "{name}"',
                  "        xmin = 0", f"        xmax = {xmax:.4f}", f"        intervals: size = {len(iv)}"]
        for n, (s, e, lab) in enumerate(iv, 1):
            lab = str(lab).replace('"', '""')
            lines += [f"        intervals [{n}]:", f"            xmin = {s:.4f}",
                      f"            xmax = {e:.4f}", f'            text = "{lab}"']
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
