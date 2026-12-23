"""Score the 600 Vietnamese L2-ARCTIC utterances with the off-the-shelf Pronunciada library.

The library builds its own expected phones from the transcript. They are aligned inside each word
to the L2-ARCTIC canonical phones; a canonical phone is covered only if the aligned library phone
is the same ARPAbet class. Nothing is tuned. Output: WORK/details/pronunciada.csv (gzip it into records/local/)
"""
import csv
import importlib.metadata
import re
from collections import Counter

import numpy as np

from paths import DATA, WORK  # noqa: E402
from apa_tier1.bench import _ph, l2arctic_items, parse_l2arctic  # noqa: E402
from apa_tier1.phones import ipa_token_to_class  # noqa: E402
from pronunciada import Scorer  # noqa: E402

items = list(l2arctic_items(DATA / "l2arctic", ["HQTV", "PNV", "THV", "TLV"]))
assert len(items) == 600, len(items)
sc = Scorer("en")
norm = lambda w: re.sub(r"[^a-z]", "", w.lower())
rows, issues, unmapped = [], Counter(), Counter()


def align(ref, hyp, eq):
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1))
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + (0 if eq(ref[i - 1], hyp[j - 1]) else 1), D[i - 1, j] + 1, D[i, j - 1] + 1)
    i, j, out = n, m, {}
    while i and j:
        if D[i, j] == D[i - 1, j - 1] + (0 if eq(ref[i - 1], hyp[j - 1]) else 1):
            out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return out


for k, it in enumerate(items):
    prons, gold, _, _ = parse_l2arctic(it["tg"])
    text = " ".join(w for w, _ in prons)
    r = sc.score(np.load(WORK / "cache/wav16k" / f"{it['utt_id']}.npy"), text)
    wmap = align([norm(w) for w, _ in prons], [norm(w.text) for w in r.words], lambda a, b: a == b)
    for wi, (w, ph) in enumerate(prons):
        lib = r.words[wmap[wi]] if wi in wmap and norm(r.words[wmap[wi]].text) == norm(w) else None
        if lib is None:
            issues["word not matched"] += 1
        cls = [ipa_token_to_class(p.ipa) for p in lib.phones] if lib else []
        unmapped.update(p.ipa for p, c in zip(lib.phones if lib else [], cls) if c in (None, "OTHER"))
        can = [_ph(p) for p in ph]
        pm = align(can, cls, lambda a, b: a == b)
        for pos, c in enumerate(can):
            q = lib.phones[pm[pos]] if pos in pm and cls[pm[pos]] == c else None
            rows.append(dict(utt_id=it["utt_id"], word_index=wi, phone_pos=pos, phone=c, covered=q is not None,
                             prob="" if q is None else q.prob,
                             score="" if q is None or q.score is None else q.score))
    if k % 100 == 0:
        print(k, flush=True)
with open(WORK / "details/pronunciada.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0])
    w.writeheader()
    w.writerows(rows)
print("version", importlib.metadata.version("pronunciada"), "rows", len(rows),
      "covered", np.mean([r["covered"] for r in rows]), issues, unmapped.most_common(10))
