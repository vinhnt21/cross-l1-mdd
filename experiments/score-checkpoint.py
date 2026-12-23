"""Score the four Vietnamese test speakers with one checkpoint through the unchanged benchmark code.

Usage: python score-checkpoint.py CHECKPOINT_DIR_OR_HUB_NAME TAG
Writes WORK/details/TAG.csv.gz (per phone) and TAG.json (PER per speaker). Copy both to records/local/
to use them in the analyses.
"""
import json
import gzip
import sys

import numpy as np

from paths import DATA, WORK, device
from apa_tier1 import bench as B  # noqa: E402
from apa_tier1.acoustic import PhoneModel  # noqa: E402
from apa_tier1.scoring import Config  # noqa: E402

ckpt, tag = sys.argv[1:3]
out = WORK / "details"
out.mkdir(parents=True, exist_ok=True)
items = list(B.l2arctic_items(DATA / "l2arctic", ["HQTV", "PNV", "THV", "TLV"]))
assert len(items) == 600, len(items)
cache = WORK / "cache/logp" / tag
cache.mkdir(parents=True, exist_ok=True)
todo = [it for it in items if not (cache / f"{it['utt_id']}.npz").exists()]
if todo:
    from apa_tier1.acoustic import load_audio

    m = PhoneModel(ckpt, device())
    for it in todo:
        wc = WORK / "cache/wav16k" / f"{it['utt_id']}.npy"
        wc.parent.mkdir(parents=True, exist_ok=True)
        if not wc.exists():
            np.save(wc, load_audio(it["audio"]))
        lp, vlp = m.class_logprobs(np.load(wc))
        np.savez_compressed(cache / f"{it['utt_id']}.npz", logp=lp.astype(np.float32), frame_s=m.ratio / 16000,
                            ipa=m.raw_ipa(vlp))
B.slug = lambda name: name  # cache folders are named by tag
P, I, U = B.collect_l2arctic(items, WORK / "cache/logp", [tag], Config())
(out / f"{tag}.csv").unlink(missing_ok=True)
B._append_csv(out / f"{tag}.csv", P)
(out / f"{tag}.ins.csv").unlink(missing_ok=True)
B._append_csv(out / f"{tag}.ins.csv", I)
with open(out / f"{tag}.csv", "rb") as f, gzip.open(out / f"{tag}.csv.gz", "wb") as z:
    z.write(f.read())
per = {s: sum(u["err"] for u in U if u["speaker"] == s) / sum(u["n"] for u in U if u["speaker"] == s)
       for s in ("HQTV", "PNV", "THV", "TLV")}
(out / f"{tag}.json").write_text(json.dumps(dict(per=per, per_macro=float(np.mean(list(per.values()))), n=len(P))))
print(tag, len(P), per)
