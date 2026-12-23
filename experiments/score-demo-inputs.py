"""Zero-shot records needed by the review-desk evaluation.

other   555 utterances by the 15 non-Vietnamese training speakers, on prompts the four test speakers did not read
        -> records/local/ZS_other_l1.csv.gz (same columns as the other per-phone records)
text    the 600 Vietnamese utterances scored from their plain transcript: dictionary look-up and choice of
        pronunciation variant instead of the annotated canonical phones -> records/local/ZS_text.csv.gz
Usage: python score-demo-inputs.py {other|text}
"""
import sys
import time

import numpy as np
import pandas as pd

from paths import BASE_MODEL, DATA, LOCAL, WORK, device
from apa_tier1 import bench as B
from apa_tier1.finetune import L2_DEV_DEFAULT
from apa_tier1.g2p import Lexicon
from apa_tier1.pipeline import score_utterance
from apa_tier1.scoring import Config

VN = ["HQTV", "PNV", "THV", "TLV"]
B.slug = lambda name: name
cache = WORK / "cache/logp/ZS_local"
cache.mkdir(parents=True, exist_ok=True)


def ensure_logp(items):
    todo = [it for it in items if not (cache / f"{it['utt_id']}.npz").exists()]
    if not todo:
        return
    from apa_tier1.acoustic import PhoneModel, load_audio

    m = PhoneModel(BASE_MODEL, device())
    for it in todo:
        lp, vlp = m.class_logprobs(load_audio(it["audio"]))
        np.savez_compressed(cache / f"{it['utt_id']}.npz", logp=lp.astype(np.float32), frame_s=m.ratio / 16000, ipa=m.raw_ipa(vlp))


vn = list(B.l2arctic_items(DATA / "l2arctic", VN))
prompt = lambda it: it["utt_id"].split("_", 1)[1]
if sys.argv[1] == "other":
    speakers = sorted(d.name for d in (DATA / "l2arctic").iterdir() if d.is_dir() and d.name not in VN and d.name not in L2_DEV_DEFAULT)
    used = {prompt(it) for it in vn}
    items = [it for it in B.l2arctic_items(DATA / "l2arctic", speakers) if prompt(it) not in used]
    assert len(speakers) == 15 and len(items) == 555, (len(speakers), len(items))
    ensure_logp(items)
    P, _, _ = B.collect_l2arctic(items, WORK / "cache/logp", ["ZS_local"], Config())
    pd.DataFrame(P).to_csv(LOCAL / "ZS_other_l1.csv.gz", index=False)
    print(len(items), "utterances", len(P), "phones")
else:
    ensure_logp(vn)
    lex, rows, t0 = Lexicon(), [], time.time()
    oov = set()
    for it in vn:
        prons, gold, _, _ = B.parse_l2arctic(it["tg"])
        z = np.load(cache / f"{it['utt_id']}.npz")
        utt, _, phones, _, _ = score_utterance(z["logp"], " ".join(w for w, _ in prons), lex, Config(), float(z["frame_s"]))
        oov |= set(utt["oov"].split())
        for p in phones:
            rows.append(dict(utt_id=it["utt_id"], word_index=p["word_index"], word=p["word"], phone_pos=p["phone_pos"], phone=p["ref_phone"],
                             gop=p["gop"], fd=p["fd_label"] != "C", tol=bool(p["tolerance"]), heard=p["machine_label"]))
    pd.DataFrame(rows).to_csv(LOCAL / "ZS_text.csv.gz", index=False)
    print(len(rows), "phones; out of dictionary:", sorted(oov), f"{(time.time() - t0) / len(vn):.2f} s per utterance (scoring only)")
