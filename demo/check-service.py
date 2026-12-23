"""Measure a running desk: post L2-ARCTIC recordings, compare with the offline records, time each request.

    python demo/check-service.py URL N        (start the desk with an empty --data folder first)
"""
import json
import statistics as st
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from paths import DATA, LOCAL  # noqa: E402

url, n = sys.argv[1], int(sys.argv[2])
off = {u: d for u, d in pd.read_csv(LOCAL / "ZS_text.csv.gz", keep_default_na=False).groupby("utt_id", sort=False)}
ids = list(off)[:: max(1, len(off) // n)][:n]
took, dur, same, worst = [], [], 0, 0.0
for u in ids:
    spk, prompt = u.split("_", 1)
    text = " ".join(off[u].drop_duplicates("word_index").word)
    q = urllib.parse.urlencode({"learner": spk, "text": text})
    t = time.perf_counter()
    r = urllib.request.urlopen(urllib.request.Request(f"{url}/api/recordings?{q}", data=(DATA / "l2arctic" / spk / "wav" / f"{prompt}.wav").read_bytes()))
    rid = json.load(r)["id"]
    took.append(time.perf_counter() - t)
    rec = json.load(urllib.request.urlopen(f"{url}/api/recordings/{rid}"))
    dur.append(rec["duration"])
    a = [(p["phone"], p["fd"]) for p in rec["items"]]
    b = list(zip(off[u].phone, off[u].fd.astype(str).eq("True").astype(int)))
    same += a == b
    if len(a) == len(b):
        worst = max(worst, max(abs(p["gop"] - g) for p, g in zip(rec["items"], off[u].gop)))
print(json.dumps(dict(n=len(ids), median_s=st.median(took), p95_s=sorted(took)[int(.95 * len(took)) - 1], audio_median_s=st.median(dur),
                      real_time_factor=sum(took) / sum(dur), identical_phones_and_decoding=same, max_gop_difference=worst)))
