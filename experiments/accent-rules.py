"""How many phones do the two accent rules accept, and how many of those did annotators mark as errors?

Usage: python accent-rules.py   -> tolerance.json
"""
import json

import mddlib as M

df = M.load_records()
res = {k: {"n": int(df[f"tol_{k}"].sum()), "err": float(df.err[df[f"tol_{k}"]].mean())} for k in M.CONFIGS}
(M.RESULTS / "tolerance.json").write_text(json.dumps(res))
print(res)
