"""Reproduce the paper's numbers.

    python reproduce.py analyse   re-run every analysis on the saved per-phone records (CPU, minutes)
    python reproduce.py check     compare results/ with expected/ (exit code 1 on any difference)
    python reproduce.py score     re-score the zero-shot models with the public checkpoints (GPU advised)
    python reproduce.py train     the twelve re-training runs and their scores (GPU, about seven hours on an Apple M1 Pro)

`analyse` needs the L2-ARCTIC annotations and the speechocean762 labels for three of its steps.
Without them those steps are skipped, their stored outputs are used, and the skip is reported.
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments"))
from paths import DATA, RESULTS, WORK  # noqa: E402

EXPECTED = ROOT / "expected"
STEPS = [  # script, arguments, needs corpora, outputs
    ("reanalysis", [], False, ["reanalysis.json", "reanalysis_categories.csv", "reanalysis_speakers.csv"]),
    ("record-analyses", [], False, ["record-analyses.json"]),
    ("accent-rules", [], False, ["tolerance.json"]),
    ("corpus-analyses", [], True, ["corpus-analyses.json"]),
    ("robustness", ["LV60"], True, ["robustness.json", "other-l1-prior.npy"]),
    ("run-analysis", [], False, ["run-analysis.json"]),
    ("prompt-dose", [], True, ["prompt-dose.json"]),
    ("review-loop", [], False, ["review-loop.json", "demo-model.json"]),
    ("make-numbers", [], False, ["numbers.tex"]),
    ("make-numbers-extension", [], False, ["numbers-ext.tex"]),
]


def run(name, *args):
    print(f"== {name} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, f"{name}.py", *args], cwd=ROOT / "experiments", check=True)


def analyse():
    shutil.copy(EXPECTED / "demo-service.json", RESULTS / "demo-service.json")  # timings depend on the machine
    corpora = (DATA / "l2arctic").is_dir() and (DATA / "speechocean/scores.json").is_file()
    skipped = []
    for name, args, needs, outs in STEPS:
        if needs and not corpora:
            for o in outs:
                shutil.copy(EXPECTED / o, RESULTS / o)
            skipped.append(name)
        else:
            run(name, *args)
    if skipped:
        print("SKIPPED (corpora not found, stored outputs used):", ", ".join(skipped))


def compare(a, b, where=""):
    """Yield differences between two JSON values; floats may differ by 1e-6."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k == "versions":
                continue
            if k not in a or k not in b:
                yield f"{where}/{k}: missing"
            else:
                yield from compare(a[k], b[k], f"{where}/{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from compare(x, y, f"{where}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        if not (a == b or math.isclose(a, b, abs_tol=1e-6) or (a != a and b != b)):
            yield f"{where}: {a} != {b}"
    elif a != b:
        yield f"{where}: {a!r} != {b!r}"


def check():
    bad = 0
    for _, _, _, outs in STEPS:
        for o in outs:
            if not (RESULTS / o).exists():
                print("MISSING", o)
                bad += 1
                continue
            if o.endswith(".json"):
                diff = list(compare(json.loads((EXPECTED / o).read_text()), json.loads((RESULTS / o).read_text())))
            elif o.endswith(".tex"):
                f = lambda p: [x for x in p.read_text().splitlines() if not x.startswith("%")]
                x, y = f(EXPECTED / o), f(RESULTS / o)
                diff = [f"{p} != {q}" for p, q in zip(x, y) if p != q] + ([] if len(x) == len(y) else ["line count"])
            elif o.endswith(".npy"):
                import numpy as np

                diff = [] if np.allclose(np.load(EXPECTED / o), np.load(RESULTS / o), atol=1e-6) else ["values differ"]
            else:
                f = lambda p: [float(t) if re.fullmatch(r"-?\d+(\.\d+)?([eE]-?\d+)?", t) else t
                               for t in re.split(r"[,\n]", p.read_text())]
                diff = list(compare(f(EXPECTED / o), f(RESULTS / o)))
            print("ok  " if not diff else "DIFF", o, *diff[:3])
            bad += bool(diff)
    print("all outputs match" if not bad else f"{bad} outputs differ")
    return bad


def score():
    run("score-checkpoint", os.environ.get("MDD_BASE_MODEL", "facebook/wav2vec2-xlsr-53-espeak-cv-ft"), "ZS_local")
    run("score-checkpoint", "facebook/wav2vec2-lv-60-espeak-cv-ft", "LV60")
    run("score-demo-inputs", "other")
    run("score-demo-inputs", "text")


def train():
    for seed in ("13", "14", "15"):
        for c in ("disjoint", "overlap", "disjoint-canon", "repeat"):
            tag = f"{c}-s{seed}"
            run("retrain-control", c, seed, str(WORK / "runs" / tag))
            run("score-checkpoint", str(WORK / "runs" / tag / "best"), tag)


if __name__ == "__main__":
    cmd = {"analyse": analyse, "check": check, "score": score, "train": train}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    if cmd is None:
        sys.exit(__doc__)
    sys.exit(cmd() or 0)
