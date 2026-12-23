# Cross-L1 mispronunciation detection for Vietnamese learners of English

Code, per-phone scores and a teacher-facing web tool for the paper *Cross-L1 Fine-Tuning and Phone-Error Rates for Mispronunciation Detection in Vietnamese Learners of English*.

Labelled speech from Vietnamese learners is scarce. We measure what fine-tuning on learners with **other first languages (L1s)** contributes to phone-level error detection, and how much of that gain a much cheaper signal can replace: **one error rate per phone**.

![Scoring pipeline](docs/pipeline.svg)

## Main results

Four held-out Vietnamese speakers of L2-ARCTIC, 600 utterances, 20,136 phones. F1 is averaged over speakers.

| Recogniser | Rule on audio only | Fusion, audio only | Fusion + other-L1 error rates |
|---|---|---|---|
| Zero-shot | 0.547 | 0.583 | **0.620** |
| Fine-tuned on speechocean762 | 0.483 | 0.508 | 0.570 |
| Fine-tuned on other L2-ARCTIC speakers | **0.616** | **0.637** | 0.631 |

- Fine-tuning on other L1s helps, but only with a suitable corpus.
- With error rates added, the advantage of the fine-tuned model drops from +0.054 to +0.011 F1.
- Fine-tuning helps when its targets are the phones that learners actually produced, not the phones they should have produced.

## Contents

1. Code and records behind every number in the paper (below).
2. [`demo/`](demo/README.md): a review tool that shows teachers which phones to check first and learns from their corrections. It runs on a laptop.

<img src="docs/review-tool.png" width="480" alt="Review tool: one phone marked as wrong, one being checked">

## Install

Python 3.12 and `ffmpeg` are needed.

```bash
git clone https://github.com/vinhnt21/cross-l1-mdd.git && cd cross-l1-mdd
```
```bash
python3 -m venv .venv
```
```bash
.venv/bin/pip install -r requirements.txt
```

## Reproduce the numbers

```bash
.venv/bin/python reproduce.py analyse
```
```bash
.venv/bin/python reproduce.py check
```

`analyse` recomputes the tables from the saved records and writes `results/`, including the LaTeX macros `numbers.tex` and `numbers-ext.tex`. `check` compares them with `expected/`. With both corpora in place it takes about 11 minutes on an Apple M1 Pro.

Three steps (`corpus-analyses`, `robustness`, `prompt-dose`) read corpus annotations. Without the corpora they are skipped, their stored outputs are copied, and the script says so.

| Goal | Command | Needs |
|---|---|---|
| Recompute all analyses | `reproduce.py analyse` | CPU; corpora for three steps |
| Re-score the zero-shot models | `reproduce.py score` | L2-ARCTIC; GPU advised; downloads two public checkpoints |
| Repeat the twelve re-training runs | `reproduce.py train` | L2-ARCTIC; GPU; about 7 hours of training on an M1 Pro |

New scores go to `workdir/details/`. Copy them to `records/local/` to analyse them. GPU results can differ slightly from the stored ones.

### Corpora

Put them in `data/`, or point `MDD_DATA` to another folder.

- `data/l2arctic/SPEAKER/{annotation,wav}/`: the annotated part of L2-ARCTIC v5.0. Request it from the corpus authors, or run `python scripts/fetch-l2arctic-annotated.py data/l2arctic`, which reads a public mirror.
- `data/speechocean/scores.json` and `data/speechocean/train_utt2spk`: `resource/scores.json` and `train/utt2spk` from speechocean762 (OpenSLR 101).

Other settings: `MDD_WORK` (caches and checkpoints), `MDD_RESULTS`, `MDD_BASE_MODEL` (local copy of the zero-shot checkpoint).

## What is where

| Path | Content |
|---|---|
| `apa_tier1/` | Recogniser wrapper, GOP and free-decoding scoring, corpus readers, CTC fine-tuning (comments in Vietnamese) |
| `experiments/` | One script per analysis; `paths.py` holds every location, `mddlib.py` the threshold tuning and bootstrap |
| `records/original/` | Per-phone scores of ZS, A, B and A→B |
| `records/local/` | Per-phone scores of the local zero-shot run, LV-60, Pronunciada, the re-training runs and the review-tool inputs |
| `records/train-ids/`, `records/training-logs/` | Utterances and loss curves of each run |
| `expected/` | Outputs reported in the paper |
| `tests/` | Scoring, corpus reader, fine-tuning and review-tool tests |

| Paper | Script |
|---|---|
| Table 1, Fig. 2 | `reanalysis.py`, `record-analyses.py`, `corpus-analyses.py` |
| Table 2 | `robustness.py` |
| Table 3 | `retrain-control.py`, `score-checkpoint.py`, `run-analysis.py` |
| Familiar prompts in model B | `prompt-dose.py` |
| Section 5, Fig. 3 | `score-demo-inputs.py`, `review-loop.py`, `demo/check-service.py` |

## What cannot be reproduced from this folder

- The checkpoints of models A, B and A→B are not included, only their scores and logs. `apa_tier1/finetune.py` is the code that trained them. The package versions of that run and the list of the twenty held-out prompts were not recorded here, so a new run will be close but not identical.
- The timing in `expected/demo-service.json` depends on the machine.

## Licence

The code is under the MIT licence. Files derived from L2-ARCTIC (`records/`, `expected/`, `demo/model.json`) are under CC BY-NC 4.0; see [`NOTICE.md`](NOTICE.md).

## Authors

Vinh Nguyen Thanh, Tu Nguyen Thanh, Duong Nguyen Thuy, Thang Nguyen Xuan.
