"""Controlled re-training of the L2-ARCTIC recipe on a local GPU (the paper used Apple MPS).

Reuses the published recipe (labels, batching, loss, learning-rate schedule, dev PER) and changes
only the training rows or the training targets:

  disjoint    training utterances whose prompt is NOT read by the Vietnamese test speakers
  overlap     the same number of utterances per speaker, prompts that ARE read by them
  disjoint-canon / overlap-canon   same rows, canonical phones as targets instead of perceived ones
  repeat      37 test prompts, 14 or 15 readings of each (552-555 utterances)
  full        all utterances of the 15 training speakers

The development set is the same for every condition: the five development speakers, prompts not
read by the test speakers. Vietnamese speakers are never read here.

Usage: python retrain-control.py CONDITION SEED OUT_DIR [--epochs 15] [--limit N]
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from paths import BASE_MODEL, DATA as DATA_ROOT, WORK, device  # noqa: E402
from apa_tier1 import finetune as F  # noqa: E402
from apa_tier1.acoustic import build_groups, load_audio, load_vocab  # noqa: E402
from apa_tier1.bench import _ph, parse_l2arctic  # noqa: E402

DATA = DATA_ROOT / "l2arctic"
BASE = BASE_MODEL
CACHE = WORK / "cache/wav16k"
VN = F.VI_SPEAKERS


def canonical_targets(tg):
    """Canonical phones with stress, dropping additions."""
    out = []
    for _, ph in parse_l2arctic(tg)[0]:
        for p in ph:
            st = p[-1] if p[-1].isdigit() else None
            out.append((_ph(p), int(st) if st else None))
    return out or None


def rows(condition, seed, enc):
    test_prompts = {p.stem for s in VN for p in (DATA / s / "annotation").glob("*.TextGrid")}
    assert len(test_prompts) == 150, len(test_prompts)
    spk = sorted(p.name for p in DATA.iterdir() if (p / "annotation").is_dir() and p.name not in VN)
    assert len(spk) == 20, spk
    base, canon = condition.removesuffix("-canon"), condition.endswith("-canon")
    train, dev = [], []
    pick = random.Random(1000 + seed)
    readers = [{p.stem for p in (DATA / t / "annotation").glob("*.TextGrid")} for t in spk if t not in F.L2_DEV_DEFAULT]
    common = sorted(test_prompts.intersection(*readers))
    chosen = set(random.Random(2000 + seed).sample(common, 37))
    for s in spk:
        items = list(F.l2arctic_items(DATA, [s]))
        out = [i for i in items if Path(i["tg"]).stem not in test_prompts]
        inn = [i for i in items if Path(i["tg"]).stem in test_prompts]
        if s in F.L2_DEV_DEFAULT:
            use, dest = out, dev
        else:
            use = {"disjoint": out, "overlap": sorted(pick.sample(inn, min(len(out), len(inn))), key=lambda i: i["utt_id"]),
                   "repeat": [i for i in inn if Path(i["tg"]).stem in chosen], "full": items}[base]
            dest = train
        for it in use:
            tg = canonical_targets(it["tg"]) if canon and dest is train else F.l2arctic_targets(it["tg"])
            if not tg:
                continue
            f = CACHE / f"{it['utt_id']}.npy"
            if not f.exists():
                CACHE.mkdir(parents=True, exist_ok=True)
                np.save(f, load_audio(it["audio"]))
            wav = np.load(f)
            if not F.SR * 0.3 <= len(wav) <= F.SR * 20:
                continue
            dest.append(dict(utt_id=it["utt_id"], wav=wav, labels=enc.encode(tg), target_classes=[p for p, _ in tg]))
    return train, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("condition")
    ap.add_argument("seed", type=int)
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-seconds", type=float, default=80)
    ap.add_argument("--micro-seconds", type=float, default=20, help="audio seconds per forward pass; gradients accumulate")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    dev_ = device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        print("already done", out)
        return
    vocab = load_vocab(BASE)
    enc = F.LabelEncoder(vocab)
    train, dev = rows(a.condition, a.seed, enc)
    if a.limit:
        train, dev = train[: a.limit], dev[:20]
    hours = sum(len(r["wav"]) for r in train) / F.SR / 3600
    print(f"{a.condition} seed {a.seed}: train {len(train)} utt {hours:.2f} h, dev {len(dev)}", flush=True)
    (out / "train_ids.txt").write_text("\n".join(r["utt_id"] for r in train))

    model = Wav2Vec2ForCTC.from_pretrained(BASE, mask_time_prob=0.05, layerdrop=0.05)
    fe = Wav2Vec2FeatureExtractor.from_pretrained(BASE)
    groups, _ = build_groups(vocab, model.config.pad_token_id)
    model.freeze_feature_encoder()
    model.gradient_checkpointing_enable()
    model.to(dev_).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    # one "batch" = up to batch_seconds of padded audio, as in the recipe; it is split into micro
    # batches whose losses are weighted so that the summed gradient equals the full-batch gradient
    steps = math.ceil(len(F.make_batches(train, a.batch_seconds, 0)) / a.accum)
    total, warm = steps * a.epochs, int(steps * a.epochs * 0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else max(0.0, (total - s) / max(total - warm, 1)))
    ctc = torch.nn.CTCLoss(blank=model.config.pad_token_id, reduction="none", zero_infinity=True)
    log = [["epoch", "train_loss", "dev_per", "seconds"]]
    best = F.dev_per(model, fe, dev, groups, dev_, False)
    log.append([0, "", round(best, 4), ""])
    print("dev PER start", round(best, 4), flush=True)
    for ep in range(a.epochs):
        t0, tot, n = time.time(), 0.0, 0
        batches = F.make_batches(train, a.batch_seconds, a.seed + ep)
        opt.zero_grad(set_to_none=True)
        for b, idx in enumerate(batches):
            k = max(1, int(a.micro_seconds * F.SR // max(len(train[i]["wav"]) for i in idx)))
            for j in range(0, len(idx), k):
                x, am, lab = F.collate(train, idx[j:j + k], fe, dev_)
                logits = model(x, attention_mask=am).logits
                lp = torch.log_softmax(logits.float(), -1).transpose(0, 1).cpu()
                frames = model._get_feat_extract_output_lengths(am.sum(-1)).long().cpu()
                lab = lab.cpu()
                ln = (lab >= 0).sum(1)
                per = ctc(lp, lab[lab >= 0], frames, ln) / ln.clamp(min=1)
                loss = per.sum() / len(idx) / a.accum
                loss.backward()
                tot, n = tot + float(per.sum()), n + len(per)
            if (b + 1) % a.accum == 0 or b + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
        per = F.dev_per(model, fe, dev, groups, dev_, False)
        if dev_ == "mps":
            torch.mps.empty_cache()
        log.append([ep + 1, round(tot / n, 4), round(per, 4), int(time.time() - t0)])
        print(log[-1], flush=True)
        with (out / "log.csv").open("w", newline="") as f:
            csv.writer(f).writerows(log)
        if per < best:
            best = per
            F.save_ckpt(model, fe, vocab, out / "best", dict(condition=a.condition, seed=a.seed, epoch=ep + 1, dev_per=per))
    (out / "done.json").write_text(json.dumps(dict(condition=a.condition, seed=a.seed, best=best, n_train=len(train),
                                                   hours=hours, n_dev=len(dev), epochs=a.epochs, lr=a.lr, torch=torch.__version__)))


if __name__ == "__main__":
    main()
