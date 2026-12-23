"""Fine-tune model âm vị (mặc định facebook/wav2vec2-xlsr-53-espeak-cv-ft) cho người học L2.

Kế hoạch thí nghiệm chuyển miền:
    A  = speechocean762 (train)                       -> checkpoint A
    B  = L2-ARCTIC, 20 người KHÔNG phải người Việt    -> checkpoint B
    A→B = tiếp tục huấn luyện checkpoint A trên B     -> checkpoint A,B
4 người Việt (HQTV, PNV, THV, TLV) không bao giờ được dùng để huấn luyện hay chọn checkpoint:
chúng chỉ dùng để đánh giá cuối bằng `python -m apa_tier1.bench l2arctic`.

Ví dụ:
    python -m apa_tier1.finetune --data speechocean --out ckpt/A
    python -m apa_tier1.finetune --data l2arctic --l2-root l2arctic/ --out ckpt/B
    python -m apa_tier1.finetune --data l2arctic --l2-root l2arctic/ --init ckpt/A/best --out ckpt/AB --lr 1e-5

Nhãn huấn luyện là chuỗi âm NGƯỜI CHẤM NGHE ĐƯỢC (không phải chuỗi âm chuẩn): âm bị thay lấy
âm nghe được, âm bị bỏ thì bỏ, âm thêm vào thì thêm. Huấn luyện bằng âm chuẩn sẽ dạy model "nghe
thành đúng", làm hỏng khả năng phát hiện lỗi.

Giữ nguyên vocab IPA và lớp đầu ra của model gốc: mỗi âm ARPAbet được viết lại bằng token IPA có
sẵn trong vocab (AA -> ɑː, AH0 -> ə ...), nên pipeline chấm dùng checkpoint mới mà không sửa gì.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import re
import time
from pathlib import Path

import numpy as np

from .bench import _eq, _ph, lev, read_textgrid
from .phones import ARPABET_39, CLASSES, VOWELS, ipa_token_to_class

BASE_MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
SR = 16000
VI_SPEAKERS = ["HQTV", "PNV", "THV", "TLV"]
# Người không phải người Việt trong tập test chuẩn của các bài MDD trên L2-ARCTIC -> dùng làm dev
L2_DEV_DEFAULT = ["NJS", "TNI", "TXHC", "YKWK", "ZHAA"]

# ARPAbet (+ trọng âm) -> token IPA ứng viên, theo thứ tự ưu tiên; "a ɪ" = hai token liên tiếp
ARPA2IPA = {
    "AA": ["ɑː", "ɑ", "a"], "AE": ["æ", "a"], "AH0": ["ə", "ɐ"], "AH": ["ʌ", "ə"],
    "AO": ["ɔː", "ɔ"], "AW": ["aʊ", "a ʊ"], "AY": ["aɪ", "a ɪ"], "EH": ["ɛ", "e"],
    "ER0": ["ɚ", "ə"], "ER": ["ɜː", "ɝ", "ɚ"], "EY": ["eɪ", "e ɪ"], "IH": ["ɪ"],
    "IY": ["iː", "i"], "OW": ["oʊ", "əʊ", "o ʊ"], "OY": ["ɔɪ", "ɔ ɪ"], "UH": ["ʊ"],
    "UW": ["uː", "u"], "B": ["b"], "CH": ["tʃ", "t ʃ"], "D": ["d"], "DH": ["ð"], "F": ["f"],
    "G": ["ɡ", "g"], "HH": ["h"], "JH": ["dʒ", "d ʒ"], "K": ["k"], "L": ["l"], "M": ["m"],
    "N": ["n"], "NG": ["ŋ"], "P": ["p"], "R": ["ɹ", "r"], "S": ["s"], "SH": ["ʃ"],
    "T": ["t"], "TH": ["θ"], "V": ["v"], "W": ["w"], "Y": ["j"], "Z": ["z"], "ZH": ["ʒ"],
    "DX": ["ɾ"], "Q": ["ʔ"],
}


class LabelEncoder:
    """ARPAbet (+trọng âm) -> id token của vocab model; kiểm tra pipeline đọc ngược lại đúng lớp."""

    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab
        self.table: dict[str, list[int]] = {}
        problems = []
        for key, cands in ARPA2IPA.items():
            cls = key.rstrip("0")
            for c in cands:
                toks = c.split()
                if all(t in vocab for t in toks):
                    back = [ipa_token_to_class(t) for t in toks]
                    if len(toks) == 1 and back[0] != cls:
                        problems.append(f"{key}->{c} đọc ngược thành {back[0]}")
                    self.table[key] = [vocab[t] for t in toks]
                    break
            else:
                problems.append(f"{key}: không token nào có trong vocab ({cands})")
        if problems:
            raise ValueError("Bảng ARPAbet->IPA không khớp vocab:\n  " + "\n  ".join(problems))

    def encode(self, seq: list[tuple[str, int | None]]) -> list[int]:
        out = []
        for ph, st in seq:
            key = ph + "0" if ph in ("AH", "ER") and st == 0 else ph
            out.extend(self.table[key])
        return out

    def report(self) -> str:
        inv = {i: t for t, i in self.vocab.items()}
        return "  ".join(f"{k}→{' '.join(inv[i] for i in v)}" for k, v in self.table.items())


# ------------------------------------------------------------------ nhãn L2-ARCTIC

def l2arctic_targets(tg_path, err_policy="canonical"):
    """Chuỗi âm người chấm nghe được: [(ARPAbet, trọng âm|None)], hoặc None nếu bỏ câu.
    err_policy: 'canonical' = âm khó xác định ("err") giữ âm chuẩn; 'drop' = bỏ cả câu."""
    tiers = read_textgrid(tg_path)
    out = []
    for _a, _b, lab in tiers.get("phones") or tiers.get("ref") or []:
        lab = lab.strip()
        if not lab:
            continue
        parts = [x.strip() for x in lab.split(",")]
        st_raw = re.findall(r"[0-2]", parts[0])
        st = int(st_raw[0]) if st_raw else None
        cpl = _ph(parts[0])
        if len(parts) >= 3:
            ppl, typ = _ph(parts[1]), parts[2].strip().lower()[:1]
        else:
            ppl, typ = cpl, "c"
        if typ == "a" or (cpl in ("SIL", "SP", "") and typ != "c"):
            if ppl in ARPABET_39:
                out.append((ppl, 0 if ppl in VOWELS else None))
            elif err_policy == "drop":
                return None
            continue
        if cpl in ("SIL", "SP", "SPN", ""):
            continue
        if cpl not in ARPABET_39:
            return None
        if typ == "d":
            continue
        if typ == "s":
            if ppl in ARPABET_39:
                out.append((ppl, st if ppl in VOWELS else None))
            elif err_policy == "drop":
                return None
            else:
                out.append((cpl, st))
            continue
        out.append((cpl, st))
    return out or None


def l2arctic_items(root, speakers, exclude_ids=()):
    root = Path(root)
    excl = {x.strip() for x in exclude_ids if x.strip()}
    for spk in speakers:
        d = root / spk
        if not (d / "annotation").is_dir():
            print(f"[cảnh báo] thiếu {d}/annotation, bỏ qua người này")
            continue
        for tg in sorted((d / "annotation").glob("*.TextGrid")):
            if tg.stem in excl:
                continue
            wav = d / "wav" / (tg.stem + ".wav")
            if wav.exists():
                yield dict(utt_id=f"{spk}_{tg.stem}", speaker=spk, audio=str(wav), tg=str(tg))


# ------------------------------------------------------------------ nhãn speechocean762

def speechocean_targets(ex):
    """Âm chuẩn + các lỗi chuyên gia ghi nhận (mispronunciations) -> âm nghe được."""
    out = []
    for w in ex["words"]:
        phones = list(w["phones"])
        sub = {}
        for m in w.get("mispronunciations") or []:
            try:
                sub[int(m["index"])] = str(m["pronounced-phone"])
            except (KeyError, ValueError, TypeError):
                continue
        for k, p in enumerate(phones):
            st_raw = re.findall(r"[0-2]", p)
            st = int(st_raw[0]) if st_raw else None
            cp = re.sub(r"[^A-Z]", "", p.upper())
            if cp not in ARPABET_39:
                return None
            if k in sub:
                pp = re.sub(r"[^A-Z]", "", sub[k].upper())
                if "DEL" in pp:
                    continue
                if pp in ARPABET_39:
                    out.append((pp, st if pp in VOWELS else None))
                    continue
            out.append((cp, st))
    return out or None


def speechocean_items(split="train", local=None, limit=None):
    from datasets import Audio, load_dataset
    ds = load_dataset(local or "mispeech/speechocean762", split=split)
    ds = ds.cast_column("audio", Audio(decode=False))
    for k, ex in enumerate(ds):
        if limit and k >= limit:
            break
        tg = speechocean_targets(ex)
        if tg is None:
            continue
        a = ex["audio"]
        yield dict(utt_id=f"so_{split}_{k}", speaker=str(ex.get("speaker", k)),
                   audio_bytes=a.get("bytes"), audio=a.get("path"), targets=tg)


# ------------------------------------------------------------------ audio cache

def load_wave(it, cache: Path):
    from .acoustic import load_audio, load_audio_bytes
    f = cache / f"{it['utt_id']}.npy"
    if f.exists():
        return np.load(f)
    wav = load_audio_bytes(it["audio_bytes"]) if it.get("audio_bytes") else load_audio(it["audio"])
    cache.mkdir(parents=True, exist_ok=True)
    np.save(f, wav.astype(np.float32))
    return wav


def _dev_by_speaker(spk: str, frac: float) -> bool:
    h = int(hashlib.md5(spk.encode()).hexdigest(), 16) % 1000
    return h < frac * 1000


def build_data(a, enc: LabelEncoder):
    """-> (train, dev): mỗi phần tử dict(utt_id, wav, labels, target_classes)."""
    train, dev = [], []
    excl = Path(a.exclude_ids).read_text().split() if a.exclude_ids else []
    sources = []
    if "l2arctic" in a.data:
        spk_all = [p.name for p in Path(a.l2_root).iterdir() if (p / "annotation").is_dir()]
        leak = set(spk_all) & set(VI_SPEAKERS) - set(a.allow_vi)
        spk = [s for s in spk_all if s not in leak]
        for it in l2arctic_items(a.l2_root, spk, excl):
            tg = l2arctic_targets(it["tg"], a.err_policy)
            if tg:
                it["targets"] = tg
                it["is_dev"] = it["speaker"] in a.l2_dev
                sources.append(it)
        print(f"L2-ARCTIC: {len(spk)} người huấn luyện/dev (đã loại người Việt: {sorted(leak)})")
    if "speechocean" in a.data:
        for it in speechocean_items("train", a.so_local, a.limit):
            it["is_dev"] = _dev_by_speaker(it["speaker"], a.so_dev_frac)
            sources.append(it)
    if a.limit:
        sources = sources[: a.limit]
    t0 = time.time()
    for k, it in enumerate(sources):
        wav = load_wave(it, Path(a.cache))
        if len(wav) < SR * 0.3 or len(wav) > SR * a.max_seconds:
            continue
        row = dict(utt_id=it["utt_id"], wav=wav, labels=enc.encode(it["targets"]),
                   target_classes=[p for p, _ in it["targets"]])
        (dev if it["is_dev"] else train).append(row)
        if k % 500 == 0:
            print(f"  đọc audio {k}/{len(sources)} ({time.time() - t0:.0f}s)")
    print(f"Dữ liệu: train {len(train)} câu ({sum(len(r['wav']) for r in train) / SR / 3600:.2f} giờ), "
          f"dev {len(dev)} câu")
    if not train or not dev:
        raise SystemExit("Thiếu dữ liệu train hoặc dev — kiểm tra đường dẫn và danh sách người nói")
    return train, dev


# ------------------------------------------------------------------ huấn luyện

def make_batches(rows, max_seconds, seed):
    rng = random.Random(seed)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["wav"]) + rng.random())
    batches, cur, cur_max = [], [], 0
    for i in order:
        n = len(rows[i]["wav"])
        if cur and max(cur_max, n) * (len(cur) + 1) > max_seconds * SR:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate(rows, idx, fe, device):
    import torch
    wavs = [rows[i]["wav"] for i in idx]
    x = fe(wavs, sampling_rate=SR, padding=True, return_attention_mask=True, return_tensors="pt")
    L = max(len(rows[i]["labels"]) for i in idx)
    lab = torch.full((len(idx), L), -100, dtype=torch.long)
    for k, i in enumerate(idx):
        lab[k, : len(rows[i]["labels"])] = torch.tensor(rows[i]["labels"])
    am = x.get("attention_mask")
    return x.input_values.to(device), (am.to(device) if am is not None else None), lab.to(device)


def dev_per(model, fe, rows, groups, device, fp16):
    import torch

    from .acoustic import _logsumexp_groups
    from .ctc import greedy_decode
    model.eval()
    err = n = 0
    with torch.inference_mode():
        for r in rows:
            x = fe(r["wav"], sampling_rate=SR, return_tensors="pt").input_values.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                lg = model(x).logits[0].float()
            lp = torch.log_softmax(lg, -1).cpu().numpy()
            hyp = [CLASSES[c] for c, _, _ in greedy_decode(_logsumexp_groups(lp, groups))]
            err += lev(r["target_classes"], hyp, _eq)
            n += len(r["target_classes"])
    model.train()
    return err / max(n, 1)


def save_ckpt(model, fe, vocab, path: Path, meta: dict):
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    fe.save_pretrained(path)
    (path / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (path / "apa_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def seed_everything(seed: int, torch):
    """Seed Python, NumPy and PyTorch; request deterministic kernels where supported."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def runtime_metadata(torch) -> dict:
    versions = {}
    for distribution in ("numpy", "torch", "transformers", "huggingface-hub", "datasets"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        "python_version": platform.python_version(),
        "package_versions": versions,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_version": torch.version.cuda,
        "deterministic_algorithms": True,
    }


def safe_reference(value: str | None) -> str | None:
    """Keep a useful source label without recording a local or Drive absolute path."""
    if not value:
        return None
    path = Path(value)
    is_windows_absolute = bool(re.match(r"^[A-Za-z]:[\\/]", value))
    if path.is_absolute() or value.startswith(("/", "\\")) or is_windows_absolute:
        parts = [part for part in re.split(r"[\\/]", value) if part and not part.endswith(":")]
        return "/".join(parts[-2:])
    return value


def train(a):
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    from .acoustic import build_groups, load_vocab

    seed_everything(a.seed, torch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = device == "cuda" and not a.no_fp16
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    init = a.init
    start_epoch = 0
    state_f = out / "last" / "train_state.json"
    if a.resume and state_f.exists():
        st = json.loads(state_f.read_text())
        init, start_epoch = str(out / "last"), st["epoch"]
        print(f"Tiếp tục từ {init}, đã xong {start_epoch} epoch (optimizer khởi tạo lại)")

    vocab = load_vocab(init)
    enc = LabelEncoder(vocab)
    print("Bảng nhãn:", enc.report())
    model = Wav2Vec2ForCTC.from_pretrained(init, ctc_loss_reduction="mean", ctc_zero_infinity=True,
                                           mask_time_prob=a.mask_time_prob, layerdrop=a.layerdrop)
    try:
        fe = Wav2Vec2FeatureExtractor.from_pretrained(init)
    except Exception:
        fe = Wav2Vec2FeatureExtractor(sampling_rate=SR, do_normalize=True, return_attention_mask=True)
    groups, _ = build_groups(vocab, model.config.pad_token_id)
    model.freeze_feature_encoder()
    if a.freeze_layers:
        for layer in model.wav2vec2.encoder.layers[: a.freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
    if not a.no_grad_ckpt:
        model.gradient_checkpointing_enable()
    model.to(device).train()

    train_rows, dev_rows = build_data(a, enc)
    if a.dev_limit:
        dev_rows = dev_rows[: a.dev_limit]

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(make_batches(train_rows, a.batch_seconds, 0)) / a.accum)
    total = steps_per_epoch * a.epochs
    warm = int(total * a.warmup)

    def lr_at(step):
        if step < warm:
            return (step + 1) / max(warm, 1)
        return max(0.0, (total - step) / max(total - warm, 1))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    for _ in range(start_epoch * steps_per_epoch):
        sched.step()
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)

    log_f = out / "log.csv"
    best = float("inf")
    if (out / "best" / "apa_meta.json").exists():
        best = json.loads((out / "best" / "apa_meta.json").read_text()).get("dev_per", best)
    elif start_epoch == 0:
        base = dev_per(model, fe, dev_rows, groups, device, fp16)
        print(f"PER dev của model ban đầu: {base:.4f}")
        with log_f.open("w", newline="") as f:
            csv.writer(f).writerows([["epoch", "train_loss", "dev_per", "lr", "seconds"], [0, "", round(base, 4), "", ""]])
    meta = dict(init=safe_reference(a.init), data=a.data, lr=a.lr, epochs=a.epochs, l2_dev=a.l2_dev,
                exclude_ids=Path(a.exclude_ids).name if a.exclude_ids else None,
                err_policy=a.err_policy, seed=a.seed,
                **runtime_metadata(torch))

    for ep in range(start_epoch, a.epochs):
        t0 = time.time()
        batches = make_batches(train_rows, a.batch_seconds, a.seed + ep)
        tot, cnt = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for b, idx in enumerate(batches):
            x, am, lab = collate(train_rows, idx, fe, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                loss = model(x, attention_mask=am, labels=lab).loss / a.accum
            scaler.scale(loss).backward()
            if (b + 1) % a.accum == 0 or b + 1 == len(batches):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if torch.isfinite(loss):
                tot += loss.item() * a.accum
                cnt += 1
            if b % 50 == 0:
                print(f"  epoch {ep + 1} batch {b}/{len(batches)} loss {tot / max(cnt, 1):.3f}")
        per = dev_per(model, fe, dev_rows, groups, device, fp16)
        dt = time.time() - t0
        print(f"[epoch {ep + 1}/{a.epochs}] loss {tot / max(cnt, 1):.3f}  PER dev {per:.4f}  ({dt / 60:.1f} phút)")
        with log_f.open("a", newline="") as f:
            csv.writer(f).writerow([ep + 1, round(tot / max(cnt, 1), 4), round(per, 4), sched.get_last_lr()[0], int(dt)])
        save_ckpt(model, fe, vocab, out / "last", {**meta, "epoch": ep + 1, "dev_per": per})
        (out / "last" / "train_state.json").write_text(json.dumps({"epoch": ep + 1}))
        if per < best:
            best = per
            save_ckpt(model, fe, vocab, out / "best", {**meta, "epoch": ep + 1, "dev_per": per})
            print(f"  -> lưu checkpoint tốt nhất vào {out / 'best'}")
    print(f"Xong. PER dev tốt nhất {best:.4f}. Checkpoint: {out / 'best'}")
    first = list(csv.reader(log_f.open()))[1:2]
    if first and first[0][0] == "0" and best >= float(first[0][2]):
        print(f"[cảnh báo] PER dev không tốt hơn model ban đầu ({first[0][2]}): thử lr nhỏ hơn hoặc thêm dữ liệu")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", choices=["l2arctic", "speechocean"], required=True,
                    help="một bộ (A hoặc B) hoặc cả hai (huấn luyện trộn)")
    ap.add_argument("--init", default=BASE_MODEL, help="model gốc hoặc checkpoint (ví dụ ckpt/A/best)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--l2-root")
    ap.add_argument("--l2-dev", nargs="*", default=L2_DEV_DEFAULT)
    ap.add_argument("--allow-vi", nargs="*", default=[], help="KHÔNG dùng: chỉ để thử nghiệm có chủ đích")
    ap.add_argument("--exclude-ids", help="file chứa mã câu L2-ARCTIC cần loại, ví dụ arctic_a0001")
    ap.add_argument("--err-policy", choices=["canonical", "drop"], default="canonical")
    ap.add_argument("--so-local")
    ap.add_argument("--so-dev-frac", type=float, default=0.1)
    ap.add_argument("--cache", default=".cache/apa_tier1/finetune",
                    help="thư mục cache audio tương đối với thư mục hiện tại")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--batch-seconds", type=float, default=80, help="tổng giây audio (đã đệm) mỗi batch")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--freeze-layers", type=int, default=0)
    ap.add_argument("--mask-time-prob", type=float, default=0.05)
    ap.add_argument("--layerdrop", type=float, default=0.05)
    ap.add_argument("--max-seconds", type=float, default=20)
    ap.add_argument("--limit", type=int, default=None, help="chỉ dùng N câu (thử nhanh)")
    ap.add_argument("--dev-limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    a = ap.parse_args(argv)
    if "l2arctic" in a.data and not a.l2_root:
        ap.error("--l2-root là bắt buộc khi dùng l2arctic")
    train(a)


if __name__ == "__main__":
    main()
