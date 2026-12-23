"""Kiểm thử bench.py bằng bộ L2-ARCTIC và speechocean762 giả (không cần model, không cần mạng)."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from apa_tier1.bench import eval_l2arctic, eval_speechocean, parse_l2arctic, read_textgrid  # noqa: E402
from apa_tier1.g2p import Lexicon, build_reference  # noqa: E402
from apa_tier1.scoring import Config  # noqa: E402
from apa_tier1.textgrid import write_textgrid  # noqa: E402
from test_synthetic import SPOKEN, TEXT, synth_logp  # noqa: E402

# nhãn kiểu L2-ARCTIC cho câu tổng hợp: (word_index, nhãn các âm)
ANN = {1: ["R", "AY1", "T", "S,sil,d"], 5: ["P", "EY1", "JH", "sil,IH,a", "sil,Z,a"],
       8: ["TH,T,s", "IH1", "NG", "K"], 10: ["B", "EH1", "D", "sil,AH,a"]}


def make_l2arctic(root: Path, n=4):
    lex = Lexicon()
    words, _ = build_reference(TEXT, lex)
    for k in range(n):
        spk = root / "TLV"
        (spk / "annotation").mkdir(parents=True, exist_ok=True)
        (spk / "wav").mkdir(exist_ok=True)
        t, wt, pt = 0.1, [], []
        for w in words:
            v = w.variants[1] if w.index in (4, 6, 11) else w.variants[0]   # every /ɛvri/, "and" dạng mạnh
            labs = ANN.get(w.index, v)
            ws = t
            for lab in labs:
                pt.append((t, t + 0.08, lab)); t += 0.08
            wt.append((ws, t, w.text.lower())); t += 0.05
        write_textgrid(spk / "annotation" / f"arctic_a{k:04d}.TextGrid", t + 0.1,
                       {"words": wt, "phones": pt})
        (spk / "wav" / f"arctic_a{k:04d}.wav").write_bytes(b"")


def test_all():
    with tempfile.TemporaryDirectory() as d:
        root, cache = Path(d) / "l2", Path(d) / "cache"
        make_l2arctic(root)
        tg = read_textgrid(root / "TLV/annotation/arctic_a0000.TextGrid")
        assert set(tg) == {"words", "phones"}
        prons, gold, ins, perceived = parse_l2arctic(root / "TLV/annotation/arctic_a0000.TextGrid")
        assert prons[1] == ("writes", ["R", "AY1", "T", "S"]), prons[1]
        assert [g["label"] for g in gold if g["word_index"] == 8][0] == "S"
        assert ins[(5, 2)] == ["IH", "Z"] and ins[(10, 2)] == ["AH"], ins
        items = []
        (cache / "fake").mkdir(parents=True)
        for k in range(4):
            uid = f"TLV_arctic_a{k:04d}"
            np.savez(cache / "fake" / f"{uid}.npz", logp=synth_logp(SPOKEN, seed=k), frame_s=0.02, ipa="")
            items.append(dict(utt_id=uid, speaker="TLV", audio="", tg=str(root / f"TLV/annotation/arctic_a{k:04d}.TextGrid")))
        r = eval_l2arctic(items, cache, ["fake"], Config())
        print("Synthetic L2-ARCTIC:", r)
        assert r["MDD_F1"] == 1.0 and r["INS_F1"] == 1.0 and r["PER"] < 0.05 and r["DA"] == 1.0, r

        # speechocean giả: âm sai có acc thấp
        so = []
        for k in range(4):
            uid = f"so_{k}"
            np.savez(cache / "fake" / f"{uid}.npz", logp=synth_logp(SPOKEN, seed=10 + k), frame_s=0.02, ipa="")
            p2, g2, _, _ = parse_l2arctic(items[k]["tg"])
            gold = [dict(word_index=g["word_index"], pos=g["pos"], canon=g["canon"],
                         acc=2.0 if g["label"] == "C" else 0.0) for g in g2]
            so.append(dict(utt_id=uid, prons=[(w, [x.rstrip("012") for x in p]) for w, p in p2], gold=gold,
                           word_acc=[10] * len(p2), utt_acc=8, text=TEXT))
        r2 = eval_speechocean(so, cache, ["fake"], Config())
        print("Synthetic speechocean:", r2)
        assert r2["AUC_gop"] > 0.95 and r2["MDD_F1@1"] == 1.0, r2


if __name__ == "__main__":
    test_all()
    print("OK")
