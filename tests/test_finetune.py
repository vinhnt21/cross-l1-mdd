"""Kiểm thử phần chuẩn bị nhãn fine-tune (không cần GPU, không cần mạng)."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apa_tier1.finetune import (LabelEncoder, l2arctic_targets, safe_reference,
                                seed_everything, speechocean_targets)  # noqa: E402
from apa_tier1.phones import ipa_token_to_class  # noqa: E402
from apa_tier1.textgrid import write_textgrid  # noqa: E402

VOCAB = {t: i for i, t in enumerate(
    "<pad> <s> </s> <unk> p b t d k ɡ f v θ ð s z ʃ ʒ h tʃ dʒ m n ŋ l ɹ w j iː ɪ ɛ æ ə ʌ ɑː ɔː ʊ uː ɜː ɚ "
    "aɪ aʊ eɪ oʊ ɔɪ ɾ ʔ".split())}


def test_l2arctic_targets():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.TextGrid"
        # "writes page": bỏ /s/, thêm /ɪ z/ sau page, /eɪ/ khó xác định (err)
        ph = ["sil", "R", "AY1", "T", "S,sil,d", "P", "EY1,err,s", "JH", "sil,IH,a", "sil,Z,a", "sil"]
        write_textgrid(p, 2.0, {"words": [(0.1, 0.5, "writes"), (0.5, 1.0, "page")],
                                "phones": [(0.1 * k, 0.1 * k + 0.1, x) for k, x in enumerate(ph)]})
        t = l2arctic_targets(p)
        assert [x for x, _ in t] == ["R", "AY", "T", "P", "EY", "JH", "IH", "Z"], t
        assert l2arctic_targets(p, "drop") is None


def test_speechocean_targets():
    ex = {"words": [
        {"phones": ["TH", "IH0", "NG", "K"], "mispronunciations": [{"canonical-phone": "TH", "index": 0, "pronounced-phone": "T"}]},
        {"phones": ["B", "EH1", "D"], "mispronunciations": [{"canonical-phone": "D", "index": 2, "pronounced-phone": "<DEL>"}]},
    ]}
    t = speechocean_targets(ex)
    assert [x for x, _ in t] == ["T", "IH", "NG", "K", "B", "EH"], t


def test_encoder_roundtrip():
    enc = LabelEncoder(VOCAB)
    inv = {i: s for s, i in VOCAB.items()}
    ids = enc.encode([("AH", 0), ("AH", 1), ("ER", 0), ("ER", 1), ("T", None), ("DX", None)])
    toks = [inv[i] for i in ids]
    assert toks == ["ə", "ʌ", "ɚ", "ɜː", "t", "ɾ"], toks
    for key, v in enc.table.items():
        if len(v) == 1:
            assert ipa_token_to_class(inv[v[0]]) == key.rstrip("0"), key


def test_seed_everything_and_path_redaction():
    import random

    import torch

    seed_everything(23, torch)
    first = (random.random(), float(np.random.rand()), torch.rand(1).item())
    seed_everything(23, torch)
    second = (random.random(), float(np.random.rand()), torch.rand(1).item())
    assert first == second
    assert safe_reference("/content/drive/user/AB/best") == "AB/best"
    assert safe_reference("facebook/wav2vec2-xlsr-53-espeak-cv-ft") == \
        "facebook/wav2vec2-xlsr-53-espeak-cv-ft"


if __name__ == "__main__":
    test_l2arctic_targets(); test_speechocean_targets(); test_encoder_roundtrip()
    test_seed_everything_and_path_redaction()
    print("OK")
