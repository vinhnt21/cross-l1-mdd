"""Scoring and decision model of the review tool.

A frozen phone recogniser gives two signals per expected phone (GOP, free decoding). A fixed logistic
regression combines them with a per-phone error rate. The rate starts from learners of other first languages
and moves towards the class as the teacher confirms or corrects phones. No model is fine-tuned.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from apa_tier1.g2p import Lexicon, build_reference  # noqa: E402
from apa_tier1.pipeline import score_utterance  # noqa: E402
from apa_tier1.scoring import Config  # noqa: E402

SR = 16000
MIN_S, MAX_S = 0.4, 30.0


class InputError(ValueError):
    """A problem the user can fix; `code` selects the message shown in the page."""

    def __init__(self, code, detail=""):
        super().__init__(code)
        self.code, self.detail = code, detail


class Decision:
    def __init__(self, path=HERE / "model.json"):
        m = json.loads(Path(path).read_text())
        self.w, self.b, self.thr, self.K = m["weights"], m["intercept"], m["threshold"], m["K"]
        self.r0, self.default = m["rates"], m["default_rate"]

    def rate(self, phone, counts):
        """counts: {phone: (reviewed, errors)} from fully reviewed recordings."""
        n, e = counts.get(phone, (0, 0))
        return (self.K * self.r0.get(phone, self.default) + e) / (self.K + n)

    def margin(self, p, counts):
        """Positive when the phone should be shown to the teacher."""
        r = min(max(self.rate(p["phone"], counts), .005), .995)
        w = self.w
        return (w["gop"] * min(max(p["gop"], -15), 10) + w["fd"] * p["fd"] + w["tol"] * p["tol"]
                + w["logit_rate"] * math.log(r / (1 - r)) + self.b - self.thr)


class Recogniser:
    def __init__(self, name, device=None):
        self.name, self.device, self.model, self.lex = name, device, None, Lexicon()

    def load(self):
        if self.model is None:
            import torch
            from apa_tier1.acoustic import PhoneModel

            dev = self.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
            self.model, self.device = PhoneModel(self.name, dev), dev

    def check_text(self, text):
        words, oov = build_reference(text, self.lex)
        if not words:
            raise InputError("no_words")
        if oov:
            raise InputError("unknown_words", ", ".join(dict.fromkeys(oov)))
        if len(words) > 60:
            raise InputError("text_too_long")

    def score(self, wav, text):
        """wav: float32 mono 16 kHz. Returns one dict per expected phone."""
        self.check_text(text)
        self.load()
        logp, _ = self.model.class_logprobs(wav)
        words, _ = build_reference(text, self.lex)
        need = sum(min(len(v) for v in w.variants) for w in words)
        if len(logp) < need:
            raise InputError("too_short_for_text")
        _, _, phones, _, _ = score_utterance(logp, text, self.lex, Config(), self.model.ratio / SR)
        out = []
        for p in phones:
            alt = p["gop_alt"]
            heard = p["fd_label"][2:] if p["fd_label"].startswith("S:") else "" if p["fd_label"] == "D" else None
            if heard is None:
                heard = "" if alt == "<del>" else alt
            out.append(dict(word_index=p["word_index"], word=p["word"], pos=p["phone_pos"], phone=p["ref_phone"], start=p["start_s"],
                            end=p["end_s"], gop=float(p["gop"]), fd=int(p["fd_label"] != "C"), tol=int(bool(p["tolerance"])), guess=heard))
        return out


def decode_audio(data):
    """Any format ffmpeg reads -> float32 mono 16 kHz. A file is used because MP4 cannot be read from a pipe."""
    import subprocess

    from apa_tier1.acoustic import load_audio

    with tempfile.NamedTemporaryFile(suffix=".audio") as f:
        f.write(data)
        f.flush()
        try:
            wav = load_audio(f.name)
        except subprocess.CalledProcessError:
            raise InputError("bad_audio") from None
    dur = len(wav) / SR
    if dur < MIN_S:
        raise InputError("audio_too_short")
    if dur > MAX_S:
        raise InputError("audio_too_long")
    if float(abs(wav).max()) < 0.005:
        raise InputError("silent")
    return wav
