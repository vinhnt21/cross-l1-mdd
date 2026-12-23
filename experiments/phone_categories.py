"""Phone categories by position in the word (RQ2)."""
import numpy as np
import pandas as pd

VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}


def categorize(ph: pd.DataFrame) -> pd.DataFrame:
    ph = ph.copy()
    key = ["utt_id", "word_index"]
    ph["n_in_word"] = ph.groupby(key)["phone_pos"].transform("max") + 1
    ph["is_vowel"] = ph["ref_phone"].isin(VOWELS)
    # position of first / last vowel in the word
    vpos = ph[ph["is_vowel"]].groupby(key)["phone_pos"].agg(["min", "max"]).rename(
        columns={"min": "v_first", "max": "v_last"})
    ph = ph.join(vpos, on=key)
    ph["word_final"] = ph["phone_pos"] == ph["n_in_word"] - 1
    prev = ph.groupby(key)["ref_phone"].shift(1)
    ph["prev_is_cons"] = prev.notna() & ~prev.isin(VOWELS)
    cons = ~ph["is_vowel"]
    ph["slot"] = np.select(
        [ph["is_vowel"], cons & (ph["phone_pos"] < ph["v_first"].fillna(99)),
         cons & (ph["phone_pos"] > ph["v_last"].fillna(-1))],
        ["vowel", "onset", "coda"], default="medial")
    cat = np.full(len(ph), "", dtype=object)
    rp = ph["ref_phone"].to_numpy()
    wf = ph["word_final"].to_numpy()
    cl = ph["prev_is_cons"].to_numpy()
    slot = ph["slot"].to_numpy()
    for i in range(len(ph)):
        if slot[i] == "vowel":
            cat[i] = "V: vowel"
        elif rp[i] in ("TH", "DH"):
            cat[i] = "C: /θ ð/ any position"
        elif wf[i] and rp[i] in ("S", "Z"):
            cat[i] = "C: word-final /s z/" + (" after C" if cl[i] else " after V")
        elif wf[i] and rp[i] in ("T", "D"):
            cat[i] = "C: word-final /t d/" + (" after C" if cl[i] else " after V")
        elif slot[i] == "coda" and wf[i]:
            cat[i] = "C: other word-final C"
        elif slot[i] == "onset":
            cat[i] = "C: onset C"
        else:
            cat[i] = "C: other C"
    ph["category"] = cat
    return ph
