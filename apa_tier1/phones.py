"""Bộ âm vị dùng chung cho Tầng 1.

- 39 ký hiệu ARPAbet của CMUdict (không dấu trọng âm) là "không gian chuẩn".
- Ngoài 39 âm còn 3 lớp phụ: DX (âm vỗ [ɾ]), Q (âm tắc thanh hầu [ʔ]) và OTHER
  (âm không thuộc tiếng Anh). Ba lớp này cần để máy không ép mọi âm lạ vào 39 âm.
- Mọi model âm vị đầu ra IPA (wav2vec2-*-espeak-cv-ft, model TIMIT-IPA...) đều được
  quy về không gian này bằng IPA_TO_ARPA, nên có thể gộp (ensemble) nhiều model.

Bảng ánh xạ là giả định có thể chỉnh: sửa trực tiếp ở đây rồi chạy lại.
"""
from __future__ import annotations

import re
import unicodedata

ARPABET_39 = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P",
    "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
]
EXTRA = ["DX", "Q", "OTHER"]
BLANK = "<b>"
# Thứ tự lớp trong ma trận log-xác suất đã gộp: blank luôn ở chỉ số 0.
CLASSES = [BLANK] + ARPABET_39 + EXTRA
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY",
          "OW", "OY", "UH", "UW"}

# IPA (đã chuẩn hoá: bỏ dấu dài, trọng âm, bật hơi...) -> lớp ARPAbet.
IPA_TO_ARPA = {
    # nguyên âm đơn
    "i": "IY", "ɪ": "IH", "ᵻ": "IH", "ɨ": "IH", "y": "OTHER",
    "e": "EH", "ɛ": "EH", "æ": "AE", "a": "AE",
    "ə": "AH", "ɐ": "AH", "ʌ": "AH", "ɜ": "ER", "ɚ": "ER", "ɝ": "ER",
    "ɑ": "AA", "ɒ": "AA", "ɔ": "AO", "o": "OW",
    "u": "UW", "ʊ": "UH", "ɯ": "OTHER", "ɤ": "OTHER", "ø": "OTHER", "œ": "OTHER",
    # nguyên âm đôi (eSpeak xuất thành một token)
    "aɪ": "AY", "ɑɪ": "AY", "ʌɪ": "AY", "aʊ": "AW", "ɑʊ": "AW", "eɪ": "EY",
    "oʊ": "OW", "əʊ": "OW", "ɔɪ": "OY", "oɪ": "OY",
    "ɪə": "IH", "iə": "IY", "eə": "EH", "ɛə": "EH", "ʊə": "UH", "ɛɹ": "EH",
    "ɑɹ": "AA", "ɔɹ": "AO", "ɪɹ": "IH", "ʊɹ": "UH", "aɪɚ": "AY", "aɪə": "AY",
    "aʊɚ": "AW", "aʊə": "AW", "oːɹ": "AO", "ɜːɹ": "ER", "ɚː": "ER",
    # phụ âm
    "p": "P", "b": "B", "t": "T", "d": "D", "k": "K", "g": "G", "ɡ": "G",
    "f": "F", "v": "V", "θ": "TH", "ð": "DH", "s": "S", "z": "Z",
    "ʃ": "SH", "ʒ": "ZH", "h": "HH", "ɦ": "HH", "x": "OTHER",
    "tʃ": "CH", "dʒ": "JH", "ts": "OTHER", "dz": "OTHER", "tɕ": "OTHER",
    "m": "M", "n": "N", "ŋ": "NG", "ɲ": "OTHER",
    "l": "L", "ɫ": "L", "ɬ": "OTHER", "ɹ": "R", "r": "R", "ɻ": "R", "ʁ": "OTHER",
    "w": "W", "ʍ": "W", "j": "Y", "ʔ": "Q", "ɾ": "DX", "ɾ̃": "DX",
    "ç": "OTHER", "ɣ": "OTHER", "β": "OTHER", "ɸ": "OTHER", "ʂ": "OTHER",
    "ʐ": "OTHER", "ɕ": "OTHER", "ʑ": "OTHER", "c": "OTHER", "ɟ": "OTHER",
    "q": "OTHER", "ʎ": "OTHER", "ɭ": "L", "ɳ": "N", "ɖ": "D", "ʈ": "T",
    "ɓ": "B", "ɗ": "D",
}

SPECIAL_TOKENS = {"<pad>", "<s>", "</s>", "<unk>", "|", "[PAD]", "[UNK]", "<blank>", "<eps>"}

_STRIP = re.compile("[ːˑˈˌ̩̯̃ʰʷʲˠˤ̥̬̊̚͡‿̪̺̻̹̜̟̠̝̞̘̙̈̽̆]")


def normalize_ipa(tok: str) -> str:
    """Bỏ dấu dài, trọng âm, bật hơi, vô thanh hoá... giữ phần lõi của âm."""
    tok = unicodedata.normalize("NFD", tok)
    tok = _STRIP.sub("", tok)
    return unicodedata.normalize("NFC", tok)


def ipa_token_to_class(tok: str) -> str | None:
    """Trả về lớp ARPAbet/EXTRA cho một token của model, None nếu là token đặc biệt."""
    if tok in SPECIAL_TOKENS:
        return None
    raw = unicodedata.normalize("NFC", tok)
    for cand in (raw, normalize_ipa(raw), normalize_ipa(raw).replace("ɚ", "ə")):
        if cand in IPA_TO_ARPA:
            return IPA_TO_ARPA[cand]
    # nguyên âm đôi/âm ghép chưa có trong bảng: lấy ký tự đầu nếu nhận ra được
    n = normalize_ipa(raw)
    if n and n[0] in IPA_TO_ARPA:
        return IPA_TO_ARPA[n[0]]
    return "OTHER"


# ---- Biến thể chấp nhận (không tính lỗi) ---------------------------------
# "Chấp nhận cả giọng Mỹ và giọng Anh, chỉ tính lỗi khi lệch cả hai chuẩn".
# key = (âm chuẩn, trọng âm hay không) -> tập lớp coi là đúng.
def accepted_variants(phone: str, stressed: bool | None = None) -> set[str]:
    acc = {phone}
    if phone == "T":
        acc |= {"DX", "Q"}          # water [ɾ], button [ʔ]
    elif phone == "D":
        acc |= {"DX"}
    elif phone in ("AA", "AO"):
        acc |= {"AA", "AO"}         # LOT/THOUGHT Mỹ gộp, Anh [ɒ]
    elif phone == "AH" and not stressed:
        acc |= {"IH", "ER"}         # schwa không trọng âm: [ə] ~ [ᵻ] ~ [ɚ]
    elif phone == "IH" and not stressed:
        acc |= {"AH"}
    elif phone == "ER" and not stressed:
        acc |= {"AH"}               # giọng Anh không cuốn lưỡi: [ə]
    elif phone == "ER":
        acc |= {"ER"}
    elif phone == "OW":
        acc |= {"OW"}
    elif phone == "R":
        acc |= {"R"}
    return acc
