"""One text form for references and model output, so that style differences do not count as errors."""

import re
import unicodedata

ONES = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
TONES = {"a": "àáảãạ", "e": "èéẻẽẹ", "y": "ỳýỷỹỵ"}
FIRST = {"o": "òóỏõọ", "u": "ùúủũụ"}


def _below_thousand(n: int, full: bool) -> list[str]:
    h, t, o = n // 100, n // 10 % 10, n % 10
    out = [ONES[h], "trăm"] if h or full else []
    if t == 0:
        if o:
            out += (["lẻ"] if out else []) + [ONES[o]]
        return out
    out += ["mười"] if t == 1 else [ONES[t], "mươi"]
    if o:
        special = {5: "lăm"} if t == 1 else {1: "mốt", 5: "lăm"}
        out.append(special.get(o, ONES[o]))
    return out


def number_words(n: int) -> str:
    """Read a whole number aloud in Vietnamese."""
    if n == 0:
        return ONES[0]
    if n >= 10**12:
        return " ".join(ONES[int(d)] for d in str(n))
    out: list[str] = []
    for size, name in ((10**9, "tỷ"), (10**6, "triệu"), (10**3, "nghìn"), (1, "")):
        part, n = n // size, n % size
        if part:
            out += _below_thousand(part, full=bool(out)) + ([name] if name else [])
    return " ".join(out)


def _read_number(m: re.Match) -> str:
    s = m.group(0)
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", s):
        return f" {number_words(int(re.sub(r'[.,]', '', s)))} "
    whole, _, frac = s.replace(",", ".").partition(".")
    if not frac:
        lead = "không " * (len(whole) - len(whole.lstrip("0"))) if len(whole) > 1 and whole[0] == "0" else ""
        return f" {lead}{number_words(int(whole)) if int(whole) or not lead else ''} "
    tail = number_words(int(frac)) if frac[0] != "0" else " ".join(ONES[int(d)] for d in frac)
    return f" {number_words(int(whole))} phẩy {tail} "


def _old_tone_place(s: str) -> str:
    """Write hoà, khoẻ, thuý as hòa, khỏe, thúy."""
    for first, second in (("o", "a"), ("o", "e"), ("u", "y")):
        for i, marked in enumerate(TONES[second]):
            s = re.sub(rf"(?<!q){first}{marked}\b", FIRST[first][i] + second, s)
    return s


# One spelling for names that Vietnamese texts write in several ways.
SPELLING = {
    "axit": "acid",
    "axít": "acid",
    "cafein": "caffeine",
    "caffein": "caffeine",
    "carotenoit": "carotenoid",
    "clorid": "chloride",
    "colagen": "collagen",
    "enzim": "enzyme",
    "gam": "gram",
    "gluco": "glucose",
    "glucoza": "glucose",
    "hocmon": "hormone",
    "hodkin": "hodgkin",
    "hydroclorid": "hydrochloride",
    "lipit": "lipid",
    "parkison": "parkinson",
    "peptit": "peptide",
    "tỉ": "tỷ",
}


def _one_spelling(word: str) -> str:
    """ "colagen" is collagen, "nicotin" is nicotine: a last silent e of a long name is not counted."""
    word = SPELLING.get(word, word)
    return word[:-1] if len(word) >= 6 and word.isascii() and re.search(r"[dlmnrt]e$", word) else word


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower().replace("%", " phần trăm ")
    s = re.sub(
        r"\d+(?:[.,]\d+)*",
        lambda m: (
            _read_number(m)
            if m.group(0).count(".") + m.group(0).count(",") < 2 or re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", m.group(0))
            else re.sub(r"\d+", _read_number, m.group(0))
        ),
        s,
    )
    s = re.sub(r"[^\w\s]|_", " ", s)
    s = re.sub(r"\blinh\b(?= (?:một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín)\b)", "lẻ", s)
    s = re.sub(r"\bngàn\b", "nghìn", s)
    return " ".join(_one_spelling(w) for w in _old_tone_place(s).split())


def is_english(text: str) -> bool:
    """A sentence without Vietnamese in it: four words or more and marks on fewer than one in ten."""
    words = re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", text))
    return len(words) >= 4 and sum(not w.isascii() for w in words) < 0.1 * len(words)
