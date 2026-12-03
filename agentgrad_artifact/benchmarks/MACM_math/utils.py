import math
import re
from fractions import Fraction
from typing import List, Optional


# -----------------------------
# Boxed answer extraction
# -----------------------------

def extract_boxed(text: str) -> Optional[str]:
    """
    Nested-brace extractor for answers like:
      \\boxed{\\frac{1}{2}}
    Returns the content inside the last \\boxed{...}.
    """
    if not isinstance(text, str):
        return None

    key = r"\boxed{"
    start = text.rfind(key)
    if start < 0:
        return None

    i = start + len(key)
    depth = 1
    buf = []

    while i < len(text):
        c = text[i]
        if c == "{":
            depth += 1
            buf.append(c)
        elif c == "}":
            depth -= 1
            if depth == 0:
                return "".join(buf).strip()
            buf.append(c)
        else:
            buf.append(c)
        i += 1

    return None


def extract_boxed_or_fallback(text: str) -> str:
    boxed = extract_boxed(text)
    if boxed is not None and boxed.strip():
        return boxed.strip()

    if text is None:
        return ""

    text = str(text).strip()

    # common final-answer prefix cleanup
    text = re.sub(r"(?i)^final answer\s*[:：]\s*", "", text).strip()
    text = re.sub(r"(?i)^answer\s*[:：]\s*", "", text).strip()

    return text


# -----------------------------
# Answer normalization / equivalence
# -----------------------------

def _strip_latex_wrappers(s: str) -> str:
    s = s.strip()
    s = s.replace("$", "")
    s = s.replace(r"\left", "")
    s = s.replace(r"\right", "")
    s = s.replace(r"\,", "")
    s = s.replace(r"\!", "")
    s = s.replace(r"\;", "")
    s = s.replace(r"\:", "")
    s = s.replace(r"\dfrac", r"\frac")
    s = s.replace(r"\tfrac", r"\frac")
    s = s.strip()

    while len(s) >= 2 and s[0] in "({" and s[-1] in ")}":
        s = s[1:-1].strip()

    s = s.rstrip(".")
    return s


def normalize_answer(text: str) -> str:
    """
    Conservative normalization.
    Keeps symbolic structure but removes superficial formatting.
    """
    text = extract_boxed_or_fallback(text)
    text = _strip_latex_wrappers(text)

    replacements = {
        r"\cdot": "*",
        r"\times": "*",
        r"\div": "/",
        r"\sqrt ": r"\sqrt",
    }
    for a, b in replacements.items():
        text = text.replace(a, b)

    text = re.sub(r"\s+", "", text)
    return text


def _latex_frac_to_fraction(s: str) -> Optional[Fraction]:
    s = normalize_answer(s)
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if not m:
        return None

    num = int(m.group(1))
    den = int(m.group(2))
    if den == 0:
        return None
    return Fraction(num, den)


def _to_fraction(s: str) -> Optional[Fraction]:
    s_norm = normalize_answer(s)

    frac = _latex_frac_to_fraction(s_norm)
    if frac is not None:
        return frac

    try:
        return Fraction(s_norm)
    except Exception:
        pass

    try:
        val = float(s_norm)
        if math.isfinite(val):
            return Fraction(val).limit_denominator(10**6)
    except Exception:
        pass

    return None


def _split_list_answer(s: str) -> Optional[List[str]]:
    s = normalize_answer(s)
    if "," not in s:
        return None
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if len(parts) <= 1:
        return None
    return parts


def answer_equiv(pred: str, gold: str, tol: float = 1e-6) -> bool:
    """
    MATH-style answer equivalence.
    Initial scope:
      - normalized exact match
      - integer/decimal/fraction equivalence
      - simple comma-list exact or order-insensitive match
    """
    p = normalize_answer(pred)
    g = normalize_answer(gold)

    if not p or not g:
        return False

    if p == g:
        return True

    pf = _to_fraction(p)
    gf = _to_fraction(g)
    if pf is not None and gf is not None:
        return abs(float(pf) - float(gf)) <= tol

    p_list = _split_list_answer(p)
    g_list = _split_list_answer(g)
    if p_list is not None and g_list is not None:
        if p_list == g_list:
            return True
        return sorted(p_list) == sorted(g_list)

    return False
