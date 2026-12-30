import math
import re
from fractions import Fraction
from typing import List, Optional, Tuple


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

def _strip_latex_wrappers(s: str, *, preserve_delimiters: bool = False) -> str:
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

    if not preserve_delimiters:
        while len(s) >= 2 and s[0] in "({" and s[-1] in ")}":
            s = s[1:-1].strip()

    s = s.rstrip(".")
    return s


def normalize_answer(text: str, *, preserve_delimiters: bool = False) -> str:
    """
    Conservative normalization.
    Keeps symbolic structure but removes superficial formatting.
    """
    text = extract_boxed_or_fallback(text)
    text = _strip_latex_wrappers(text, preserve_delimiters=preserve_delimiters)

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


def _split_top_level_commas(s: str) -> Optional[List[str]]:
    """Split a simple collection without splitting inside nested expressions."""
    stack = []
    parts = []
    start = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack:
                return None
            left = stack.pop()
            # Allow open, closed and half-open interval delimiters.
            if (left == "{") != (ch == "}"):
                return None
        elif ch == "," and not stack:
            parts.append(s[start:i])
            start = i + 1
    if stack:
        return None
    parts.append(s[start:])
    if len(parts) <= 1 or not all(parts):
        return None
    return parts


def _collection_answer(s: str) -> Optional[Tuple[str, List[str]]]:
    """Identify explicit collection delimiters before scalar normalization."""
    # LaTeX set braces may be escaped.
    s = s.replace(r"\{", "{").replace(r"\}", "}")
    if len(s) >= 2:
        delimiters = s[0] + s[-1]
        if delimiters in ("()", "[]", "(]", "[)", "{}"):
            parts = _split_top_level_commas(s[1:-1])
            if parts is not None:
                return delimiters, parts
    parts = _split_top_level_commas(s)
    if parts is not None:
        return "", parts
    return None


def answer_equiv(pred: str, gold: str, tol: float = 1e-6) -> bool:
    """
    MATH-style answer equivalence.
    Initial scope:
      - normalized exact match
      - integer/decimal/fraction equivalence
      - explicit tuples and intervals compare in order
      - simple unordered sets and bare comma-lists compare ignoring order

    An unadorned comma-list can still represent a parenthesized tuple,
    but it must match the tuple's order. Different explicit collection
    delimiters are not interchangeable. Unparsed comma expressions
    are compared literally, not rearranged as if they were sets.
    """
    p_surface = normalize_answer(pred, preserve_delimiters=True)
    g_surface = normalize_answer(gold, preserve_delimiters=True)

    if not p_surface or not g_surface:
        return False

    if "," in p_surface or "," in g_surface:
        if p_surface == g_surface:
            return True

        p_collection = _collection_answer(p_surface)
        g_collection = _collection_answer(g_surface)
        if p_collection is None or g_collection is None:
            return False

        p_kind, p_list = p_collection
        g_kind, g_list = g_collection
        if p_kind and g_kind and p_kind != g_kind:
            return False

        kind = p_kind or g_kind
        if kind in ("()", "[]", "(]", "[)"):
            # Only the parenthesized form formerly allowed delimiter-free
            # representations; do not discard explicit interval endpoints.
            if kind != "()" and p_kind != g_kind:
                return False
            return p_list == g_list

        return sorted(p_list) == sorted(g_list)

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

    return False
