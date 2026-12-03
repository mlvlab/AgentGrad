from .utils import (
    answer_equiv,
    extract_boxed_or_fallback,
)


def _get_gold_answer(example) -> str:
    ans = getattr(example, "answer", "")
    return "" if ans is None else str(ans).strip()


def _get_pred_answer(pred) -> str:
    """
    MACMMathProgram returns:
      - final_answer: parsed majority answer
      - raw_answer: raw executor output
    Prefer final_answer, but fallback to raw_answer if needed.
    """
    final_answer = getattr(pred, "final_answer", "")
    if isinstance(final_answer, str) and final_answer.strip():
        return final_answer.strip()

    raw_answer = getattr(pred, "raw_answer", "")
    if isinstance(raw_answer, str) and raw_answer.strip():
        return extract_boxed_or_fallback(raw_answer)

    return ""


def answer_match(example, pred, trace=None):
    """
    dspy.Evaluate metric.
    Must return bool/float.
    """
    gold = _get_gold_answer(example)
    pred_ans = _get_pred_answer(pred)

    if not gold or not pred_ans:
        return 0.0

    return 1.0 if answer_equiv(pred_ans, gold) else 0.0
