import json
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import dspy


# -----------------------------
# Prompt instructions
# -----------------------------

THINKER_ROLE = (
    "You are a thinker. Help solve math problems by maintaining explicit "
    "conditions and objectives. Follow the requested format."
)

JUDGE_ROLE = (
    "You are a judge. Carefully judge whether a proposed statement follows "
    "from the known conditions. Return True or False when asked."
)

EXECUTOR_ROLE = (
    "You are an executor. Calculate the final result using the given "
    "conditions and steps."
)

CONDITION_EXTRACTOR_INSTRUCTION = THINKER_ROLE + """
Analyze the conditions and objective of the problem.

Rules:
- Provide direct conditions from the problem only.
- Do not derive or calculate new conditions here.
- Provide one objective when possible.
- Use this format:

Conditions:
1. ...
2. ...

Objective:
1. ...
"""

CONDITION_MINER_INSTRUCTION = THINKER_ROLE + """
I have some known conditions and an objective.
Derive one most direct new condition with logical relationships based only on the known conditions.

Return using this format:
Based on Known condition ... , we can get: ...
Reason: ...
"""

STEP_GENERATOR_INSTRUCTION = THINKER_ROLE + """
Help me come up with one solution targeting the objective.
Use all known conditions and produce clear executable solution steps.

Return solution steps only.
"""

ANSWER_EXECUTOR_INSTRUCTION = EXECUTOR_ROLE + """
Find the final objective based on the conditions and steps.
Put the final answer in \\boxed{...}.

Important:
- Do not force decimal conversion unless the problem asks for a decimal.
- Preserve exact symbolic, fractional, radical, complex, or list answers.
- Final output should contain the final answer marked with \\boxed{...}.
"""

CONDITION_VERIFIER_INSTRUCTION = JUDGE_ROLE + """
Given known conditions and a proposed statement, verify whether the statement is correct.
Return only True or False.
"""

ANSWER_SUFFICIENCY_INSTRUCTION = JUDGE_ROLE + """
Given known conditions and an objective, determine whether the objective can already be obtained.
Return only True or False.
"""


# -----------------------------
# Signatures
# -----------------------------

class ConditionExtractorSignature(dspy.Signature):
    question: str = dspy.InputField(desc="Original math problem.")
    extraction_text: str = dspy.OutputField(
        desc="Direct conditions and objective. Prefer Conditions:/Objective: sections."
    )


class ConditionMinerSignature(dspy.Signature):
    known_conditions: str = dspy.InputField(desc="Numbered known conditions.")
    objective: str = dspy.InputField(desc="Numbered objective.")
    new_condition: str = dspy.OutputField(desc="One derived condition, preferably with 'we can get:' and 'Reason:'.")


class StepGeneratorSignature(dspy.Signature):
    known_conditions: str = dspy.InputField(desc="Numbered known conditions.")
    objective: str = dspy.InputField(desc="Numbered objective.")
    steps: str = dspy.OutputField(desc="Solution steps for reaching the objective.")


class AnswerExecutorSignature(dspy.Signature):
    conditions: str = dspy.InputField(desc="Numbered known conditions.")
    objective: str = dspy.InputField(desc="Numbered objective.")
    steps: str = dspy.InputField(desc="Solution steps to execute.")
    final_answer_text: str = dspy.OutputField(desc="Final answer text. Prefer exact answer inside \\boxed{...}.")


class ConditionVerifierSignature(dspy.Signature):
    known_conditions: str = dspy.InputField(desc="Numbered known conditions.")
    condition_from_thinker: str = dspy.InputField(desc="Proposed new condition.")
    verdict: str = dspy.OutputField(desc="True or False only.")


class AnswerSufficiencySignature(dspy.Signature):
    known_conditions: str = dspy.InputField(desc="Numbered known conditions.")
    objective: str = dspy.InputField(desc="Numbered objective.")
    verdict: str = dspy.OutputField(desc="True or False only.")


# -----------------------------
# Local helpers
# -----------------------------

def _jsonable(x: Any) -> Any:
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return str(x)


def _safe_json_dumps(x: Any) -> str:
    try:
        return json.dumps(_jsonable(x), ensure_ascii=False)
    except Exception:
        return "{}"


def _format_numbered_list(items: Any) -> str:
    if items is None:
        return ""
    if isinstance(items, str):
        items = [items]
    return "\n".join(f"{i + 1}. {str(item).strip()}" for i, item in enumerate(items))


def _parse_numbered_lines(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    out = re.findall(r"^\s*\d+\.\s*(.+?)\s*$", text, flags=re.MULTILINE)
    return [x.strip() for x in out if x.strip()]


def _parse_conditions_objective(text: str, question: str) -> Tuple[List[str], List[str]]:
    text = "" if text is None else str(text).strip()

    if "Objective:" in text:
        try:
            parts = text.split("Objective:", 1)
            cond_text = parts[0].replace("Conditions:", "").strip()
            obj_text = parts[1].strip()

            conditions = _parse_numbered_lines(cond_text)
            if not conditions:
                conditions = [
                    line.strip("- ").strip()
                    for line in cond_text.splitlines()
                    if line.strip() and "condition" not in line.lower()
                ]

            objectives = _parse_numbered_lines(obj_text)
            if not objectives:
                objectives = [
                    line.strip("- ").strip()
                    for line in obj_text.splitlines()
                    if line.strip()
                ]

            conditions = [x for x in conditions if x]
            objectives = [x for x in objectives if x]

            if conditions and objectives:
                return conditions, objectives
        except Exception:
            pass

    numbered = _parse_numbered_lines(text)
    if numbered:
        if len(numbered) == 1:
            return [numbered[0]], [question]
        return numbered[:-1], [numbered[-1]]

    lines = [x.strip("- ").strip() for x in text.splitlines() if x.strip()]
    if len(lines) >= 2:
        return lines[:-1], [lines[-1]]
    if len(lines) == 1:
        return [lines[0]], [question]

    return [question], [question]


def _parse_new_condition(text: str) -> str:
    text = "" if text is None else str(text).strip()
    if not text:
        return "I need to rethink it"

    start = text.find("we can get: ")
    if start != -1:
        text = text[start + len("we can get: "):]
        text = text.split("Reason:")[0]

    return text.strip()


def _extract_boxed(text: str) -> Optional[str]:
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


def _extract_boxed_or_fallback(text: str) -> str:
    boxed = _extract_boxed(text)
    if boxed is not None and boxed.strip():
        return boxed.strip()
    return "" if text is None else str(text).strip()


def _is_false(text: str) -> bool:
    return "false" in ("" if text is None else str(text).lower())


def _is_tie(answers: List[str]) -> bool:
    if not answers:
        return True
    counter = Counter(answers)
    most_votes = counter.most_common(1)[0][1]
    tie_count = len([x for x in counter.items() if x[1] == most_votes])
    return tie_count > 1


def _majority_answer(answers: List[str]) -> str:
    if not answers:
        return ""
    return Counter(answers).most_common(1)[0][0]


# -----------------------------
# Fixed judge predictors
# Not attached to MACMMathProgram, so named_predictors() sees only 4 target surfaces.
# -----------------------------

_CONDITION_VERIFIER = None
_ANSWER_SUFFICIENCY = None


def _get_condition_verifier():
    global _CONDITION_VERIFIER
    if _CONDITION_VERIFIER is None:
        _CONDITION_VERIFIER = dspy.Predict(ConditionVerifierSignature)
        _CONDITION_VERIFIER.signature = (
            _CONDITION_VERIFIER.signature.with_instructions(
                CONDITION_VERIFIER_INSTRUCTION
            )
        )
    return _CONDITION_VERIFIER


def _get_answer_sufficiency():
    global _ANSWER_SUFFICIENCY
    if _ANSWER_SUFFICIENCY is None:
        _ANSWER_SUFFICIENCY = dspy.Predict(AnswerSufficiencySignature)
        _ANSWER_SUFFICIENCY.signature = (
            _ANSWER_SUFFICIENCY.signature.with_instructions(
                ANSWER_SUFFICIENCY_INSTRUCTION
            )
        )
    return _ANSWER_SUFFICIENCY


# -----------------------------
# Main Program
# -----------------------------

class MACMMathProgram(dspy.Module):
    """
    MACM-style math program with 3-voter majority voting.

    AgentGrad target predictors:
      1. condition_extractor
      2. condition_miner
      3. step_generator
      4. answer_executor

    Fixed controller calls:
      - condition verifier
      - answer sufficiency judge

    Threading policy:
      - Inner voter-level ThreadPoolExecutor is intentionally disabled.
      - This preserves DSPy trace capture for AgentGrad.
      - Outer dspy.Evaluate(num_threads=...) is supported by avoiding mutation of
        runtime config inside forward().
    """

    def __init__(
        self,
        times: int = 1,
        n: int = 1,
        min_voters: int = 3,
        max_voters: int = 3,
        parallel_voters: bool = False,
        num_voter_workers: Optional[int] = None,
    ):
        super().__init__()

        self.times = int(times)
        self.n = int(n)
        self.min_voters = int(min_voters)
        self.max_voters = int(max_voters)

        # Kept for backward compatibility with old __init__.py configs.
        # Actual voter execution is always sequential for AgentGrad trace safety.
        self.parallel_voters = False
        self.num_voter_workers = 1

        self.condition_extractor = dspy.Predict(ConditionExtractorSignature)
        self.condition_extractor.signature = (self.condition_extractor.signature.with_instructions(CONDITION_EXTRACTOR_INSTRUCTION))

        self.condition_miner = dspy.Predict(ConditionMinerSignature)
        self.condition_miner.signature = (self.condition_miner.signature.with_instructions(CONDITION_MINER_INSTRUCTION))

        self.step_generator = dspy.Predict(StepGeneratorSignature)
        self.step_generator.signature = (self.step_generator.signature.with_instructions(STEP_GENERATOR_INSTRUCTION))

        self.answer_executor = dspy.Predict(AnswerExecutorSignature)
        self.answer_executor.signature = (self.answer_executor.signature.with_instructions(ANSWER_EXECUTOR_INSTRUCTION))

    def _check_statement(
        self,
        conditions: List[str],
        statement: str,
        n: int,
    ) -> bool:
        verifier = _get_condition_verifier()
        known_conditions = _format_numbered_list(conditions)

        for _ in range(n):
            out = verifier(
                known_conditions=known_conditions,
                condition_from_thinker=statement,
            )
            verdict = getattr(out, "verdict", "")
            if _is_false(verdict):
                return False

        return True

    def _check_answer(
        self,
        conditions: List[str],
        objectives: List[str],
    ) -> bool:
        sufficiency = _get_answer_sufficiency()
        out = sufficiency(
            known_conditions=_format_numbered_list(conditions),
            objective=_format_numbered_list(objectives),
        )
        verdict = getattr(out, "verdict", "")
        if _is_false(verdict):
            return False
        return True

    def _check_if_got_answer(
        self,
        conditions: List[str],
        objectives: List[str],
        n: int,
    ) -> bool:
        for _ in range(n):
            if self._check_answer(conditions, objectives) is False:
                return False
        return True

    def _run_one_voter(
        self,
        question: str,
        voter_id: int,
        times: int,
        n: int,
    ) -> Dict[str, Any]:
        trace: Dict[str, Any] = {
            "voter_id": voter_id,
            "question": question,
            "conditions_initial": [],
            "objectives": [],
            "mining_steps": [],
            "steps": "",
            "raw_answer": "",
            "parsed_answer": "",
            "error": None,
        }

        try:
            extraction = self.condition_extractor(question=question)
            extraction_text = getattr(extraction, "extraction_text", "")
            conditions, objectives = _parse_conditions_objective(extraction_text, question)

            trace["conditions_initial"] = list(conditions)
            trace["objectives"] = list(objectives)
            trace["extraction_raw"] = extraction_text

            for time_idx in range(times):
                miner_out = self.condition_miner(known_conditions=_format_numbered_list(conditions),objective=_format_numbered_list(objectives),)
                unchecked_condition = getattr(miner_out, "new_condition", "")
                if not unchecked_condition:
                    unchecked_condition = "I need to rethink it"

                checked_conditions = []

                if self._check_statement(
                    conditions=conditions,
                    statement=unchecked_condition,
                    n=n,
                ):
                    checked_conditions.append(_parse_new_condition(unchecked_condition))

                conditions = conditions + checked_conditions

                if_got_answer = self._check_if_got_answer(
                    conditions=conditions,
                    objectives=objectives,
                    n=1,
                )

                trace["mining_steps"].append(
                    {
                        "time_idx": time_idx,
                        "unchecked_condition": unchecked_condition,
                        "checked_conditions": checked_conditions,
                        "conditions_after": list(conditions),
                        "if_got_answer": bool(if_got_answer),
                    }
                )

                if if_got_answer:
                    break

            step_out = self.step_generator(known_conditions=_format_numbered_list(conditions),objective=_format_numbered_list(objectives))
            steps = getattr(step_out, "steps", "")
            trace["steps"] = steps

            answer_out = self.answer_executor(conditions=_format_numbered_list(conditions),objective=_format_numbered_list(objectives),steps=steps)

            raw_answer = getattr(answer_out, "final_answer_text", "")
            parsed_answer = _extract_boxed_or_fallback(raw_answer)

            trace["conditions_final"] = list(conditions)
            trace["raw_answer"] = raw_answer
            trace["parsed_answer"] = parsed_answer

            return {
                "answer": parsed_answer,
                "raw_answer": raw_answer,
                "trace": trace,
            }

        except Exception as e:
            trace["error"] = repr(e)
            return {
                "answer": "",
                "raw_answer": "",
                "trace": trace,
            }

    def _run_voters_sequential(
        self,
        question: str,
        times: int,
        n: int,
        min_voters: int,
        max_voters: int,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        possible_answers: List[str] = []
        voter_traces: List[Dict[str, Any]] = []

        voter_count = 0
        tie = True

        while (tie or voter_count < min_voters) and voter_count < max_voters:
            voter_count += 1

            result = self._run_one_voter(
                question=question,
                voter_id=voter_count,
                times=times,
                n=n,
            )

            possible_answers.append(result["answer"])
            voter_traces.append(result["trace"])

            if voter_count >= min_voters:
                tie = _is_tie(possible_answers)

        return possible_answers, voter_traces

    def forward(
        self,
        question: str,
        times: Optional[int] = None,
        n: Optional[int] = None,
        min_voters: Optional[int] = None,
        max_voters: Optional[int] = None,
        parallel_voters: Optional[bool] = None,
        num_voter_workers: Optional[int] = None,
        **kwargs,
    ):
        runtime_times = int(self.times if times is None else times)
        runtime_n = int(self.n if n is None else n)
        runtime_min_voters = int(self.min_voters if min_voters is None else min_voters)
        runtime_max_voters = int(self.max_voters if max_voters is None else max_voters)

        # Force sequential inner execution. This keeps 3-voter MACM behavior while
        # preventing ThreadPoolExecutor from hiding dspy.Predict traces.
        runtime_parallel_voters = False
        runtime_num_voter_workers = 1

        possible_answers, voter_traces = self._run_voters_sequential(
            question=question,
            times=runtime_times,
            n=runtime_n,
            min_voters=runtime_min_voters,
            max_voters=runtime_max_voters,
        )

        majority = _majority_answer(possible_answers)
        raw_answer = ""
        for tr in reversed(voter_traces):
            if tr.get("raw_answer"):
                raw_answer = tr.get("raw_answer", "")
                break

        trace = {
            "question": question,
            "config": {
                "times": runtime_times,
                "n": runtime_n,
                "min_voters": runtime_min_voters,
                "max_voters": runtime_max_voters,
                "parallel_voters": runtime_parallel_voters,
                "num_voter_workers": runtime_num_voter_workers,
            },
            "possible_answers": possible_answers,
            "majority_answer": majority,
            "voters": voter_traces,
        }

        return dspy.Prediction(
            final_answer=majority,
            raw_answer=raw_answer,
            possible_answers=possible_answers,
            trace_json=_safe_json_dumps(trace),
        )