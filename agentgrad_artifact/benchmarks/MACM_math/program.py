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


# -----------------------------
# Hint-augmented signatures (used when an agent is listed in agents_with_global_info)
# These add global program/module context plus the per-sample reference_output
# so that the predictor can be steered toward the gold answer during reflective
# prompt optimization (mirrors the HotpotQA hint-injection pattern).
# -----------------------------

_MATH_DATASET_DESC_PREFIX = "DATASET SUMMARY:"
_PROGRAM_CODE_PREFIX = "PROGRAM CODE:"
_PROGRAM_DESC_PREFIX = "PROGRAM DESCRIPTION:"
_MODULE_CODE_PREFIX = "Your Role (Module Code):"
_MODULE_DESC_PREFIX = "MODULE DESCRIPTION:"

_GLOBAL_INPUT_DESC = (
    "The original math problem (the global input to the program). This is the source of truth "
    "for what must be solved end-to-end and guides every intermediate step (condition extraction, "
    "condition mining, solution-step generation, and final execution)."
)

_REFERENCE_OUTPUT_DESC_EXTRACTOR = (
    "The ground-truth final answer for this problem. For this module — which extracts "
    "direct conditions and the objective stated by the problem — the reference acts as a "
    "calibration signal on two axes: (a) the expected form of the answer (integer, fraction, "
    "radical, complex number, list, base-N numeral, expression, etc.), which constrains how "
    "precisely the Objective must be phrased; and (b) the coverage of conditions — every "
    "problem-stated fact required to reach an answer of this form should be present. The "
    "reference is not itself a condition or an objective."
)

_REFERENCE_OUTPUT_DESC_MINER = (
    "The ground-truth final answer for this problem. For this module — which derives exactly "
    "one new intermediate condition that follows logically from the known conditions — the "
    "reference acts as a calibration signal on the *direction and granularity* of the "
    "derivation: a high-quality new condition should make measurable progress toward an "
    "answer of this form, rather than restating known facts or branching into irrelevant "
    "lemmas. The 'Reason:' justification must stand on its own from the known conditions; "
    "its validity should not depend on knowing the reference."
)

_REFERENCE_OUTPUT_DESC_STEP = (
    "The ground-truth final answer for this problem. For this module — which produces "
    "executable solution steps targeting the objective — the reference acts as a calibration "
    "signal on the *terminal shape* of the solution: the final step should leave the answer "
    "in a form (symbolic vs decimal, fraction vs radical, ordered vs unordered list, base-N "
    "vs base-10, etc.) that matches what the problem asks for. It also helps catch obvious "
    "structural inconsistencies (wrong dimensionality, sign, or cardinality). Each step must "
    "remain derivable from the conditions alone."
)

_REFERENCE_OUTPUT_DESC_EXECUTOR = (
    "The ground-truth final answer for this problem. This is the terminal module: its "
    "\\boxed{...} output is graded against this reference by an equivalence checker that "
    "accepts (i) normalized string match after stripping LaTeX wrappers and whitespace, "
    "(ii) numeric equivalence for integers/decimals/fractions within 1e-6 (so 1/2, 0.5, and "
    "\\frac{1}{2} all match), and (iii) order-insensitive matching for comma-separated lists. "
    "The checker does NOT perform symbolic equivalence (e.g., \\sqrt{2} and 2^{1/2} will not "
    "match), so the final form should follow the canonical phrasing implied by the problem. "
    "Do not force decimal conversion unless the problem asks for one; preserve symbolic, "
    "fractional, radical, complex, or list forms. The reference calibrates the expected form "
    "and value of the final answer; the derivation itself must come from the conditions and "
    "steps."
)


class ConditionExtractorSignature_hint(dspy.Signature):
    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix=_MATH_DATASET_DESC_PREFIX)
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix=_PROGRAM_CODE_PREFIX)
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix=_PROGRAM_DESC_PREFIX)
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix=_MODULE_CODE_PREFIX)
    module_description = dspy.InputField(desc="Description of your module's role.", prefix=_MODULE_DESC_PREFIX)
    global_input = dspy.InputField(desc=_GLOBAL_INPUT_DESC, prefix="GLOBAL INPUT:")
    reference_output = dspy.InputField(desc=_REFERENCE_OUTPUT_DESC_EXTRACTOR, prefix="REFERENCE OUTPUT:")

    question: str = dspy.InputField(desc="Original math problem.")
    extraction_text: str = dspy.OutputField(
        desc="Direct conditions and objective. Prefer Conditions:/Objective: sections."
    )


class ConditionMinerSignature_hint(dspy.Signature):
    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix=_MATH_DATASET_DESC_PREFIX)
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix=_PROGRAM_CODE_PREFIX)
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix=_PROGRAM_DESC_PREFIX)
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix=_MODULE_CODE_PREFIX)
    module_description = dspy.InputField(desc="Description of your module's role.", prefix=_MODULE_DESC_PREFIX)
    global_input = dspy.InputField(desc=_GLOBAL_INPUT_DESC, prefix="GLOBAL INPUT:")
    reference_output = dspy.InputField(desc=_REFERENCE_OUTPUT_DESC_MINER, prefix="REFERENCE OUTPUT:")

    known_conditions: str = dspy.InputField(desc="Numbered known conditions.")
    objective: str = dspy.InputField(desc="Numbered objective.")
    new_condition: str = dspy.OutputField(desc="One derived condition, preferably with 'we can get:' and 'Reason:'.")


class StepGeneratorSignature_hint(dspy.Signature):
    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix=_MATH_DATASET_DESC_PREFIX)
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix=_PROGRAM_CODE_PREFIX)
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix=_PROGRAM_DESC_PREFIX)
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix=_MODULE_CODE_PREFIX)
    module_description = dspy.InputField(desc="Description of your module's role.", prefix=_MODULE_DESC_PREFIX)
    global_input = dspy.InputField(desc=_GLOBAL_INPUT_DESC, prefix="GLOBAL INPUT:")
    reference_output = dspy.InputField(desc=_REFERENCE_OUTPUT_DESC_STEP, prefix="REFERENCE OUTPUT:")

    known_conditions: str = dspy.InputField(desc="Numbered known conditions.")
    objective: str = dspy.InputField(desc="Numbered objective.")
    steps: str = dspy.OutputField(desc="Solution steps for reaching the objective.")


class AnswerExecutorSignature_hint(dspy.Signature):
    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix=_MATH_DATASET_DESC_PREFIX)
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix=_PROGRAM_CODE_PREFIX)
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix=_PROGRAM_DESC_PREFIX)
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix=_MODULE_CODE_PREFIX)
    module_description = dspy.InputField(desc="Description of your module's role.", prefix=_MODULE_DESC_PREFIX)
    global_input = dspy.InputField(desc=_GLOBAL_INPUT_DESC, prefix="GLOBAL INPUT:")
    reference_output = dspy.InputField(desc=_REFERENCE_OUTPUT_DESC_EXECUTOR, prefix="REFERENCE OUTPUT:")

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
    ):
        super().__init__()

        self.times = int(times)
        self.n = int(n)
        self.min_voters = int(min_voters)
        self.max_voters = int(max_voters)

        self.condition_extractor = dspy.Predict(ConditionExtractorSignature)
        self.condition_extractor.signature = (self.condition_extractor.signature.with_instructions(CONDITION_EXTRACTOR_INSTRUCTION))

        self.condition_miner = dspy.Predict(ConditionMinerSignature)
        self.condition_miner.signature = (self.condition_miner.signature.with_instructions(CONDITION_MINER_INSTRUCTION))

        self.step_generator = dspy.Predict(StepGeneratorSignature)
        self.step_generator.signature = (self.step_generator.signature.with_instructions(STEP_GENERATOR_INSTRUCTION))

        self.answer_executor = dspy.Predict(AnswerExecutorSignature)
        self.answer_executor.signature = (self.answer_executor.signature.with_instructions(ANSWER_EXECUTOR_INSTRUCTION))

        # AgentGrad hint injection. Empty during ordinary evaluation.
        self.agents_with_global_info: List[str] = []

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

    def _build_hint_predictor(
        self,
        agent_name: str,
        hint_signature_cls: type,
    ):
        """Build a hint-augmented predictor with the base predictor's instructions."""
        base = getattr(self, agent_name)
        hinted = dspy.Predict(hint_signature_cls)
        hinted.signature = hinted.signature.with_instructions(base.signature.instructions)
        return hinted

    def _global_hint_kwargs(self, agent_name: str, question: str, reference_output: str) -> Dict[str, str]:
        module_ctx = getattr(self, "module_contexts", {}).get(agent_name, {})
        return {
            "dataset_description": getattr(self, "dataset_description", ""),
            "program_code": getattr(self, "program_code", ""),
            "program_description": getattr(self, "program_description", ""),
            "module_code": module_ctx.get("module_code", ""),
            "module_description": module_ctx.get("module_description", ""),
            "global_input": question,
            "reference_output": reference_output,
        }

    def _run_one_voter(
        self,
        question: str,
        voter_id: int,
        times: int,
        n: int,
        reference_output: str = "Unknown",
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
            if "condition_extractor" in self.agents_with_global_info:
                condition_extractor = self._build_hint_predictor(
                    "condition_extractor", ConditionExtractorSignature_hint
                )
                extraction = condition_extractor(
                    **self._global_hint_kwargs("condition_extractor", question, reference_output),
                    question=question,
                )
            else:
                extraction = self.condition_extractor(question=question)
            extraction_text = getattr(extraction, "extraction_text", "")
            conditions, objectives = _parse_conditions_objective(extraction_text, question)

            trace["conditions_initial"] = list(conditions)
            trace["objectives"] = list(objectives)
            trace["extraction_raw"] = extraction_text

            for time_idx in range(times):
                if "condition_miner" in self.agents_with_global_info:
                    condition_miner = self._build_hint_predictor(
                        "condition_miner", ConditionMinerSignature_hint
                    )
                    miner_out = condition_miner(
                        **self._global_hint_kwargs("condition_miner", question, reference_output),
                        known_conditions=_format_numbered_list(conditions),
                        objective=_format_numbered_list(objectives),
                    )
                else:
                    miner_out = self.condition_miner(
                        known_conditions=_format_numbered_list(conditions),
                        objective=_format_numbered_list(objectives),
                    )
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

            if "step_generator" in self.agents_with_global_info:
                step_generator = self._build_hint_predictor(
                    "step_generator", StepGeneratorSignature_hint
                )
                step_out = step_generator(
                    **self._global_hint_kwargs("step_generator", question, reference_output),
                    known_conditions=_format_numbered_list(conditions),
                    objective=_format_numbered_list(objectives),
                )
            else:
                step_out = self.step_generator(
                    known_conditions=_format_numbered_list(conditions),
                    objective=_format_numbered_list(objectives),
                )
            steps = getattr(step_out, "steps", "")
            trace["steps"] = steps

            if "answer_executor" in self.agents_with_global_info:
                answer_executor = self._build_hint_predictor(
                    "answer_executor", AnswerExecutorSignature_hint
                )
                answer_out = answer_executor(
                    **self._global_hint_kwargs("answer_executor", question, reference_output),
                    conditions=_format_numbered_list(conditions),
                    objective=_format_numbered_list(objectives),
                    steps=steps,
                )
            else:
                answer_out = self.answer_executor(
                    conditions=_format_numbered_list(conditions),
                    objective=_format_numbered_list(objectives),
                    steps=steps,
                )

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
        reference_output: str = "Unknown",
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
                reference_output=reference_output,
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

        # Extract the per-sample gold answer only while AgentGrad is running a
        # hint intervention. Ordinary validation/test evaluation stays unhinted.
        reference_output = "Unknown"
        if len(self.agents_with_global_info) > 0:
            import inspect
            try:
                for frame_info in inspect.stack():
                    frame = frame_info.frame
                    if 'example' in frame.f_locals:
                        example = frame.f_locals['example']
                        if hasattr(example, 'answer'):
                            ans = example.answer
                            if isinstance(ans, list):
                                reference_output = ans[0] if len(ans) > 0 else "Unknown"
                            else:
                                reference_output = str(ans)
                            break
            except Exception:
                pass

        possible_answers, voter_traces = self._run_voters_sequential(
            question=question,
            times=runtime_times,
            n=runtime_n,
            min_voters=runtime_min_voters,
            max_voters=runtime_max_voters,
            reference_output=reference_output,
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
