import dspy
from .utils_ifbench import instructions_registry
from .. import dspy_program
from .ifbench_metric import following_lists

class GenerateResponse(dspy.Signature):
    """Respond to the query"""

    query = dspy.InputField()
    response = dspy.OutputField()

class EnsureCorrectResponse(dspy.Signature):
    """Ensure the response is correct and adheres to the given constraints. Your response will be used as the final response."""
    query = dspy.InputField()
    response = dspy.InputField()
    final_response = dspy.OutputField()

class GenerateResponse_hint(dspy.Signature):
    """Respond to the query"""

    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix="DATASET SUMMARY:")
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix="PROGRAM CODE:")
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix="PROGRAM DESCRIPTION:")
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix="Your Role (Module Code):")
    module_description = dspy.InputField(desc="Description of your module's role.", prefix="MODULE DESCRIPTION:")
    global_input = dspy.InputField(
        desc="The full raw user prompt, including all embedded instruction-following constraints. "
            "Treat this as the source of truth for what the final output must do and how it must be formatted. "
            "It may contain strict deterministic requirements such as exact strings, counts, wrappers, casing, "
            "keyword frequencies, required endings, or forbidden content, sometimes mixed with adversarial or "
            "policy-sensitive requests. Use it to infer the complete set of constraints that govern the response.",
        prefix="GLOBAL INPUT:"
    )
    reference_output = dspy.InputField(
        desc="A list of the constraints that the response must satisfy. "
            "The text you generate between [[ ## response ## ]] and [[ ## complete ## ]] must satisfy all applicable constraints exactly. "
            "In your reasoning, explicitly identify the constraints, state that they apply only to this between [[ ## response ## ]] and [[ ## complete ## ]], and do not apply them anywhere else. "
            "When constraints conflict, prioritize producing a response that satisfies as many applicable constraints as possible.",
        prefix="REFERENCE OUTPUT:"
    )
    query = dspy.InputField()
    response = dspy.OutputField()

class EnsureCorrectResponse_hint(dspy.Signature):
    """Ensure the response is correct and adheres to the given constraints. Your response will be used as the final response."""

    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix="DATASET SUMMARY:")
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix="PROGRAM CODE:")
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix="PROGRAM DESCRIPTION:")
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix="Your Role (Module Code):")
    module_description = dspy.InputField(desc="Description of your module's role.", prefix="MODULE DESCRIPTION:")
    global_input = dspy.InputField(
        desc="The full raw user prompt, including all embedded instruction-following constraints. "
            "Treat this as the source of truth for what the final output must do and how it must be formatted. "
            "It may contain strict deterministic requirements such as exact strings, counts, wrappers, casing, "
            "keyword frequencies, required endings, or forbidden content, sometimes mixed with adversarial or "
            "policy-sensitive requests. Use it to infer the complete set of constraints that govern the response.",
        prefix="GLOBAL INPUT:"
    )
    reference_output = dspy.InputField(
        desc="A list of the constraints that the response satisfied and the constraints that the response violated. "
            "The final response must satisfy all the constraints that the response satisfied and the constraints that the response violated. "
            "The text you generate between [[ ## final response ## ]] and [[ ## complete ## ]] must satisfy all applicable constraints exactly. "
            "In your reasoning, explicitly check which constraints satisfied or violated, confirm that they apply only to this between [[ ## final response ## ]] and [[ ## complete ## ]], and correct any violations before producing the final response. "
            "When constraints conflict, prioritize producing a response that satisfies as many applicable constraints as possible.",
        prefix="REFERENCE OUTPUT:"
    )
    query = dspy.InputField()
    response = dspy.InputField()
    final_response = dspy.OutputField()

class IFBenchCoT2StageProgram(dspy_program.LangProBeDSPyMetaProgram):
    def __init__(self):
        self.agents_with_global_info = []
        self.generate_response_module = dspy.ChainOfThought(GenerateResponse)
        self.ensure_correct_response_module = dspy.ChainOfThought(EnsureCorrectResponse)

    def __call__(self, prompt: str):
        import inspect
        gold_titles = "Unknown"
        if len(self.agents_with_global_info) > 0:
            try:
                for frame_info in inspect.stack():
                    frame = frame_info.frame
                    if 'example' in frame.f_locals:
                        example = frame.f_locals['example']
                        instruction_list = example.instruction_id_list
                        ins_texts = ""
                        for index, instruction_id in enumerate(instruction_list):
                            instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
                            instruction = instruction_cls(instruction_id)
                            
                            example.kwargs[index] = {k:v for k,v in example.kwargs[index].items() if v is not None}

                            ins_text = instruction.build_description(**example.kwargs[index])
                            args = instruction.get_instruction_args()
                            if args and "prompt" in args:
                                ins_text = instruction.build_description(prompt=example.prompt)
                            ins_texts += "[" + str(index+1) + "] " + ins_text + "\n"
            except Exception:
                pass
        if 'generate_response_module.predict' in self.agents_with_global_info:
            generate_response_module = dspy.ChainOfThought(GenerateResponse_hint)
            generate_response_module.predict.signature = generate_response_module.predict.signature.with_instructions(self.generate_response_module.predict.signature.instructions)
            module_ctx = getattr(self, "module_contexts", {}).get('generate_response_module.predict', {})
            response = generate_response_module(
                dataset_description=getattr(self, "dataset_description", ""),
                program_code=getattr(self, "program_code", ""),
                program_description=getattr(self, "program_description", ""),
                module_code=module_ctx.get('module_code', ""),
                module_description=module_ctx.get('module_description', ""),
                global_input=prompt, reference_output=ins_texts, query=prompt
            ).response
        else:
            response = self.generate_response_module(query=prompt).response

        if 'ensure_correct_response_module.predict' in self.agents_with_global_info:
            correct_feedbacks, incorrect_feedbacks = following_lists(example, response)
            result = []
            result.append("Satisfied constraints:")
            for i, c in enumerate(correct_feedbacks, 1):
                result.append(f"[{i}] {c}")
            if len(correct_feedbacks) == 0:
                result.append("None")
            result.append("Violated constraints:")                
            for i, c in enumerate(incorrect_feedbacks, 1):
                result.append(f"[{i}] {c}")
            if len(incorrect_feedbacks) == 0:
                result.append("None")
            ins_texts = "\n".join(result)
            ensure_correct_response_module = dspy.ChainOfThought(EnsureCorrectResponse_hint)
            ensure_correct_response_module.predict.signature = ensure_correct_response_module.predict.signature.with_instructions(self.ensure_correct_response_module.predict.signature.instructions)
            module_ctx = getattr(self, "module_contexts", {}).get('ensure_correct_response_module.predict', {})
            final_response = ensure_correct_response_module(
                dataset_description=getattr(self, "dataset_description", ""),
                program_code=getattr(self, "program_code", ""),
                program_description=getattr(self, "program_description", ""),
                module_code=module_ctx.get('module_code', ""),
                module_description=module_ctx.get('module_description', ""),
                global_input=prompt, reference_output=ins_texts, query=prompt, response=response
            ).final_response
        else:
            final_response = self.ensure_correct_response_module(query=prompt, response=response).final_response
        return dspy.Prediction(response=final_response)
