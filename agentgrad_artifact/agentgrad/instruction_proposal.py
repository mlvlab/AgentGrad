import re

prompt1 = f"""You are an AI Optimization Engineer. Your goal is to refine the instructions for an AI assistant to fix specific error patterns without degrading general performance.

### 1. Original Prompt
<curr_instructions>

### 2. Generalized Update Direction
<generalized_gradient>

### 3. Error Correction Examples
<inputs_outputs_feedback>

### 4. Task
Rewrite the prompt so that the agent follows the Generalized Update Direction and, when given inputs similar to the examples above, produces outputs consistent with the Correct Output instead of the Wrong Output.

### 5. Constraints
- Preserve the original task of the agent.
- Do not change the required input or output fields.
- Modify the prompt only where necessary to incorporate the update direction.
- Keep the prompt concise and generalizable.
- Avoid writing rules that only solve the specific examples.
- The rewritten prompt must incorporate the Generalized Update Direction.
- The updated prompt should generalize beyond the provided examples.
- Output only the rewritten prompt under **New Instructions:** with no additional commentary.

**New Instructions:**
"""

def call_lm_and_extract_response(prompt, lm, current_instruction_doc, user_examples_and_feedback, generalized_gradient):
    full_prompt = prompt.replace("<curr_instructions>", current_instruction_doc)
    full_prompt = full_prompt.replace("<generalized_gradient>", generalized_gradient)
    full_prompt = full_prompt.replace("<inputs_outputs_feedback>", user_examples_and_feedback)

    lm_out = lm(full_prompt, max_tokens=16384)[0].strip()

    extracted_text = lm_out

    if "</think>" in extracted_text:
        extracted_text = extracted_text.rsplit("</think>", 1)[-1].strip()
    elif extracted_text.lstrip().startswith("<think>"):
        marker = re.search(
            r"(?im)^\s*(?:\*\*|##)?\s*New Instructions\s*(?:\*\*|:)\s*$",
            extracted_text,
        )
        if marker:
            extracted_text = extracted_text[marker.end():].strip()

    code_block_pattern = r"```(?:markdown|text)?\s*(.*?)\s*```"
    matches = re.findall(code_block_pattern, extracted_text, re.DOTALL)
    if matches:
        extracted_text = matches[-1].strip()

    strict_split_pattern = r"(?im)^\s*(?:\*\*|##)?\s*New Instructions\s*(?:\*\*|:)\s*$"
    split_match = re.search(strict_split_pattern, extracted_text)

    if split_match:
        extracted_text = extracted_text[split_match.end():].strip()
        return extracted_text

    lenient_split_pattern = r"(?i)(\*\*|##|\n)?\s*New Instructions\s*(?:\*\*|:)?\s*\n?"
    split_match = re.search(lenient_split_pattern, extracted_text)
    if split_match:
        return extracted_text[split_match.end():].strip()
    
    return extracted_text.strip()

class ProposeNewInstructionModule:
    def __init__(self, base_program, instruction_lm, dataset_with_feedback, knowledgebase_qe=None):
        # agentgrad.py passes knowledgebase_qe; the main-table runs never used a knowledge base.
        assert knowledgebase_qe is None, "Knowledge-base retrieval is not part of this release."
        self.base_program = base_program
        self.dataset_with_feedback = dataset_with_feedback
        self.instruction_lm = instruction_lm

    def compile(self):
        instruction = self.base_program.signature.instructions
        sample = self.dataset_with_feedback
        kb_info = "No QueryEngine Provided"
        new_instruction = call_lm_and_extract_response(
            prompt1,
            self.instruction_lm,
            current_instruction_doc=instruction,
            generalized_gradient=sample[0]['generalized_gradient'],
            user_examples_and_feedback=sample[0]['feedback']
        )

        return {
            "new_instruction": new_instruction,
            "module_output": {"improved_instruction_doc": new_instruction},
            "kb_info": kb_info,
            "all_inputs": {
                "current_instruction_doc": instruction,
                "user_examples_and_feedback": sample[0]['feedback'],
                "generalized_gradient": sample[0]['generalized_gradient'],
                "reference_materials": kb_info
            }
        }
