import dspy
import random
import os
import json
import wandb
import re
import inspect
from typing import List, Dict, Any, Tuple, Literal
from copy import deepcopy

from dspy.teleprompt.bootstrap_finetune import bootstrap_trace_data, FailedPrediction
from dspy.propose.dataset_summary_generator import create_dataset_summary
from dspy.propose.utils import get_dspy_source_code, strip_prefix
from dspy.teleprompt.utils import get_signature
from dspy.teleprompt.teleprompt import Teleprompter

from .agentgrad_utils import (
    idxmax,
    initialize_agentgrad_state,
    initialize_wandb
)
from .instruction_proposal import ProposeNewInstructionModule

from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from copy import deepcopy

PREFIX_PROMPT = """
You are an AI agent in a Multi-Agent System (MAS), represented here as a program composed of multiple modules.

[Strategic Alignment Guide]
- Your objective is to faithfully perform your assigned role so the overall program solves the task correctly.
- The original task inputs and the `Global Input` are the sole source of truth for what must be solved and how the output must look. Use the dataset, program, and module information as guidance for how to perform your part.
- The `Reference Output`, when provided, represents information that is in principle derivable from the `Global Input` together with your role and the upstream context available to you. Treat it as a calibration signal for the quality, coverage, and completeness expected of your response — not as external evidence, new information, or content to copy.
- Both your final output AND your reasoning trace must be fully self-justifiable from the original task inputs, the `Global Input`, and your role/task context alone. A reader of your reasoning must not be able to tell that any `Reference Output` was provided.
- Your reasoning trace should make the path from inputs to output reconstructible: identify the aspects of the original task inputs, `Global Input`, and upstream context that are relevant to your role; decompose the sub-problem you are responsible for; derive intermediate conclusions step by step rather than asserting the final output directly; and make clear which parts of the inputs ground each intermediate conclusion. The trace should be informative enough that another agent performing your role, given only the same inputs, could follow the same reasoning and arrive at the same output.
- Do not mention, quote, cite, paraphrase, or otherwise reference the `Reference Output` anywhere — neither in your reasoning nor in your output. Avoid meta-references such as "as noted in the reference", "the hint says", "per the provided output", and do not mirror the surface form or structure of the `Reference Output` (e.g., its enumeration style, section layout, or phrasing) unless that form is independently justified by the task itself.
- Produce the response as if no `Reference Output` were given, but at the level of care and rigor that it implies.
- If the `Reference Output` and the `Global Input` appear to disagree, align with the `Global Input`.

Based on these principles, your role is as follows:
"""

class DescribeProgram(dspy.Signature):
    (
        """Below is some pseudo-code for a pipeline that solves tasks with calls to language models. Please describe what type of task this program appears to be designed to solve, and how it appears to work."""
    )
    program_code = dspy.InputField(
        format=str,
        desc="Pseudocode for a language model program designed to solve a particular task.",
        prefix="PROGRAM CODE:",
    )
    program_example = dspy.InputField(
        format=str,
        desc="An example of the program in use.",
        prefix="EXAMPLE OF PROGRAM IN USE:",
    )
    program_description = dspy.OutputField(
        desc="Describe what task the program is designed to solve, and how it goes about solving this task.",
        prefix="SUMMARY OF PROGRAM ABOVE:",
    )

class DescribeModule(dspy.Signature):
    (
        """Below is some pseudo-code for a pipeline that solves tasks with calls to language models. Please describe the purpose of one of the specified module in this pipeline."""
    )
    program_code = dspy.InputField(
        format=str,
        desc="Pseudocode for a language model program designed to solve a particular task.",
        prefix="PROGRAM CODE:",
    )
    program_example = dspy.InputField(
        format=str,
        desc="An example of the program in use.",
        prefix="EXAMPLE OF PROGRAM IN USE:",
    )
    program_description = dspy.InputField(
        desc="Summary of the task the program is designed to solve, and how it goes about solving it.",
        prefix="SUMMARY OF PROGRAM ABOVE:",
    )
    module = dspy.InputField(
        desc="The module in the program that we want to describe.", prefix="MODULE:",
    )
    module_description = dspy.OutputField(
        desc="Description of the module's role in the broader program.",
        prefix="MODULE DESCRIPTION:",
    )


DIAGNOSIS_PROMPT = """You are analyzing how to improve the prompt of an AI agent in a multi-agent reasoning system.
The agent produced an incorrect output for the given input and prompt. However, we know the correct output that the agent should have produced.
Your goal is to analyze the difference between the wrong output and the correct output, and extract a detailed prompt update direction that would help the agent produce the correct behavior in the future.

You are given:
- Current Prompt: The current prompt of the agent.
- Agent Input: The input that was provided to the agent.
- Wrong Output: The output generated by the agent using the current prompt.
- Correct Output: The output that the agent should have produced.

Your task is to carefully analyze the behavioral difference and extract a detailed prompt update direction.

Steps:
1. Identify the key mistake in the wrong output.
   Explain what the agent did incorrectly.
2. Compare the wrong output and the correct output.
   Identify what reasoning step, constraint, or behavior is missing.
3. Infer what instruction is missing or unclear in the current prompt.
4. Propose a detailed update direction that should be added to the agent's current prompt to prevent this type of mistake.
   The update direction should not ignore the current prompt, but instead build upon it by extending or refining its content.

Important Guidelines:
- Focus on the behavioral difference between the wrong output and the correct output.
- The update direction should describe how the prompt should guide the agent differently.
- Be specific about what reasoning or behavior the prompt should enforce.
- Do NOT reference specific entities or facts from this example unless necessary.
- Write the update direction as a general instruction that could help in similar cases.

Output format:
Failure Analysis: Explain the mistake made by the agent
Behavioral Gap: Explain what behavior exists in the correct output but not in the wrong output
Update Direction: Detailed prompt update direction
"""
def gen_cluster_prompt(min_cluster_size):
    return f"""You are an expert at analyzing and clustering error patterns in a multi-agent system.
    Your goal is to identify common failure modes from a list of "Gradients" (which are proposed prompt update directions) for a specific agent.

    You are given:
    - A list of Gradients. Each Gradient is a problem-specific prompt update direction derived from a failure case where the agent produced an incorrect output but later produced the correct output.
    - Each Gradient describes how the agent's prompt should be modified to avoid similar errors in the future.
    - Each Gradient is indexed (e.g., [0], [1], [2]) so you can reference them in your clusters.

    [Clustering Granularity]
    Each cluster should normally contain at least {min_cluster_size} gradients. The larger this minimum, the more abstract the shared common cause must be in order to justify grouping that many gradients together — calibrate the abstraction level of each Generalized Update Direction accordingly.
    Exception: if the number of remaining gradients that cannot fit into any size-{min_cluster_size} cluster is itself smaller than {min_cluster_size}, group those remaining gradients on their own using your best judgment, even if the resulting cluster is below the minimum size. Do not force such gradients into unrelated larger clusters.

    Important:
    Focus on the underlying behavioral failure being addressed, not just surface wording similarity. Gradients that use different wording may still represent the same underlying failure pattern, and gradients that share vocabulary may still target different underlying causes.
    Distinguish gradients that target how the agent *reasons* (grounding, decomposition, internal checks, derivation steps) from gradients that target how the agent's *output* is structured or constrained. Do not merge across this distinction even when the wording is similar.
    The Generalized Update Direction should capture the underlying behavioral principle that needs to change in the agent's prompt.
    Calibrate its abstraction level so that it is specific enough to produce an identifiable behavioral change on unseen instances, but general enough to not depend on this example's entities, domain, or exact values.
    Avoid platitudes such as "reason more carefully" or "follow instructions better", and avoid low-level implementation details such as specific examples, regex checks, formatting templates, or step-by-step rule lists.
    Each cluster should represent a single underlying failure pattern.
    Before finalizing a cluster, confirm that you can state in one sentence the shared underlying cause that connects all its gradients; if you cannot, split or dissolve the cluster.
    Each Gradient should belong to a single best-matching cluster.

    Your task:
    1. Identify Gradients that express a similar failure mode or suggest a similar prompt update principle, judging by underlying behavioral cause rather than by the phrasing of the proposed update.
    2. Group these similar Gradients into clusters, respecting the minimum cluster size above (with the exception noted for small remainders).
    3. Do NOT merge Gradients unless they clearly represent the same failure pattern.

    For each cluster:
    - Provide a Generalized Update Direction that summarizes the core instruction needed to fix all errors in this cluster.
    - The Generalized Update Direction must be a short, clear, actionable instruction that could be directly added to the agent's prompt.
    - Keep the instruction concise (1–2 sentences).
    - List the indices of the original Gradients that belong to this cluster.

    Every Gradient must be placed in exactly one cluster.

    Your response MUST follow this format:

    Group 1:
    Failure Mode: [concise name]
    Generalized Update Direction: [Concise instruction summarizing the update]
    Indices: [idx1, idx2, ...]

    Group 2:
    Failure Mode: ...
    Generalized Update Direction: ...
    Indices: [...]
    """

class ErrorDiagnoser(dspy.Signature):
    __doc__ = DIAGNOSIS_PROMPT
    current_prompt = dspy.InputField(desc="The current prompt of the agent.")
    agent_input = dspy.InputField(desc="The input that was provided to the agent.")
    wrong_output = dspy.InputField(desc="The output generated by the agent using the current prompt")
    correct_output = dspy.InputField(desc="The output that the agent should have produced.")
    failure_analysis = dspy.OutputField(desc="Explanation of the failure.")
    behavioral_gap = dspy.OutputField(desc="Explanation of the behavioral gap between a wrong output and a correct output.")
    update_direction = dspy.OutputField(desc="Detailed prompt update direction.")

class AgentGrad(Teleprompter):
    def __init__(
        self,
        metric: callable,
        logger,
        run_dir: str,
        max_metric_calls: int,
        knowledgebase_qe=None,
        num_threads=None,
        failure_score=0,
        perfect_score=1,
        teacher_lm: dspy.LM = None,
        use_wandb: bool = False,
        wandb_api_key: str = None,
        seed=0,
        track_scores_on: Literal['val', 'train_val'] = 'train_val',
    ):
        assert max_metric_calls is not None, "max_metric_calls must be set."

        self.knowledgebase_qe = knowledgebase_qe
        self.metric_fn = metric
        self.logger = logger
        self.run_dir = run_dir
        self.num_threads = num_threads

        self.failure_score = failure_score
        self.perfect_score = perfect_score
        self.teacher_lm = teacher_lm
        self.use_wandb = use_wandb
        self.wandb_api_key = wandb_api_key

        self.max_metric_calls = max_metric_calls

        self.seed = seed

        assert track_scores_on in ['val', 'train_val'], "track_scores_on should be either 'val' or 'train_val'. You set track_scores_on={}".format(track_scores_on)
        self.track_scores_on = track_scores_on

        self.valset_provided = None
        self.train_val_size = None

        self.agentgrad_state = None

    def compile(
        self, student, trainset, valset,
    ):
        if valset is not None:
            self.valset_provided = True

        assert trainset is not None, "Trainset must be provided"

        best_prog = self.optimize(
            base_dspy_program=student,
            trainset=trainset,
            valset=valset,
        )

        if self.run_dir:
            prompts_file = os.path.join(self.run_dir, "final_prompts.txt")
            with open(prompts_file, "w", encoding='utf-8') as f:
                for name, predictor in best_prog.named_predictors():
                    f.write(f"Module: {name}\n")
                    # Handle both traditional signatures and extended signatures
                    instructions = predictor.signature.instructions
                    if hasattr(predictor, 'extended_signature') and predictor.extended_signature:
                        instructions = predictor.extended_signature.instructions

                    f.write(f"Instructions:\n{instructions}\n")
                    f.write("=" * 30 + "\n\n")
            self.logger.log(f"Final optimized prompts saved to {prompts_file}")

        return best_prog

    def optimize(self, base_dspy_program, trainset, valset=None, agentgrad_state_to_use=None):
        if self.use_wandb:
            initialize_wandb(wandb_api_key=self.wandb_api_key, run_dir=self.run_dir)

        if self.num_threads is None:
            self.num_threads = os.cpu_count()

        trainset_evaluator = dspy.Evaluate(
            devset=trainset,
            metric=self.metric_fn,
            num_threads=self.num_threads,
            return_all_scores=True,
            return_outputs=True,
            failure_score=self.failure_score,
            provide_traceback=True,
            max_errors=len(trainset) * 100
        )

        self.train_val_size = len(trainset)
        if valset is None:
            valset = trainset.copy()
        else:
            self.train_val_size += len(valset)

        valset_evaluator = dspy.Evaluate(
            devset=valset,
            metric=self.metric_fn,
            num_threads=self.num_threads,
            return_all_scores=True,
            return_outputs=True,
            failure_score=self.failure_score,
            provide_traceback=True,
            max_errors=len(valset) * 100
        )

        agentgrad_state = initialize_agentgrad_state(
            agentgrad_state_to_use=agentgrad_state_to_use,
            run_dir=self.run_dir,
            logger=self.logger,
            base_dspy_program=base_dspy_program,
            trainset_evaluator=trainset_evaluator,
            valset_evaluator=valset_evaluator,
            seed=self.seed,
            track_scores_on=self.track_scores_on,
            train_val_size=self.train_val_size,
        )
        self.agentgrad_state = agentgrad_state
        self.trainset_evaluator = trainset_evaluator
        self.valset_evaluator = valset_evaluator

        best_val_score = agentgrad_state.valset_base_score
        self.logger.log(f"Initial Validation Score: {best_val_score}")

        current_program = agentgrad_state.program_candidates[0]
        
        agent_order = [name for name, _ in current_program.named_predictors()]
        agent_order = agent_order[::-1]
        cluster_sizes = [5,3,1]
        t = 0
        while agentgrad_state.total_num_evals < self.max_metric_calls:
            if t == len(cluster_sizes):
                t = 0
            cluster_size = cluster_sizes[t]
            t += 1
            self.logger.log(f"\n=== Iteration {agentgrad_state.i+1} (Total Evals: {agentgrad_state.total_num_evals}) ===")

            self.logger.log("Running credit assignment...")
            fixed_examples_traces = self.credit_assignment(agentgrad_state, current_program, trainset, agent_order)

            self.logger.log("Diagnosing errors...")
            diagnoses = self.diagnose_errors(fixed_examples_traces, agent_order, current_program)

            self.logger.log("Clustering errors by module and cause...")
            error_groups = self.cluster_errors(diagnoses, cluster_size)

            self.logger.log(f"Starting Optimization Loop on {len(error_groups)} groups...")

            for group_idx, group in enumerate(error_groups):
                if agentgrad_state.total_num_evals >= self.max_metric_calls:
                    break

                etype = group.get('error_type_summary', 'Unknown')
                module_name = group['module']
                self.logger.log(f"--- Processing Group {group_idx+1}/{len(error_groups)}: {module_name} - {etype} ({len(group['error_samples'])} items) ---")

                current_program, best_val_score = self.prompt_back_prop(
                    agentgrad_state=agentgrad_state,
                    target_module_index=module_name,
                    target_data=group['error_samples'],
                    diagnosis=group.get('error_type_summary', 'Unknown'),
                    val_set=valset,
                    current_program=current_program,
                    best_val_score=best_val_score,
                    group_idx=group_idx
                )

            agentgrad_state.i += 1

        return current_program

    def credit_assignment(self, agentgrad_state, current_program, trainset, agent_order):
        fixed_examples_traces = [[] for _ in range(len(agent_order))]
        agents_with_info = []
        current_dataset = trainset
        failed_examples_origin = []

        print("Extracting grounded proposer variables...")
        
        try:
            data_summary = create_dataset_summary(
                trainset=trainset, view_data_batch_size=10, prompt_model=dspy.settings.lm
            )
        except Exception as e:
            print(f"Error getting data summary: {e}")
            data_summary = "Dataset description not available."
            
        try:
            program_code_string = self._get_clean_program_code(current_program)
        except Exception as e:
            print(f"Error getting program code: {e}")
            program_code_string = "Program code not available."
            
        try:
            demos = []
            for ex in list(trainset)[:3]:
                demos.append(str(ex))
            task_demos = "\n\n".join(demos) + "\n\n"
        except:
            task_demos = "No task demos provided."
            
        try:
            describe_program = dspy.Predict(DescribeProgram)
            program_description = strip_prefix(
                describe_program(program_code=program_code_string, program_example=task_demos).program_description
            )
        except Exception as e:
            print(f"Error getting program description: {e}")
            program_description = "Program description not available."

        print("Done extracting grounded proposer variables.")
        
        global_module_contexts_cache = {}

        for step_idx in range(len(agent_order) + 1):
            if step_idx > 0:
                agents_with_info = [agent_order[step_idx - 1]]
            else:
                agents_with_info = []

            print(f"\n=======================================================")
            print(f"--- Cascade Level {step_idx}: Evaluating with global info on {agents_with_info} ---")
            
            program_instance = deepcopy(current_program)
            
            # Grounded Context
            program_instance.dataset_description = data_summary
            program_instance.program_code = program_code_string
            program_instance.program_description = program_description
            
            if not hasattr(program_instance, "module_contexts"):
                program_instance.module_contexts = {}
                
            for agent in agents_with_info:
                if agent not in program_instance.agents_with_global_info:
                    target_module = dict(program_instance.named_predictors())[agent]
                    current_instruction = target_module.signature.instructions
                    
                    if agent not in global_module_contexts_cache:
                        inputs = []
                        outputs = []
                        for field_name, field in get_signature(target_module).fields.items():
                            dspy_field_type = field.json_schema_extra.get('__dspy_field_type')
                            if dspy_field_type == "input":
                                inputs.append(field_name)
                            else:
                                outputs.append(field_name)
                        module_code = f"{target_module.__class__.__name__}({', '.join(inputs)}) -> {', '.join(outputs)}"
                        
                        try:
                            describe_module = dspy.Predict(DescribeModule)
                            module_description_val = describe_module(
                                program_code=program_code_string,
                                program_description=program_description,
                                program_example=task_demos,
                                module=module_code,
                                max_depth=10,
                            ).module_description
                        except Exception as e:
                            print(f"Error getting module description: {e}")
                            module_description_val = "Module description not available."

                        global_module_contexts_cache[agent] = {
                            'module_code': module_code,
                            'module_description': module_description_val
                        }

                    program_instance.module_contexts[agent] = global_module_contexts_cache[agent]
                    target_module.signature = target_module.signature.with_instructions(PREFIX_PROMPT + current_instruction)
                    program_instance.agents_with_global_info.append(agent)

            train_results = bootstrap_trace_data(
                program=program_instance,
                dataset=current_dataset,
                metric=self.metric_fn,
                num_threads=self.num_threads,
                raise_on_error=False,
                capture_failed_parses=True,
            )
            agentgrad_state.total_num_evals += len(current_dataset)

            failed_examples = []
            successful_examples = []
            for d in train_results:
                original_idx = trainset.index(d['example'])
                if d['score'] < self.perfect_score:
                    failed_examples.append({
                        'example': d['example'],
                        'prediction': d['prediction'],
                        'score': d['score'],
                        'trace': d['trace'],
                        'trainset_index': original_idx,
                        'failed_at_cascade_level': step_idx,
                        'agents_with_info': deepcopy(agents_with_info)
                    })
                else:
                    successful_examples.append({
                        'example': d['example'],
                        'prediction': d['prediction'],
                        'score': d['score'],
                        'trace': d['trace'],
                        'trainset_index': original_idx,
                        'fixed_at_cascade_level': step_idx,
                        'agents_with_info': deepcopy(agents_with_info)
                    })

            if step_idx == 0:
                print(f"Total number of failed examples: {len(failed_examples)}")
                failed_prediction_indices = set()
                for d in train_results:
                    failed_trace = None
                    for t in d['trace']:
                        if isinstance(t[2], FailedPrediction):
                            failed_trace = t
                            break
                    if failed_trace is not None:
                        failed_predictor = failed_trace[0]
                        failed_agent_name = self.get_predictor_name(program_instance, failed_predictor)
                        if failed_agent_name in agent_order:
                            agent_idx = agent_order.index(failed_agent_name)
                            original_idx = trainset.index(d['example'])
                            
                            out = failed_trace[2]
                            is_failed = isinstance(out, FailedPrediction)
                            out_dict = out.toDict() if hasattr(out, 'toDict') else (out if isinstance(out, dict) else {'raw_output': str(out)})
                            inp = failed_trace[1].toDict() if hasattr(failed_trace[1], 'toDict') else (failed_trace[1] if isinstance(failed_trace[1], dict) else {})
                            
                            clean_trace = {
                                'input': inp,
                                'reasoning': out_dict.get('reasoning', out_dict.get('rationale', '')),
                                'output': {k: v for k, v in out_dict.items() if k not in ('reasoning', 'rationale')},
                                'is_failed_prediction': is_failed
                            }
                            
                            fixed_examples_traces[agent_idx].append({
                                'before_trace': clean_trace,
                                'after_trace': clean_trace,
                                'trainset_index': original_idx,
                                'example': d['example'],
                                'old_score': d['score'],
                                'old_prediction': d['prediction']
                            })
                            failed_prediction_indices.add(original_idx)
                
                # Exclude FailedPrediction examples from failed_examples
                failed_examples = [f for f in failed_examples if f['trainset_index'] not in failed_prediction_indices]
                failed_examples_origin = failed_examples

            if step_idx > 0:
                for success in successful_examples:
                    origin_failed = next((f for f in failed_examples_origin if f['trainset_index'] == success['trainset_index']), None)
                    if origin_failed:
                        failed_trace_any = any(isinstance(t[2], FailedPrediction) for t in origin_failed['trace'])
                        if failed_trace_any:
                            continue
                        if len(origin_failed['trace']) != len(agent_order):
                            continue
                        fixed_examples_traces[step_idx-1].append({
                            'before_trace': self.extract_clean_trace(origin_failed['trace'], step_idx),
                            'after_trace': self.extract_clean_trace(success['trace'], step_idx),
                            'trainset_index': origin_failed['trainset_index'],
                            'example': origin_failed['example'],
                            'old_score': origin_failed['score'],
                            'old_prediction': origin_failed['prediction']
                        })
            print(f"Number of fixed examples: {len(fixed_examples_traces[step_idx-1])}")
            print(f"Out of {len(current_dataset)} evaluated, remaining failed examples: {len(failed_examples)}")
            
            current_dataset = [f['example'] for f in failed_examples]
            if len(current_dataset) == 0:
                break
        
        if len(failed_examples) > 0:
            self.save_never_solved_examples(agentgrad_state.i, failed_examples)

        return fixed_examples_traces

    def diagnose_errors(self, fixed_examples_traces, agent_order, current_program):
        def process_single_error(err, agent_name):
            try:
                target_module = dict(current_program.named_predictors())[agent_name]
                signature = target_module.signature
                output_fields = []
                for field in signature.output_fields.keys():
                    output_fields.append(field)
                failed_feedback = "Your previous output could not be parsed."
                failed_feedback += "\nYou must follow this exact format:"
                for field in output_fields:
                    failed_feedback += "\n\n[[ ## " + field + " ## ]]"
                    failed_feedback += "\n<your " + field + ">"
                failed_feedback += "\n\n[[ ## completed ## ]]"
                
                if err['before_trace'].get('is_failed_prediction') or err['after_trace'].get('is_failed_prediction'):
                    return {
                        'example': err,
                        'target_agent': agent_name,
                        'gradient': failed_feedback,
                        'trainset_index': err.get('trainset_index'),
                        'is_failed_prediction': True
                    }

                diagnoser = dspy.Predict(ErrorDiagnoser)

                input_data = self.format_data_for_llm(err['before_trace']['input'])

                before_reasoning_data = err['before_trace']['reasoning']
                if before_reasoning_data != "":
                    before_output = '[[ ## reasoning ## ]]\n' + before_reasoning_data
                else:
                    before_output = ''
                for key, item in err['before_trace']['output'].items():
                    before_output += '\n\n[[ ## ' + key + ' ## ]]\n' + item
                before_output += '\n\n[[ ## completed ## ]]'

                after_reasoning_data = err['after_trace']['reasoning']
                if after_reasoning_data != "":
                    after_output = '[[ ## reasoning ## ]]\n' + after_reasoning_data
                else:
                    after_output = ''
                for key, item in err['after_trace']['output'].items():
                    after_output += '\n\n[[ ## ' + key + ' ## ]]\n' + item
                after_output += '\n\n[[ ## completed ## ]]'

                try:
                    pred = diagnoser(
                        current_prompt=signature.instructions,
                        agent_input=input_data,
                        wrong_output=before_output,
                        correct_output=after_output,
                    )
                except FailedPrediction:
                    return {
                        'example': err,
                        'target_agent': agent_name,
                        'gradient': failed_feedback,
                        'trainset_index': err.get('trainset_index'),
                        'is_failed_prediction': True
                    }

                return {
                    'example': err,
                    'target_agent': agent_name,
                    'gradient': pred.update_direction,
                    'trainset_index': err.get('trainset_index'),
                    'is_failed_prediction': False
                }

            except Exception as e:
                self.logger.log(f"Diagnosis failed for an example: {e}")
                return None

        diagnoses = []

        for i, err_each_agents in enumerate(fixed_examples_traces):
            agent_name = agent_order[i]
            diagnosis = []
            with ThreadPoolExecutor(max_workers=self.num_threads) as executor:
                futures = [executor.submit(process_single_error, err, agent_name) for err in err_each_agents]
                for future in tqdm(as_completed(futures), total=len(futures), desc=f"{i+1}/{len(fixed_examples_traces)} Diagnosing agent {agent_name}"):
                    result = future.result()
                    if result is not None:
                        diagnosis.append(result)
            diagnoses.append(diagnosis)

        return diagnoses


    def cluster_errors(self, diagnoses, min_cluster_size):
        CLUSTERING_PROMPT = gen_cluster_prompt(min_cluster_size)
        class ErrorClusterer(dspy.Signature):
            __doc__ = CLUSTERING_PROMPT
            gradients = dspy.InputField(
                desc=(
                    "A numbered list of Gradients (prompt update directions). "
                    "Each Gradient is indexed like [0], [1], [2] and describes how the prompt "
                    "should be updated to fix a specific failure case."
                )
            )

            clusters = dspy.OutputField(
                desc=(
                    "Clusters of Gradients grouped by similar failure patterns. "
                    "Each cluster must follow this exact format:\n\n"
                    "Group 1:\n"
                    "Failure Mode: <concise name>\n"
                    "Generalized Update Direction: <actionable prompt instruction>\n"
                    "Indices: [idx1, idx2, ...]\n\n"
                    "Group 2:\n"
                    "..."
                )
            )        
        clusterer = dspy.Predict(ErrorClusterer)
        final_groups = []
        failed_prediction_groups = []
        module_items = []
        for agent_diag in diagnoses:
            if agent_diag:
                m_name = agent_diag[0].get('target_agent', 'Unknown')
                module_items.append((m_name, agent_diag))

        for module_name, module_diagnoses in module_items:
            if not module_diagnoses:
                continue

            normal_diagnoses = []
            failed_groups_by_grad = {}
            for d in module_diagnoses:
                if d.get('is_failed_prediction'):
                    grad = d.get('gradient', 'Format Error')
                    if grad not in failed_groups_by_grad:
                        failed_groups_by_grad[grad] = []
                    failed_groups_by_grad[grad].append(d)
                else:
                    normal_diagnoses.append(d)

            for grad, diags in failed_groups_by_grad.items():
                samples = []
                for d in diags:
                    err = d.get('example')
                    sample_data = {
                        "trainset_index": d.get('trainset_index', -1),
                        "failure_mode": "Failed Prediction",
                        "gradient": grad,
                        "generalized_gradient": grad,
                        "old_score": err.get('old_score', 0.0) if isinstance(err, dict) else 0.0
                    }
                    if isinstance(err, dict) and 'before_trace' in err:
                        orig_example = err.get('example')
                        sample_data.update({
                            "global_input": orig_example.inputs() if hasattr(orig_example, 'inputs') else err['before_trace'].get('input', {}),
                            "global_gt": next((str(getattr(orig_example, k)) for k in ['answer', 'label', 'output', 'response'] if hasattr(orig_example, k)), "N/A"),
                            "global_output": next((str(getattr(err.get('old_prediction'), k)) for k in ['response', 'answer', 'output', 'prediction'] if err.get('old_prediction') and hasattr(err.get('old_prediction'), k)), "N/A"),
                            "module_input": err['before_trace'].get('input', {}),
                            "module_output": self.format_data_for_llm(err['before_trace'].get('output', {})),
                            "module_trace": err['before_trace'].get('reasoning', ''),
                            "example_obj": orig_example,
                            "err": err
                        })
                    else:
                        sample_data.update({
                            "global_input": d.get('input', {}),
                            "module_input": d.get('input', {}),
                            "module_output": str(d.get('output', '')),
                            "module_trace": d.get('gradient', ''),
                            "example_obj": d.get('example')
                        })
                    samples.append(sample_data)
                
                if samples:
                    failed_prediction_groups.append({
                        'module': module_name,
                        'error_samples': samples,
                        'trainset_indices': list(set(s['trainset_index'] for s in samples)),
                        'error_type_summary': 'Failed Prediction',
                        'generalized_gradient': grad
                    })

            if not normal_diagnoses:
                continue

            diagnosis_texts = []
            for i, d in enumerate(normal_diagnoses):
                text = d.get('gradient') or d.get('diagnosis') or "Unknown failure"
                diagnosis_texts.append(f"[{i}] {text}")
            
            diagnosis_str = "\n".join(diagnosis_texts)

            success = False
            last_exception = None

            for attempt in range(3):
                try:
                    self.logger.log(
                        f"Clustering {len(normal_diagnoses)} gradients for module: {module_name} (attempt {attempt+1}/3)"
                    )
                    pred = clusterer(
                        gradients=diagnosis_str
                    )

                    raw_clusters = pred.clusters
                    
                    # Split raw output into groups
                    group_blocks = re.split(r'(?i)Group\s+\d+:', raw_clusters)
                    group_blocks=group_blocks[1:]
                    print(f"    {len(normal_diagnoses)} gradients clustered into {len(group_blocks)} groups")
                    for i, block in enumerate(group_blocks):
                        if not block.strip(): continue
                        
                        failure_mode = "Unknown"
                        gen_update_direction = "Unknown"
                        indices = []
                        
                        fm_match = re.search(r'(?i)Failure Mode:\s*(.*)', block)
                        if fm_match: failure_mode = fm_match.group(1).strip()
                        
                        ud_match = re.search(r'(?i)Generalized Update Direction:\s*(.*)', block)
                        if ud_match: gen_update_direction = ud_match.group(1).strip()
                        
                        idx_match = re.search(r'(?i)Indices:\s*\[?(.*?)\]?(?:\n|$)', block)
                        if idx_match:
                            try:
                                idx_str = idx_match.group(1)
                                indices = [int(x.strip()) for x in idx_str.split(',') if x.strip().isdigit()]
                            except:
                                indices = []
                        if not indices: continue
                        print(f"    Group [{i+1}/{len(group_blocks)}] Example Number [{len(indices)}/{len(normal_diagnoses)}]")
                        print(f"        Failure Mode: {failure_mode}")
                        # Construct error samples for this group
                        samples = []
                        for idx in indices:
                            if 0 <= idx < len(normal_diagnoses):
                                d = normal_diagnoses[idx]
                                err = d.get('example')
                                sample_data = {
                                    "trainset_index": d.get('trainset_index', -1),
                                    "failure_mode": failure_mode,
                                    "gradient": d.get('gradient'),
                                    "generalized_gradient": gen_update_direction,
                                    "old_score": err.get('old_score', 0.0) if isinstance(err, dict) else 0.0
                                }
                                # Extract extra fields if it uses the new trace structure
                                if isinstance(err, dict) and 'before_trace' in err:
                                    orig_example = err.get('example')
                                    sample_data.update({
                                        "global_input": orig_example.inputs() if hasattr(orig_example, 'inputs') else err['before_trace'].get('input', {}),
                                        "global_gt": next((str(getattr(orig_example, k)) for k in ['answer', 'label', 'output', 'response'] if hasattr(orig_example, k)), "N/A"),
                                        "global_output": next((str(getattr(err.get('old_prediction'), k)) for k in ['response', 'answer', 'output', 'prediction'] if err.get('old_prediction') and hasattr(err.get('old_prediction'), k)), "N/A"),
                                        "module_input": err['before_trace'].get('input', {}),
                                        "module_output": self.format_data_for_llm(err['before_trace'].get('output', {})),
                                        "module_trace": err['before_trace'].get('reasoning', ''),
                                        "example_obj": orig_example,
                                        "err": err
                                    })
                                else:
                                    # Legacy fallback
                                    sample_data.update({
                                        "global_input": d.get('input', {}),
                                        "module_input": d.get('input', {}),
                                        "module_output": str(d.get('output', '')),
                                        "module_trace": d.get('gradient', ''),
                                        "example_obj": d.get('example')
                                    })
                                
                                samples.append(sample_data)

                        if samples:
                            final_groups.append({
                                'module': module_name,
                                'error_samples': samples,
                                'trainset_indices': list(set(s['trainset_index'] for s in samples)),
                                'error_type_summary': failure_mode,
                                'generalized_gradient': gen_update_direction
                            })

                    success = True
                    break 

                except Exception as e:
                    last_exception = e
                    self.logger.log(f"[Attempt {attempt+1}] Clustering failed for module {module_name}: {e}")                   

            if not success:
                self.logger.log(f"Clustering ultimately failed for module {module_name}, using fallback. Last error: {last_exception}")

                samples = []
                for d in normal_diagnoses:
                    err = d.get('example')
                    orig_example = err.get('example') if isinstance(err, dict) else None

                    samples.append({
                        "trainset_index": d.get('trainset_index', -1),
                        "module_input": d.get('input', {}),
                        "generalized_gradient": "Fallback clustering due to error",
                        "error_type": "Mixed Errors",
                        "gradient": d.get('gradient'),
                        "example_obj": orig_example,
                    })

                final_groups.append({
                    'module': module_name,
                    'error_samples': samples,
                    'trainset_indices': [s['trainset_index'] for s in samples],
                    'error_type_summary': 'Fallback Mixed Group'
                })
        final_groups.sort(key=lambda g: len(g['error_samples']), reverse=True)
        return failed_prediction_groups + final_groups

    def prompt_back_prop(self, agentgrad_state, target_module_index, target_data, diagnosis, val_set, current_program, best_val_score, group_idx=0):
        p_curr = current_program
        dataset_g = [s['example_obj'] for s in target_data]

        if target_data and 'old_score' in target_data[0]:
            s_init = sum([s['old_score'] for s in target_data]) / len(target_data)
        else:
            self.logger.log("  >> [PromptBackProp] Warning: old_score missing, defaulting to 0.0")
            s_init = 0.0
        self.logger.log(f"  >> [PromptBackProp] Initial Local Score (S_init): {s_init:.4f} (Reused)")
        is_failed_prediction_group = any(s.get('is_failed_prediction') for s in target_data) if target_data else False

        dataset_with_feedback = []
        if is_failed_prediction_group:
            # FailedPrediction: skip examples, use only generalized_gradient
            dataset_with_feedback.append({
                'feedback': '',
                'generalized_gradient': target_data[0]['generalized_gradient']
            })
        else:
            target_samples = random.sample(target_data, min(3, len(target_data)))
            feedback = ""
            for i, sample in enumerate(target_samples):
                err = sample.get('err')
                input_data = self.format_data_for_llm(err['before_trace']['input'])

                before_output = f'The agent must output the following format:\n\n'
                before_reasoning_data = err['before_trace']['reasoning']
                if before_reasoning_data != "":
                    before_output += '[[ ## reasoning ## ]]\n' + before_reasoning_data
                for key, item in err['before_trace']['output'].items():
                    before_output += '\n\n[[ ## ' + key + ' ## ]]\n' + item
                before_output += '\n\n[[ ## completed ## ]]'

                after_output = f'The agent must output the following format:\n\n'
                after_reasoning_data = err['after_trace']['reasoning']
                if after_reasoning_data != "":
                    after_output += '[[ ## reasoning ## ]]\n' + after_reasoning_data
                for key, item in err['after_trace']['output'].items():
                    after_output += '\n\n[[ ## ' + key + ' ## ]]\n' + item
                after_output += '\n\n[[ ## completed ## ]]'

                feedback_str = f"Example {i+1}\n\n"
                feedback_str += "Input: \n"
                feedback_str += input_data
                feedback_str += "\n\nWrong Output: \n"
                feedback_str += before_output
                feedback_str += "\n\nCorrect Output: \n"
                feedback_str += after_output
                feedback_str += "\n\n"

                feedback += feedback_str
            
            dataset_with_feedback.append({
                'feedback': feedback,
                'generalized_gradient': sample['generalized_gradient']
            })

        target_module_obj = dict(p_curr.named_predictors()).get(target_module_index)
        
        old_prompt = target_module_obj.signature.instructions
        if hasattr(target_module_obj, 'extended_signature') and target_module_obj.extended_signature:
            old_prompt = target_module_obj.extended_signature.instructions

        proposer = ProposeNewInstructionModule(
            base_program=target_module_obj,
            instruction_lm=self.teacher_lm or dspy.dsp.utils.settings.lm or p_curr.get_lm(),
            dataset_with_feedback=dataset_with_feedback,
            knowledgebase_qe=self.knowledgebase_qe
        )

        try:
            prop_out = proposer.compile()
            new_instruction = prop_out['new_instruction']
            p_cand = p_curr.deepcopy()
            cand_target_module = dict(p_cand.named_predictors())[target_module_index]
            if hasattr(cand_target_module, 'extended_signature'):
                cand_target_module.extended_signature.instructions = new_instruction
            else:
                cand_target_module.signature = cand_target_module.signature.with_instructions(new_instruction)
        except Exception as e:
            self.logger.log(f"  >> Optimization generation failed: {e}")
            return current_program, best_val_score

        p_curr = p_cand

        local_results = bootstrap_trace_data(
            program=p_curr,
            dataset=dataset_g,
            metric=self.metric_fn,
            num_threads=self.num_threads,
            raise_on_error=False,
            capture_failed_parses=True
        )
        agentgrad_state.total_num_evals += len(dataset_g)

        s_local = sum([r['score'] for r in local_results]) / len(dataset_g)
        self.logger.log(f"  >> Local Score: {s_local:.4f}")

        p_star, s_star = p_curr, s_local

        # Save optimization step log
        self.save_optimization_step(
            iteration=agentgrad_state.i,
            group_idx=group_idx,
            target_module_index=target_module_index,
            old_prompt=old_prompt,
            new_prompt=new_instruction,
            target_data=target_data,
            local_results=local_results,
            current_program=p_star
        )

        if s_star > s_init + 1e-6:
             self.logger.log(f"  >> Found improvement (S_star {s_star:.4f} > S_init {s_init:.4f})")

             s_val, val_preds, val_subscores = self.valset_evaluator(p_star)
             agentgrad_state.total_num_evals += len(val_set)
             self.logger.log(f"  >> Global Validation Score: {s_val:.4f} (Prev Best: {best_val_score:.4f})")
             self.logger.log(f"Current Rollout: {agentgrad_state.total_num_evals}")
             if s_val > best_val_score:
                 self.logger.log(">>> NEW GLOBAL BEST FOUND! Adopting program.")
                 parent_idx = idxmax(agentgrad_state.per_program_tracked_scores)
                 agentgrad_state.update_state_with_new_program(
                    parent_program_idx=[parent_idx],
                    new_program=p_star,
                    trainset_score=0,
                    trainset_outputs=[],
                    trainset_subscores=[],
                    valset_score=s_val,
                    valset_outputs=val_preds,
                    valset_subscores=val_subscores,
                    run_dir=self.run_dir,
                    track_scores_on=self.track_scores_on,
                    num_metric_calls_by_discovery_of_new_program=agentgrad_state.total_num_evals
                 )
                 return p_star, s_val
             else:
                 self.logger.log("  >> Validation Score did not improve global best. Reverting.")
                 return current_program, best_val_score 
        else:
             self.logger.log(f"  >> No local improvement (S_star {s_star:.4f} <= S_init {s_init:.4f}). Reverting.")
             return current_program, best_val_score


    def serialize_obj(self, obj):
        if hasattr(obj, 'toDict'):
            return obj.toDict()
        if isinstance(obj, (list, tuple)):
            return [self.serialize_obj(i) for i in obj]
        if isinstance(obj, dict):
            return {k: self.serialize_obj(v) for k, v in obj.items()}
        if hasattr(obj, '__dict__'):
            return str(obj) # Fallback to string for complex objects
        return obj

    def save_never_solved_examples(self, iteration, failed_examples):
        if not self.run_dir or not failed_examples:
            return
            
        never_solved_dir = os.path.join(self.run_dir, "never_solved_logs")
        os.makedirs(never_solved_dir, exist_ok=True)
        
        log_file = os.path.join(never_solved_dir, f"never_solved_iter_{iteration}.json")
        
        log_data = []
        for f in failed_examples:
            log_data.append({
                "trainset_index": f.get('trainset_index'),
                "example": self.serialize_obj(f.get('example')),
                "prediction": self.serialize_obj(f.get('prediction')),
                "score": f.get('score'),
                "trace": self.serialize_obj(f.get('trace')),
                "cascade_level": f.get('failed_at_cascade_level')
            })
            
        with open(log_file, 'w', encoding='utf-8') as fs:
            json.dump(log_data, fs, indent=4, ensure_ascii=False)

    def extract_clean_trace(self, trace_data, module_index):
        """Extract and return the single trace step belonging to module_name."""
        if not trace_data: return None
        t = trace_data[len(trace_data) - module_index]
        out = t[2] if isinstance(t, tuple) and len(t) >= 3 else (t[-1] if isinstance(t, (tuple, list)) else t)
        is_failed = isinstance(out, FailedPrediction)
        out_dict = out.toDict() if hasattr(out, 'toDict') else (out if isinstance(out, dict) else {'raw_output': str(out)})
        inp = t[1].toDict() if hasattr(t[1], 'toDict') else (t[1] if isinstance(t[1], dict) else {})
        return {
            'input': inp,
            'reasoning': out_dict.get('reasoning', out_dict.get('rationale', '')),
            'output': {k: v for k, v in out_dict.items() if k not in ('reasoning', 'rationale')},
            'is_failed_prediction': is_failed
        }             

    def get_predictor_name(self, program, predictor_obj):
        for name, pred in program.named_predictors():
            if pred is predictor_obj or pred.signature == predictor_obj.signature:
                 return name
        return "Unknown"

    def save_optimization_step(self, iteration, group_idx, target_module_index, old_prompt, new_prompt, target_data, local_results, current_program):
        if not self.run_dir:
            return
            
        step_dir = os.path.join(self.run_dir, "optimization_logs")
        os.makedirs(step_dir, exist_ok=True)
        
        log_data = {
            "iteration": iteration,
            "group_idx": group_idx,
            "target_agent": target_module_index,
            "old_prompt": self.serialize_obj(old_prompt),
            "new_prompt": self.serialize_obj(new_prompt),
            "samples": []
        }
        
        for sample, res in zip(target_data, local_results):
            err = sample.get('err')
            if not err: continue
            
            # Extract reasoning and output after update
            reasoning_after = ""
            output_after = {}
            if 'trace' in res:
                for t in res['trace']:
                    if self.get_predictor_name(current_program, t[0]) == target_module_index:
                        p_out = t[2]
                        if hasattr(p_out, "toDict"):
                            out_dict = p_out.toDict()
                        elif isinstance(p_out, dict):
                            out_dict = p_out
                        else:
                            out_dict = {}
                        reasoning_after = out_dict.get('reasoning', out_dict.get('rationale', ''))
                        output_after = {k: v for k, v in out_dict.items() if k not in ('reasoning', 'rationale')}
                        break

            sample_info = {
                "trainset_index": self.serialize_obj(sample.get('trainset_index')),
                "problem": self.serialize_obj(sample.get('global_input')),
                "ground_truth": self.serialize_obj(sample.get('global_gt')),
                "previous_prediction": self.serialize_obj(sample.get('global_output')),
                "current_prediction": self.serialize_obj(res.get('prediction').response) if (res.get('prediction') and hasattr(res.get('prediction'), 'response')) else self.serialize_obj(res.get('prediction').answer) if (res.get('prediction') and hasattr(res.get('prediction'), 'answer')) else self.serialize_obj(res.get('prediction').output) if (res.get('prediction') and hasattr(res.get('prediction'), 'output')) else self.serialize_obj(str(res.get('prediction'))) if res.get('prediction') else "N/A",
                "score_before": self.serialize_obj(sample.get('old_score')),
                "score_after": self.serialize_obj(res.get('score')),
                "wrong_reasoning_trace": self.serialize_obj(err['before_trace'].get('reasoning', '')),
                "correct_reasoning_trace": self.serialize_obj(err['after_trace'].get('reasoning', '')),
                "after_update_reasoning_trace": self.serialize_obj(reasoning_after),
                "wrong_output": self.serialize_obj(err['before_trace'].get('output', {})),
                "correct_output": self.serialize_obj(err['after_trace'].get('output', {})),
                "after_update_output": self.serialize_obj(output_after),
                "gradient": self.serialize_obj(sample.get('gradient')),
                "generalized_gradient": self.serialize_obj(sample.get('generalized_gradient')),
            }
            log_data["samples"].append(sample_info)
            
        log_file = os.path.join(step_dir, f"opt_iter_{iteration}_group_{group_idx}.json")
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=4, ensure_ascii=False)

    def format_data_for_llm(self, data_dict):
        lines = []
        for key, value in data_dict.items():
            lines.append(f"{key}: {value}")

        return "\n".join(lines)

    def _get_clean_program_code(self, program):
        try:
            src_path = inspect.getfile(type(program))
        except (TypeError, OSError):
            return get_dspy_source_code(program)

        if not src_path.endswith(".py"):
            return get_dspy_source_code(program)

        origin_path = src_path[:-3] + "_origin.py"
        if not os.path.exists(origin_path):
            self.logger.log(
                f"  >> [program_code] origin file not found at {origin_path}; "
                "falling back to live program source (may include intervention code)."
            )
            return get_dspy_source_code(program)

        with open(origin_path, "r", encoding="utf-8") as f:
            return f.read()
