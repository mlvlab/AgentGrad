from copy import deepcopy
import os
import traceback
import dspy
import random
import itertools
import json

class AgentGradState:
    program_candidates: list[dspy.Module]
    parent_program_for_candidate: list[list[int | None]]

    program_full_scores: list[float]
    program_full_scores_val_set: list[float]
    
    pareto_front: list[float]
    
    program_at_pareto_front: list[set[int]]
    program_at_pareto_front_valset: list[set[int]]

    prog_candidate_train_subscores: list[list[float]]
    prog_candidate_val_subscores: list[list[float]]

    list_of_named_predictors: list[str]
    named_predictor_id_to_update_next_for_program_candidate: list[int]

    i: int
    num_full_ds_evals: int

    total_num_evals_per_trainval_instance: float
    total_num_evals: int

    num_metric_calls_by_discovery: list[int]


    rng1: random.Random
    rng2: random.Random

    full_program_trace: list

    per_program_tracked_scores: list[float]
    track_scores_on: str

    def __init__(
        self, 
        base_program: dspy.Module, 
        base_trainset_eval_output: tuple[float, list[dspy.Prediction], list[float]],
        base_valset_eval_output: tuple[float, list[dspy.Prediction], list[float]],
        seed: int, 
        track_scores_on: str,
    ):
        base_program_full_score = base_trainset_eval_output[0]
        base_pareto_front = base_trainset_eval_output[2]
        self.valset_base_score = base_valset_eval_output[0]
        base_valset_pareto_front = base_valset_eval_output[2]

        base_program_lm = base_program.get_lm()
        first_program_candidate = base_program.deepcopy()
        first_program_candidate.set_lm(base_program_lm)

        self.program_candidates = [first_program_candidate]
        self.program_full_scores = [base_program_full_score]
        self.program_full_scores_val_set = [self.valset_base_score]
        if base_program_full_score is not None:
            # track_scores_on == 'train_val'
            self.per_program_tracked_scores = [(base_program_full_score*len(base_pareto_front) + self.valset_base_score*len(base_valset_pareto_front)) / (len(base_pareto_front) + len(base_valset_pareto_front))]
        else:
            # track_scores_on == 'val'
            self.per_program_tracked_scores = [self.valset_base_score]

        self.pareto_front = base_pareto_front
        self.pareto_front_valset = base_valset_pareto_front
        self.parent_program_for_candidate = [[None]]
        self.program_at_pareto_front = [{0} for _ in range(len(base_pareto_front))]
        self.program_at_pareto_front_valset = [{0} for _ in range(len(base_valset_pareto_front))]
        self.list_of_named_predictors = [k[0] for k in base_program.named_predictors()]
        self.named_predictor_id_to_update_next_for_program_candidate = [0]
        self.i = -1
        self.rng1 = random.Random(seed)
        self.rng2 = random.Random(seed+1)

        self.prog_candidate_train_subscores = [base_trainset_eval_output[2]]
        self.prog_candidate_val_subscores = [base_valset_eval_output[2]]
        self.num_metric_calls_by_discovery = [0]

        self.track_scores_on = track_scores_on

        self.full_program_trace = []

    def is_consistent(self):
        if self.track_scores_on == 'train_val':
            assert len(self.program_candidates) == len(self.program_full_scores)
            assert len(self.prog_candidate_train_subscores) == len(self.program_candidates)
            assert len(self.pareto_front) == len(self.program_at_pareto_front)
            for prog_list in self.program_at_pareto_front:
                for prog_idx in prog_list:
                    assert prog_idx < len(self.program_candidates), "Program index in pareto front exceeds number of program candidates"

        assert len(self.program_candidates) == len(self.program_full_scores_val_set)
        assert len(self.program_candidates) == len(self.per_program_tracked_scores)
        assert len(self.program_candidates) == len(self.parent_program_for_candidate)
        assert len(self.program_candidates) == len(self.named_predictor_id_to_update_next_for_program_candidate)
        
        assert len(self.prog_candidate_val_subscores) == len(self.program_candidates)
        assert len(self.pareto_front_valset) == len(self.program_at_pareto_front_valset)
        assert len(self.program_candidates) == len(self.num_metric_calls_by_discovery)

        for prog_list in self.program_at_pareto_front_valset:
            for prog_idx in prog_list:
                assert prog_idx < len(self.program_candidates), "Program index in valset pareto front exceeds number of program candidates"

        return True

    def save(self, run_dir:str):
        for prog_idx, curr_prog in enumerate(self.program_candidates):
            dir_to_save = os.path.join(run_dir, "prog_candidates", str(prog_idx))
            os.makedirs(dir_to_save, exist_ok=True)
            curr_prog_lm = curr_prog.get_lm()
            curr_prog.set_lm(None)
            curr_prog.save(dir_to_save, save_program=True)
            curr_prog.set_lm(curr_prog_lm)
        
        # Save all the other state except programs as pickle
        with open(os.path.join(run_dir, "agentgrad_state.bin"), 'wb') as f:
            import pickle
            d = {k: v for k, v in self.__dict__.items() if k != 'program_candidates'}
            pickle.dump(d, f)
    
    @staticmethod
    def load(run_dir: str) -> 'AgentGradState':
        with open(os.path.join(run_dir, "agentgrad_state.bin"), 'rb') as f:
            import pickle
            d = pickle.load(f)
        state = AgentGradState.__new__(AgentGradState)
        state.__dict__.update(d)
        state.program_candidates = []
        for i in itertools.count():
            dir_to_load = os.path.join(run_dir, "prog_candidates", str(i))
            if not os.path.exists(dir_to_load):
                break
            prog = dspy.load(dir_to_load)
            state.program_candidates.append(prog)
        
        if state.track_scores_on == 'train_val':
            assert len(state.program_candidates) == len(state.program_full_scores)
            assert len(state.pareto_front) == len(state.program_at_pareto_front)
        else:
            assert len(state.program_candidates) == len(state.program_full_scores_val_set)
            assert len(state.pareto_front_valset) == len(state.program_at_pareto_front_valset)

        assert len(state.program_candidates) == len(state.parent_program_for_candidate)
        assert len(state.program_candidates) == len(state.named_predictor_id_to_update_next_for_program_candidate)

        return state

    def update_state_with_new_program(self, parent_program_idx, new_program, trainset_score, trainset_outputs, trainset_subscores, valset_score, valset_outputs, valset_subscores, run_dir, track_scores_on, num_metric_calls_by_discovery_of_new_program):
        new_program_idx = len(self.program_candidates)
        self.program_candidates.append(new_program)
        self.num_metric_calls_by_discovery.append(num_metric_calls_by_discovery_of_new_program)
        # Find the highest predictor id from the parent programs
        max_predictor_id = max([self.named_predictor_id_to_update_next_for_program_candidate[p] for p in parent_program_idx])
        self.named_predictor_id_to_update_next_for_program_candidate.append(max_predictor_id)
        self.parent_program_for_candidate.append(parent_program_idx)

        if track_scores_on == 'train_val':
            for task_idx, (old_score, new_score) in enumerate(zip(self.pareto_front, trainset_subscores)):
                if new_score > old_score:
                    os.makedirs(os.path.join(run_dir, "generated_best_outputs", f"task_{task_idx}"), exist_ok=True)
                    with open(os.path.join(run_dir, "generated_best_outputs", f"task_{task_idx}", f"iter_{self.i+1}_prog_{new_program_idx}.json"), 'w') as f:
                        json.dump(trainset_outputs[task_idx], f, indent=4, default=json_default)

            self.pareto_front, self.program_at_pareto_front = update_pareto_front(
                new_prog_all_scores=trainset_subscores,
                new_program_idx=new_program_idx,
                pareto_front=self.pareto_front,
                program_at_pareto_front=self.program_at_pareto_front
            )

            self.program_full_scores.append(trainset_score)
            self.prog_candidate_train_subscores.append(trainset_subscores)
            assert len(trainset_subscores) == len(self.program_at_pareto_front)
        
        self.prog_candidate_val_subscores.append(valset_subscores)
        self.program_full_scores_val_set.append(valset_score)
        for task_idx, (old_score, new_score) in enumerate(zip(self.pareto_front_valset, valset_subscores)):
            if new_score > old_score:
                self.pareto_front_valset[task_idx] = new_score
                self.program_at_pareto_front_valset[task_idx] = {new_program_idx}
                os.makedirs(os.path.join(run_dir, "generated_best_outputs_valset", f"task_{task_idx}"), exist_ok=True)
                with open(os.path.join(run_dir, "generated_best_outputs_valset", f"task_{task_idx}", f"iter_{self.i+1}_prog_{new_program_idx}.json"), 'w') as f:
                    json.dump(valset_outputs[task_idx], f, indent=4, default=json_default)
            elif new_score == old_score:
                self.program_at_pareto_front_valset[task_idx].add(new_program_idx)
        
        assert len(valset_subscores) == len(self.program_at_pareto_front_valset)

        if track_scores_on == 'train_val':
            train_val_weighted_agg_scores_for_all_programs = calculate_aggregate_trainval_scores(
                prog_ids=range(len(self.program_candidates)),
                train_scores=self.program_full_scores,
                val_scores=self.program_full_scores_val_set,
                trainset_len=len(trainset_subscores),
                valset_len=len(valset_subscores)
            )
            self.per_program_tracked_scores = train_val_weighted_agg_scores_for_all_programs
        else:
            self.per_program_tracked_scores = self.program_full_scores_val_set

        linear_pareto_front_program_idx = idxmax(self.per_program_tracked_scores)

        return new_program_idx, linear_pareto_front_program_idx

def calculate_aggregate_trainval_scores(prog_ids, train_scores, val_scores, trainset_len, valset_len):
    train_val_weighted_agg_scores_for_all_programs = []
    for prog_idx in prog_ids:
        train_score = train_scores[prog_idx]
        val_score = val_scores[prog_idx]
        train_weight = trainset_len / (trainset_len + valset_len)
        val_weight = valset_len / (trainset_len + valset_len)
        weighted_agg_score = train_weight * train_score + val_weight * val_score
        train_val_weighted_agg_scores_for_all_programs.append(weighted_agg_score)
    
    return train_val_weighted_agg_scores_for_all_programs

def json_default(x):
    """Default JSON encoder for objects that are not serializable by default."""
    try:
        return {**x}
    except:
        return repr(x)

def idxmax(lst):
    """Return the index of the maximum value in a list."""
    max_val = max(lst)
    return lst.index(max_val)

def update_pareto_front(new_prog_all_scores, new_program_idx, pareto_front, program_at_pareto_front):
    pareto_front = deepcopy(pareto_front)
    program_at_pareto_front = deepcopy(program_at_pareto_front)

    for score_idx, score in enumerate(new_prog_all_scores):
        if score > pareto_front[score_idx]:
            program_at_pareto_front[score_idx] = {new_program_idx}
            pareto_front[score_idx] = score
        elif score == pareto_front[score_idx]:
            program_at_pareto_front[score_idx].add(new_program_idx)
        else:
            pass

    return pareto_front, program_at_pareto_front

def write_eval_output_to_directory(eval_out, output_dir):
    for task_idx, score in enumerate(eval_out[2]):
        os.makedirs(os.path.join(output_dir, f"task_{task_idx}"), exist_ok=True)
        with open(os.path.join(output_dir, f"task_{task_idx}", f"iter_{0}_prog_0.json"), 'w') as f:
            json.dump(eval_out[1][task_idx], f, indent=4, default=json_default)

def initialize_wandb(wandb_api_key: str = None, run_dir: str = None):
    try:
        import wandb
        if wandb_api_key:
            wandb.login(key=wandb_api_key, verify=True)
        else:
            wandb.login()
    except ImportError:
        raise ImportError("wandb is not installed. Please install it or set use_wandb=False.")
    except Exception as e:
        # raise RuntimeError(f"Error logging into wandb: {e}")
        print(f"Warning: Failed to login to wandb: {e}")
    wandb_run = wandb.init(
        project="agentgrad",
        dir=os.path.join(run_dir, "wandb"),
        name=run_dir,
    )
    return wandb_run

def initialize_agentgrad_state(agentgrad_state_to_use, run_dir, logger, base_dspy_program, trainset_evaluator, valset_evaluator, seed, track_scores_on, train_val_size):
    if agentgrad_state_to_use is None:
        if os.path.exists(os.path.join(run_dir, "agentgrad_state.bin")) and os.path.exists(os.path.join(run_dir, "prog_candidates")):
            logger.log("Loading AgentGrad state from run dir")
            agentgrad_state = AgentGradState.load(run_dir)
        else:
            num_evals_run = 0
            if track_scores_on == 'train_val':
                try:
                    eval_out = trainset_evaluator(base_dspy_program)
                    num_evals_run += len(eval_out[2])
                except Exception as e:
                    logger.log(f"Exception during eval: {e}")
                    logger.log(traceback.format_exc())
                    raise e
                write_eval_output_to_directory(eval_out, os.path.join(run_dir, "generated_best_outputs"))
            else:
                eval_out = (None, [], [])

            valset_out = valset_evaluator(base_dspy_program)
            write_eval_output_to_directory(valset_out, os.path.join(run_dir, "generated_best_outputs_valset"))
            num_evals_run += len(valset_out[2])

            agentgrad_state = AgentGradState(
                base_dspy_program, 
                eval_out,
                valset_out,
                seed,
                track_scores_on=track_scores_on,
            )

            agentgrad_state.num_full_ds_evals = 1
            agentgrad_state.total_num_evals_per_trainval_instance = num_evals_run / train_val_size
            agentgrad_state.total_num_evals = num_evals_run

    else:
        agentgrad_state = agentgrad_state_to_use

    return agentgrad_state
