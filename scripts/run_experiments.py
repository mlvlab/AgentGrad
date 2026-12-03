import argparse
import os
import json
import traceback
import random

from agentgrad_artifact.utils.capture_stream_logger import Logger
from .experiment_configs import BASE_EXPERIMENT_DIR, get_benchmarks, get_optimizers, get_max_invocations

def write_evaluation_result_to_path(evaluation_result, file_path):
    os.makedirs(file_path, exist_ok=True)
    file_name = f"evaluation_result"
    if evaluation_result.optimizer:
        optimizer_header = "optimizer,optimizer_cost,optimizer_input_tokens,optimizer_output_tokens"
        optimizer_values = (
            f"{evaluation_result.optimizer},{evaluation_result.optimizer_cost},"
            f"{evaluation_result.optimizer_input_tokens},{evaluation_result.optimizer_output_tokens},"
        )
    else:
        optimizer_header = ""
        optimizer_values = ""
    with open(os.path.join(file_path, f"{file_name}.txt"), "w") as f:
        f.write(f"score,cost,input_tokens,output_tokens,{optimizer_header}\n")
        f.write(
            f"{evaluation_result.score},{evaluation_result.cost},{evaluation_result.input_tokens},"
            f"{evaluation_result.output_tokens},{optimizer_values}\n"
        )
    if evaluation_result.optimizer:
        evaluation_result.optimized_program.save(
            os.path.join(file_path, f"optimized_program"),
            save_program=True
        )
    if evaluation_result.optimizer_program_scores:
        with open(
            os.path.join(file_path, f"{file_name}_optimizer_score.txt"), "w"
        ) as f:
            f.write(",".join(evaluation_result.optimizer_program_scores))

def calculate_stats(lm) -> tuple[float, int, int]:
    cost = 0
    input_tokens = 0
    output_tokens = 0
    for i, trace in enumerate(lm.history):
        cost += trace.get("cost", None) or 0
        input_tokens += trace.get("usage", 0).get("prompt_tokens", 0)
        output_tokens += trace.get("usage", 0).get("completion_tokens", 0)

    return cost, input_tokens, output_tokens

def create_lm(lm_config):
    import dspy
    fixed_config = {
        "max_tokens": 16384,  # overriding the dspy defaults
        "num_retries": 10,
    }
    config = {k:v for k, v in lm_config.items() if k != "name"}
    return dspy.LM(**config, **fixed_config)


def run_experiment_and_write_results_actual(
    bm_idx,
    benchmark_name,
    num_threads,
    program_idx,
    prog_name,
    opt_idx,
    optim_name,
    lm_config,
    dry_run=False,
    seed=0,
):
    base_experiment_dir = BASE_EXPERIMENT_DIR
    lm_name = lm_config["name"]
    print(f"Running {benchmark_name} with {prog_name} and {optim_name} on {lm_name}")
    runs_dir_basepath = os.path.join(base_experiment_dir, "experiment_runs", f"seed_{seed}")
    run_name = f"{benchmark_name}_{prog_name}_{optim_name}_{lm_name}"
    runs_dir = os.path.join(runs_dir_basepath, run_name)

    #######################
    # Cache Setup
    #######################
    cache_dir = os.path.join(base_experiment_dir, "experiment_cache_dirs", f"seed_{seed}", run_name)
    os.makedirs(cache_dir, exist_ok=True)

    dspy_cachedir = os.path.join(cache_dir, ".dspy_cache")
    os.environ["DSPY_CACHEDIR"] = dspy_cachedir
    os.environ["DSP_CACHEDIR"] = dspy_cachedir
    os.environ["DSPY_NOTEBOOK_CACHEDIR"] = dspy_cachedir
    os.environ["DSP_NOTEBOOK_CACHEDIR"] = dspy_cachedir
    import dspy

    from agentgrad_artifact.benchmarks.benchmark import EvaluationResult
    from agentgrad_artifact.utils.metric_logger import MetricWithLogger, CounterWithLock
    from agentgrad_artifact.utils.json_default_encoder import json_encoder

    metric_lm_name = lm_config.get("metric_lm_name", lm_config["name"])
    metric_lm = lm_config.get("model", None)

    adapter = dspy.settings.adapter
    evalsetname = "testset"

    #######################
    # Obtain the benchmark, program and optimizer to execute
    #######################
    benchmark_metas, optimizers = get_benchmarks(), get_optimizers()
    benchmark_meta = benchmark_metas[bm_idx]
    program = benchmark_meta.program[program_idx]
    optimizer_config = optimizers[opt_idx][1]
    benchmark = benchmark_meta.benchmark()

    if seed != 0:
        # Shuffle the examples
        print("Shuffling the data splits: train and val")
        train_size = len(benchmark.train_set)
        combined_train_val = benchmark.train_set + benchmark.val_set
        random.Random(seed).shuffle(combined_train_val)
        benchmark.train_set = combined_train_val[:train_size]
        benchmark.val_set = combined_train_val[train_size:]

    assert benchmark_name == (benchmark_meta.name or benchmark.__class__.__name__)
    assert num_threads <= (benchmark_meta.num_threads or os.cpu_count())
    assert prog_name == getattr(program, "_name", program.__class__.__name__)
    assert optim_name == optimizers[opt_idx][0]
    if optimizers[opt_idx][1] is not None:
        assert optimizers[opt_idx][1].name == optim_name

    #######################
    # Check if this experiment has already executed successfully, if so, skip
    #######################
    if os.path.exists(runs_dir) and not os.path.exists(os.path.join(runs_dir, "evaluation_results")):
        # Move the existing directory to a backup location with a timestamp
        import shutil
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = f"{runs_dir}_backup_{timestamp}"
        print(f"Run directory {runs_dir} already exists. Moving to {backup_dir}...")
        try:
            os.rename(runs_dir, backup_dir)
            print(f"Fast-moved {runs_dir} to {backup_dir} via rename.")
        except OSError:
            shutil.move(runs_dir, backup_dir)

        directory_existed = False
    else:
        directory_existed = os.path.exists(runs_dir) and os.path.exists(os.path.join(runs_dir, "evaluation_results"))

    os.makedirs(runs_dir, exist_ok=True)

    print("Running", benchmark_name, prog_name, optim_name, lm_name, evalsetname, "seed", seed)

    metric_counter = CounterWithLock()

    print(f"Benchmark {benchmark_name} contains {len(benchmark.train_set)} train examples, {len(benchmark.val_set)} val examples and {len(benchmark.test_set)} test examples.")

    if dry_run:
        benchmark.train_set = benchmark.train_set[:2]
        benchmark.val_set = benchmark.val_set[:2]
        benchmark.test_set = benchmark.test_set[:2]
        print(f"Dry run: only using 2 examples from each set.")

    final_eval_set = benchmark.test_set

    with MetricWithLogger(
        metric_fn=benchmark_meta.metric,
        run_dir=runs_dir,
        counter_with_lock=metric_counter,
        train_dataset=benchmark.train_set,
        val_dataset=benchmark.val_set,
        test_dataset=benchmark.test_set,
        # log_example=True,
        log_prediction=True
    ) as metric_fn_with_logger, Logger(os.path.join(runs_dir, "run_log.txt")) as logger: #
        optimizer_config.init_args.update({
            "logger": logger,
            "run_dir": runs_dir,
            "use_wandb": bool(wandb_api_key),
            "wandb_api_key": wandb_api_key,
        })
        logger.log("Optimizer config:", optimizer_config)

        if not os.path.exists(os.path.join(runs_dir, "config.json")):
            with open(os.path.join(runs_dir, "config.json"), "w") as f:
                json.dump({
                    "benchmark_name": benchmark_name,
                    "program_name": prog_name,
                    "program": program,
                    "optimizer_name": optim_name,
                    "lm_name": lm_name,
                    "lm_config": (
                        {**lm_config, "api_key": "env:OPENAI_API_KEY"}
                        if "api_key" in lm_config else lm_config
                    ),
                    "num_threads": num_threads,
                    "optimizer_config": optimizer_config,
                    "metric_lm_name": metric_lm_name,
                    "metric_lm": metric_lm,
                }, f, default=json_encoder)

        if directory_existed:
            print(f"Run directory {runs_dir} already exists. Skipping...")
            return

        eval_results = EvaluationResult(
            benchmark=benchmark_name,
            program=prog_name,
        )

        # Run the optimizer, and then run the final evaluation
        optimizer = optimizer_config.optimizer
        init_args = optimizer_config.init_args.copy()

        #######################
        # Add various configurations to the init_args of the optimizer
        #######################
        if "add_max_metric_calls" in optimizer_config.langProBe_configs and optimizer_config.langProBe_configs["add_max_metric_calls"]:
            # f"{benchmark_name}_{prog_name}_{optim_name}_{lm_name}"
            num_mipro_invocations = get_max_invocations(benchmark_name, prog_name, metric_lm_name, opt=optimizer_config.langProBe_configs.get("max_metric_calls_source_opt_name"))
            assert num_mipro_invocations is not None, f"Could not find max invocations for {benchmark_name}, {prog_name}, {metric_lm_name}"
            init_args["max_metric_calls"] = num_mipro_invocations

        init_args['seed'] = seed

        compile_args = optimizer_config.compile_args
        langProBe_configs = optimizer_config.langProBe_configs | {"name": optimizer_config.name}
        optimizer = optimizer(metric=metric_fn_with_logger, **init_args)

        lm_for_optimizer = create_lm(lm_config)
        dspy.configure(lm=lm_for_optimizer, adapter=adapter)

        print("STARTING COMPILATION FOR", benchmark_name, prog_name, optim_name, lm_name, evalsetname, "seed", seed)

        if "use_valset" in langProBe_configs and langProBe_configs["use_valset"]:
            optimized_program = optimizer.compile(
                program,
                trainset=benchmark.train_set,
                valset=benchmark.val_set,
                **compile_args,
            )
        else:
            assert False

        (
            eval_results.optimizer_cost,
            eval_results.optimizer_input_tokens,
            eval_results.optimizer_output_tokens,
        ) = calculate_stats(lm_for_optimizer)

        eval_results.optimizer = optim_name
        eval_results.optimized_program = optimized_program

        dspy.configure(lm=None, adapter=None)
        del lm_for_optimizer

        evaluate_prog = dspy.Evaluate(
            devset=final_eval_set,
            metric=metric_fn_with_logger,
            num_threads=num_threads,
            display_progress=True,
            max_errors=len(final_eval_set)*10,
            provide_traceback=True,
        )

        eval_lm = create_lm(lm_config)
        dspy.configure(lm=eval_lm, adapter=adapter)
        score = evaluate_prog(optimized_program)
        eval_results.score = score
        eval_results.cost, eval_results.input_tokens, eval_results.output_tokens = calculate_stats(
            eval_lm
        )

        dspy.configure(lm=None, adapter=None)
        del eval_lm

        write_evaluation_result_to_path(
            eval_results,
            os.path.join(runs_dir, "evaluation_results"),
        )

def run_experiment_and_write_results(*args, **kwargs):
    try:
        return run_experiment_and_write_results_actual(*args, **kwargs)
    except Exception as e:
        print(traceback.format_exc())
        raise e

def parse_arguments():
    parser = argparse.ArgumentParser(description='Run one AgentGrad main-table experiment.')

    # Argument 1: dry_run
    # Defaults to False. If --dry_run is passed, it becomes True.
    parser.add_argument(
        '--dry_run',
        action='store_true',
        default=False,
        help='Set to true for a dry run (default: False)'
    )

    parser.add_argument('--bm_idx', type=int, required=True, help='Index of the benchmark to run')
    parser.add_argument('--benchmark_name', type=str, required=True, help='Name of the benchmark to run')
    parser.add_argument('--num_threads', type=int, default=1, help='Number of threads to use for the benchmark (default: 1)')
    parser.add_argument('--program_idx', type=int, required=True, help='Index of the program to run')
    parser.add_argument('--prog_name', type=str, required=True, help='Name of the program to run')
    parser.add_argument('--opt_idx', type=int, required=True, help='Index of the optimizer to run')
    parser.add_argument('--optim_name', type=str, required=True, help='Name of the optimizer to run')
    parser.add_argument('--lm_config', type=json.loads, required=True, help='JSON string of the LM configuration')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for reproducibility (default: 0)')

    args = parser.parse_args()

    if 'api_key' in args.lm_config and args.lm_config['api_key'].startswith('env:'):
        # If the API key is specified as an environment variable, we will set it here
        env_var = args.lm_config['api_key'].split(':')[1]
        if env_var in os.environ:
            args.lm_config['api_key'] = os.environ[env_var]
        else:
            raise ValueError(f"Environment variable {env_var} not found. Please set it before running the script. It is required for the LM configuration.")

    return args

if __name__ == "__main__":
    assert "OPENAI_API_KEY" in os.environ, "Please set the OPENAI_API_KEY environment variable."
    wandb_api_key = os.environ.get("WANDB_API_KEY")
    args = parse_arguments()
    run_experiment_and_write_results(
        **args.__dict__,
    )
