from pathlib import Path

from agentgrad_artifact.utils.optimizers import OptimizerConfig


BASE_EXPERIMENT_DIR = str((Path(__file__).parent.parent / "experiment_runs_data").resolve())


def get_benchmarks():
    from agentgrad_artifact.benchmarks.hover import benchmark as hover_metas
    from agentgrad_artifact.benchmarks.hotpotQA import benchmark as hotpot_metas
    from agentgrad_artifact.benchmarks.papillon import benchmark as papillon_metas
    from agentgrad_artifact.benchmarks.IFBench import benchmark as ifbench_metas
    from agentgrad_artifact.benchmarks.MACM_math import benchmark as macm_metas

    return [
        *hover_metas,      # bm_idx=0
        *hotpot_metas,     # bm_idx=1
        *papillon_metas,   # bm_idx=2
        *ifbench_metas,    # bm_idx=3
        *macm_metas,       # bm_idx=4
    ]


def get_optimizers():
    from agentgrad_artifact.agentgrad.agentgrad import AgentGrad

    return [
        (
            "AgentGrad",
            OptimizerConfig(
                optimizer=AgentGrad,
                init_args={
                    "track_scores_on": "val",
                },
                compile_args={},
                langProBe_configs={
                    "use_valset": True,
                    "add_max_metric_calls": True,
                    "max_metric_calls_source_opt_name": "MIPROv2-Heavy",
                },
                name="AgentGrad",
            ),
        )
    ]


def get_max_invocations(bench, prog, model, opt):
    """Budget-matched metric-call limits used for the main table."""
    del model
    known_max_calls = {
        ("HotpotQABench", "HotpotMultiHop", "MIPROv2-Heavy"): 6871,
        ("Papillon", "PAPILLON", "MIPROv2-Heavy"): 2426,
        ("hoverBench", "HoverMultiHop", "MIPROv2-Heavy"): 7051,
        ("IFBench", "IFBenchCoT2StageProgram", "MIPROv2-Heavy"): 3593,
        ("macm_math", "MACMMathProgram", "MIPROv2-Heavy"): 3980,
    }
    try:
        return known_max_calls[(bench, prog, opt)]
    except KeyError as exc:
        raise ValueError(f"No main-table budget for {(bench, prog, opt)}") from exc