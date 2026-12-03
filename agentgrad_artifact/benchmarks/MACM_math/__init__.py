from ..benchmark import BenchmarkMeta

from .data import MACMMathBench
from .program import MACMMathProgram
from .metric import answer_match


# MACM with the original 3-voter majority behavior. Voters run sequentially
# inside program.py so DSPy can capture every predictor trace.
_program = MACMMathProgram(
    times=1,
    n=1,
    min_voters=3,
    max_voters=3,
)

benchmark = [
    BenchmarkMeta(
        benchmark=MACMMathBench,
        program=[_program],
        metric=answer_match,
        dataset_mode="lite",
        name="macm_math",
    )
]
