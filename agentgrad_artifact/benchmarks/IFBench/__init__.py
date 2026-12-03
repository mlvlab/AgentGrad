from .ifbench_data import IFBench
from .ifbench_program import IFBenchCoT2StageProgram
from .ifbench_metric import metric

from ..benchmark import BenchmarkMeta

benchmark = [
    BenchmarkMeta(
        IFBench,
        [
            IFBenchCoT2StageProgram(),
        ],
        metric=metric,
    )
]
