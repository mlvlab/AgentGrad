import dspy.evaluate
from .hotpot_data import HotpotQABench
from .hotpot_program import HotpotMultiHop
from ..benchmark import BenchmarkMeta

benchmark = [
    BenchmarkMeta(
        HotpotQABench,
        [
            HotpotMultiHop(),
        ],
        dspy.evaluate.answer_exact_match,
    )
]
