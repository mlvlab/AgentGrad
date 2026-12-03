import dspy

from ..benchmark import BenchmarkMeta

from .papillon_data import Papillon
from .papillon_program import PAPILLON
from .papillon_utils import compute_overall_score

untrusted_lm = dspy.LM(model="openai/gpt-4.1-mini")

benchmark = [
    BenchmarkMeta(
        Papillon,
        [
            PAPILLON(untrusted_model=untrusted_lm),
        ],
        compute_overall_score,
    )
]
