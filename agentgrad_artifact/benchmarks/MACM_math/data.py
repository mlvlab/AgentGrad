import json
import random
from pathlib import Path
from typing import List, Optional

import dspy


def _data_dir() -> Path:
    return Path(__file__).resolve().parent / "data"


def _safe_str(x, default: str = "") -> str:
    if x is None:
        return default
    try:
        return str(x).strip()
    except Exception:
        return default


def _read_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise RuntimeError(f"Failed to parse JSONL: {path}:{line_idx}: {e}") from e
    return rows


def _make_example(row: dict) -> dspy.Example:
    problem = _safe_str(row.get("problem", ""))
    answer = _safe_str(row.get("answer", ""))
    solution = _safe_str(row.get("solution", ""))

    category = _safe_str(row.get("category", ""))
    level = _safe_str(row.get("level", ""))
    sample_id = _safe_str(row.get("id", ""))
    source_path = _safe_str(row.get("source_path", ""))
    split = _safe_str(row.get("split", ""))

    return dspy.Example(
        question=problem,
        answer=answer,
        solution=solution,
        category=category,
        level=level,
        sample_id=sample_id,
        source_path=source_path,
        split=split,
    ).with_inputs("question")


class MACMMathBench:
    def __init__(
        self,
        dataset_mode: str = "lite",
        seed: int = 0,
        max_items: Optional[int] = None,
        data_root: Optional[str] = None,
        drop_no_answer: bool = True,
    ):
        root = Path(data_root) if data_root else _data_dir()

        train_path = root / "train.jsonl"
        val_path = root / "val.jsonl"
        test_path = root / "test.jsonl"

        assert train_path.exists(), f"train.jsonl not found: {train_path}"
        assert val_path.exists(), f"val.jsonl not found: {val_path}"
        assert test_path.exists(), f"test.jsonl not found: {test_path}"

        train_rows = _read_jsonl(train_path)
        val_rows = _read_jsonl(val_path)
        test_rows = _read_jsonl(test_path)

        if drop_no_answer:
            train_rows = [r for r in train_rows if _safe_str(r.get("answer", ""))]
            val_rows = [r for r in val_rows if _safe_str(r.get("answer", ""))]
            test_rows = [r for r in test_rows if _safe_str(r.get("answer", ""))]

        rng = random.Random(seed)
        rng.shuffle(train_rows)
        rng.shuffle(val_rows)
        rng.shuffle(test_rows)

        if max_items is not None:
            max_items = int(max_items)
            train_rows = train_rows[:max_items]
            val_rows = val_rows[:max_items]
            test_rows = test_rows[:max_items]

        self.train_set = [_make_example(r) for r in train_rows]
        self.val_set = [_make_example(r) for r in val_rows]
        self.test_set = [_make_example(r) for r in test_rows]
        self.dev_set = self.val_set

        if not self.train_set or not self.val_set or not self.test_set:
            raise RuntimeError(
                "[MACMMathBench] empty split produced. "
                f"root={root}, max_items={max_items}, drop_no_answer={drop_no_answer}, "
                f"train={len(self.train_set)}, val={len(self.val_set)}, test={len(self.test_set)}"
            )
