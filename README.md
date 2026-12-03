<div align="center">

# AgentGrad: Intervention-guided Prompt Optimization for Multi-Agent Systems

[![arXiv](https://img.shields.io/badge/arXiv-2609.08572-b31b1b.svg)](https://arxiv.org/pdf/2609.08572)

**Jaewon Chu**<sup>1</sup>&nbsp;&nbsp; **Jinwoo Seo**<sup>2</sup>&nbsp;&nbsp; **Jaewon Cho**<sup>2</sup>&nbsp;&nbsp; **Jeehye Na**<sup>2</sup>&nbsp;&nbsp; **Yunyang Xiong**<sup>3</sup>&nbsp;&nbsp; **Youngdae Kim**<sup>4</sup>&nbsp;&nbsp; **Hyunwoo J. Kim**<sup>2</sup>

<sup>1</sup> Korea University &nbsp;&nbsp; <sup>2</sup> KAIST &nbsp;&nbsp; <sup>3</sup> Meta &nbsp;&nbsp; <sup>4</sup> UNIST

</div>

## Code

This repository contains the code for the AgentGrad main-table experiments:
HoVer, HotpotQA, PAPILLON, IFBench, and MACM-MATH with gpt-5-mini.

### Setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e agentgrad_artifact/utils/dspy  # vendored DSPy fork; install before the project
pip install -e .
export OPENAI_API_KEY=...
```

W&B is optional. Set `WANDB_API_KEY` only if you want the original experiment
tracking behavior.

### Run

Run all five AgentGrad benchmarks for seeds 0, 1, and 2:

```bash
./run_main_table.sh
```

For a cheap wiring check, append `--dry_run`. This still makes model calls.
Outputs are written under `experiment_runs_data/`, which is Git-ignored.

## Citation

```bibtex
@article{chu2026agentgrad,
  title={AgentGrad: Intervention-guided Prompt Optimization for Multi Agent Systems},
  author={Chu, Jaewon and Seo, Jinwoo and Cho, Jaewon and Na, Jeehye and Xiong, Yunyang and Kim, Youngdae and Kim, Hyunwoo J},
  journal={NeurIPS},
  year={2026}
}
```

## License and acknowledgements

This code is derived from
[gepa-ai/gepa-artifact](https://github.com/gepa-ai/gepa-artifact), released
under the MIT License; see `LICENSE`.

- `agentgrad_artifact/utils/dspy/` is the DSPy fork the experiments ran with
  (MIT; see its own `LICENSE`).
- `agentgrad_artifact/benchmarks/IFBench/utils_ifbench/` contains instruction
  checkers from IFEval (Google Research) and IFBench (Allen Institute for AI),
  licensed under Apache-2.0; each file keeps its license header.
- The bundled IFBench and MATH (MACM) data, and the HoVer, HotpotQA, and PUPA
  datasets downloaded from Hugging Face at run time, remain under their own
  licenses.
