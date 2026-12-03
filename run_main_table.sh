#!/usr/bin/env bash
set -u

cd "$(dirname "$0")"

: "${OPENAI_API_KEY:?Set OPENAI_API_KEY before running.}"

LM_CONFIG='{"name":"gpt-5-mini","model":"openai/gpt-5-mini","api_key":"env:OPENAI_API_KEY","temperature":1.0}'
NUM_THREADS="${NUM_THREADS:-10}"

benchmarks=(
  "0 hoverBench HoverMultiHop"
  "1 HotpotQABench HotpotMultiHop"
  "2 Papillon PAPILLON"
  "3 IFBench IFBenchCoT2StageProgram"
  "4 macm_math MACMMathProgram"
)

for seed in 0 1 2; do
  for benchmark in "${benchmarks[@]}"; do
    read -r bm_idx benchmark_name prog_name <<< "${benchmark}"
    python -m scripts.run_experiments \
      --bm_idx "${bm_idx}" \
      --benchmark_name "${benchmark_name}" \
      --num_threads "${NUM_THREADS}" \
      --program_idx 0 \
      --prog_name "${prog_name}" \
      --opt_idx 0 \
      --optim_name AgentGrad \
      --lm_config "${LM_CONFIG}" \
      --seed "${seed}" "$@"
  done
done
