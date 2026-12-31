#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in ""|--record) ;; *) echo "Usage: ./scripts/verify.sh [--record]" >&2; exit 2;; esac

echo "Checking local-only verification and tracked files"
if [[ -d .github/workflows ]] && find .github/workflows \( -name '*.yaml' -o -name '*.yml' \) | grep -q .; then
  echo "Hosted workflows are disabled" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.(status|prompt\.txt|runner\.sh|events\.jsonl|last\.md)|.*\.(DONE|dta|log)|target/.*|__pycache__/.*|\.github/workflows/.*\.ya?ml)$'; then
  echo "Unexpected generated or workflow files" >&2
  exit 1
fi
for file in .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md test.DONE target/test __pycache__/test.pyc test.log test.dta; do
  git check-ignore -q --no-index "$file"
done
export RUSTFLAGS="-C target-cpu=native"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
for py in "${PYTHON:-/tmp/sota-venv/bin/python}" python3; do
  if "$py" -c 'import scipy, numpy, statsmodels.api' 2>/dev/null; then
    python_bin="$py"
    break
  fi
done
: "${python_bin:?Set PYTHON to an interpreter with NumPy, SciPy and statsmodels}"
cargo fmt --all --check
cargo test --locked --release
cargo build --locked --release
bin=target/release/occbin
"$bin" models >/dev/null
"$bin" irf --model nk_zlb --shock 0 --size -0.025 --horizon 16 >/dev/null
"$bin" sim --model nk_collateral_zlb --periods 40 --seed 7 >/dev/null
for mode in inversion pkf; do
  "$bin" filter --model nk_zlb --periods 32 --mode "$mode" >/dev/null
  "$bin" history --input data/us_nk_dsge.csv --mode "$mode" >/dev/null
done
"$bin" decomp --model nk_zlb --periods 32 >/dev/null
"$python_bin" scripts/check_input.py
for name in reference filter; do
  clang -std=c11 -O3 -mcpu=native -Wall -Wextra -Werror "benchmarks/$name.c" -o "target/${name}_c" -lm
done
"$python_bin" benchmarks/check.py target/results.json
"$python_bin" scripts/report.py "${1:-}"
echo "All local verification gates passed"
