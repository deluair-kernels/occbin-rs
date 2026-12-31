#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [Gate 1/6] Zero Hosted GitHub Actions CI Check ==="
if [ -d ".github/workflows" ] && find .github/workflows -maxdepth 2 \( -name '*.yml' -o -name '*.yaml' \) | grep -q .; then
  echo "FAIL: Found hosted GitHub Actions workflow under .github/workflows/. All CI must be local." >&2
  exit 1
fi
echo "PASS: Zero .github/workflows/*.yml files."

echo "=== [Gate 2/6] Cargo Release Build & Test Suite ==="
cargo test --release
cargo build --release

echo "=== [Gate 3/6] CLI Smoke Verification ==="
./target/release/occbin models >/dev/null
./target/release/occbin irf --model nk_zlb --shock 0 --size -0.025 --horizon 16 >/dev/null
./target/release/occbin sim --model nk_collateral_zlb --periods 40 --seed 7 >/dev/null
./target/release/occbin filter --model nk_zlb --periods 32 --mode inversion >/dev/null
./target/release/occbin filter --model nk_zlb --periods 32 --mode pkf >/dev/null
./target/release/occbin decomp --model nk_zlb --periods 32 >/dev/null
echo "PASS: All CLI subcommands exited 0."

echo "=== [Gate 4/6] Compile Clang -O3 C Reference ==="
clang -O3 -mcpu=native -Wall -Wextra -o benchmarks/reference_c benchmarks/reference.c -lm
echo "PASS: Compiled benchmarks/reference_c cleanly."

echo "=== [Gate 5/6] Parity Verification & Benchmark Regeneration (Rust vs C -O3 vs Python/SciPy) ==="
find_python() {
  local candidates=()
  if [ -n "${PYTHON:-}" ]; then candidates+=("$PYTHON"); fi
  candidates+=("python3" "$HOME/bdpolicylab/.venv/bin/python3" "$HOME/econ-eval/.venv/bin/python3")
  for py in "${candidates[@]}"; do
    if command -v "$py" >/dev/null 2>&1 || [ -x "$py" ]; then
      if "$py" -c "import numpy, scipy" >/dev/null 2>&1; then
        echo "$py"
        return 0
      fi
    fi
  done
  return 1
}

if PY_BIN="$(find_python)"; then
  "$PY_BIN" benchmarks/check.py
elif command -v uv >/dev/null 2>&1; then
  uv run --with numpy --with scipy python3 benchmarks/check.py
else
  echo "FAIL: Could not locate Python with numpy & scipy." >&2
  exit 1
fi

echo "=== [Gate 6/6] Validate benchmarks/results.json ==="
if [ ! -s benchmarks/results.json ]; then
  echo "FAIL: benchmarks/results.json is missing or empty." >&2
  exit 1
fi
python3 -c 'import json; d = json.load(open("benchmarks/results.json")); assert "simulation_benchmarks" in d and "filter_benchmarks" in d; print("PASS: benchmarks/results.json verified (", len(d["simulation_benchmarks"]), "sim +", len(d["filter_benchmarks"]), "filter workloads).")'

echo "=== ALL LOCAL VERIFICATION GATES PASSED ==="
