#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Local developer-managed binaries in `.toolchain/bin` (if installed) take precedence;
# verify their SHA-256 digests when `.toolchain/checksums.sha256` is present.
if [ -f "$ROOT/.toolchain/checksums.sha256" ]; then
  echo "[verify] toolchain binary checksums"
  (cd "$ROOT/.toolchain" && sha256sum -c checksums.sha256 </dev/null)
fi
export PATH="$ROOT/.toolchain/bin:$HOME/.cargo/bin:$PATH"

CARGO_EXTRA_ARGS=()
if [ "${VERIFY_OFFLINE:-1}" = "1" ]; then
  CARGO_EXTRA_ARGS+=(--offline)
fi
if [ "${VERIFY_STRICT_TREE:-0}" = "1" ]; then
  export BAYES_BISECT_STRICT_TREE=1
fi

run_cargo() {
  local rc=0
  cargo "$@" </dev/null || rc=$?
  if [ "$rc" -ne 0 ]; then
    if [ "${VERIFY_OFFLINE:-1}" = "1" ]; then
      echo "[verify] HINT: offline mode is active; on a fresh clone run 'cargo fetch --locked' first or set VERIFY_OFFLINE=0" >&2
    fi
    exit "$rc"
  fi
}

echo "[verify] rustfmt"
cargo fmt --check </dev/null

toolchains=""
if command -v rustup >/dev/null 2>&1; then
  toolchains="$(rustup toolchain list </dev/null)"
fi
if [[ $'\n'"$toolchains" == *$'\n'1.85.0* ]]; then
  echo "[verify] clippy (MSRV 1.85.0)"
  run_cargo +1.85.0 clippy --workspace --all-targets --locked ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"} -- -D warnings
  echo "[verify] tests (MSRV 1.85.0)"
  run_cargo +1.85.0 test --workspace --all-targets --locked ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"}
elif [ "${VERIFY_REQUIRE_MSRV:-0}" = "1" ]; then
  echo "[verify] FAIL: VERIFY_REQUIRE_MSRV=1 set, but rustup toolchain 1.85.0 is not installed" >&2
  exit 1
else
  echo "[verify] SKIP: MSRV 1.85.0 toolchain not installed (set VERIFY_REQUIRE_MSRV=1 to enforce)"
fi

echo "[verify] clippy (default toolchain)"
run_cargo clippy --workspace --all-targets --locked ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"} -- -D warnings

echo "[verify] tests (default toolchain)"
run_cargo test --workspace --all-targets --locked ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"}

echo "[verify] 1,000-commit Monte-Carlo speedup proof"
run_cargo run --release --locked ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"} -- bench \
  --commits 1000 \
  --rates 0.05,0.0833,0.15,0.30,0.50 \
  --trials 500 \
  --seed 20261221 \
  --assert-speedup 3.2

echo "[verify] parallel --jobs 4 --scheduler adaptive benchmark smoke"
run_cargo run --release --locked ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"} -- bench \
  --commits 100 \
  --rates 0.0833,0.30 \
  --trials 50 \
  --seed 20261221 \
  --jobs 4 \
  --scheduler adaptive

echo "[verify] fixed-budget calibration ECE, false-ID, and multi-fault model-accuracy gate"
run_cargo run --release --locked ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"} -- calibrate \
  --commits 100 \
  --trials 200 \
  --seed 20261221 \
  --assert-max-ece 0.04 \
  --assert-max-false-id 0.03 \
  --assert-min-model-accuracy 0.85

echo "[verify] forbid .github/ workflows (local offline verification only)"
if [ -e "$ROOT/.github" ]; then
  echo "[verify] FAIL: .github/ directory is forbidden in this repository" >&2
  exit 1
fi

if command -v gitleaks >/dev/null 2>&1; then
  echo "[verify] gitleaks dir"
  gitleaks dir --redact --exit-code 1 --no-banner "$ROOT" </dev/null
  if git rev-parse --verify HEAD </dev/null >/dev/null 2>&1; then
    echo "[verify] gitleaks git"
    gitleaks git --redact --exit-code 1 --no-banner "$ROOT" </dev/null
  fi
fi

if command -v cargo-audit >/dev/null 2>&1; then
  echo "[verify] cargo audit"
  cargo-audit audit </dev/null
fi

echo "[verify] PASS"
