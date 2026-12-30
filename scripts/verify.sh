#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Local developer-managed binaries in `.toolchain/bin` (if installed) take precedence;
# verify their SHA-256 digests when `.toolchain/checksums.sha256` is present.
if [ -f "$ROOT/.toolchain/checksums.sha256" ]; then
  echo "[verify] toolchain binary checksums"
  (cd "$ROOT/.toolchain" && sha256sum -c checksums.sha256)
fi
export PATH="$ROOT/.toolchain/bin:$HOME/.cargo/bin:$PATH"

echo "[verify] rustfmt"
cargo fmt --check

if command -v rustup >/dev/null 2>&1 && rustup toolchain list | grep -q '^1\.85\.0'; then
  echo "[verify] clippy (MSRV 1.85.0)"
  cargo +1.85.0 clippy --workspace --all-targets --locked -- -D warnings
  echo "[verify] tests (MSRV 1.85.0)"
  cargo +1.85.0 test --workspace --all-targets --locked
elif [ "${VERIFY_REQUIRE_MSRV:-0}" = "1" ]; then
  echo "[verify] FAIL: VERIFY_REQUIRE_MSRV=1 set, but rustup toolchain 1.85.0 is not installed" >&2
  exit 1
else
  echo "[verify] SKIP: MSRV 1.85.0 toolchain not installed (set VERIFY_REQUIRE_MSRV=1 to enforce)"
fi

echo "[verify] clippy (default toolchain)"
cargo clippy --workspace --all-targets --locked -- -D warnings

echo "[verify] tests"
cargo test --workspace --all-targets --locked

echo "[verify] 1,000-commit Monte-Carlo speedup proof"
cargo run --release --locked -- bench \
  --commits 1000 \
  --rates 0.05,0.0833,0.15,0.30,0.50 \
  --trials 500 \
  --seed 20261221 \
  --assert-speedup 3.2

echo "[verify] forbid .github/ workflows (local offline verification only)"
if [ -e "$ROOT/.github" ]; then
  echo "[verify] FAIL: .github/ directory is forbidden in this repository" >&2
  exit 1
fi

if command -v gitleaks >/dev/null 2>&1; then
  echo "[verify] gitleaks dir"
  gitleaks dir --redact --exit-code 1 --no-banner "$ROOT"
  if git rev-parse --verify HEAD >/dev/null 2>&1; then
    echo "[verify] gitleaks git"
    gitleaks git --redact --exit-code 1 --no-banner "$ROOT"
  fi
fi

if command -v cargo-audit >/dev/null 2>&1; then
  echo "[verify] cargo audit"
  cargo-audit audit
fi

echo "[verify] PASS"
