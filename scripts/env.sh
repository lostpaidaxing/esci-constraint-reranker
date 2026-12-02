#!/usr/bin/env bash
# Source this file AFTER copying the project to an explicit mounted data volume.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export PYTHONPYCACHEPREFIX="$PROJECT_ROOT/.cache/pycache"
export TMPDIR="$PROJECT_ROOT/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$PYTHONPYCACHEPREFIX"
cd "$PROJECT_ROOT"
