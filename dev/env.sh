#!/bin/bash
# env.sh — single-machine environment for the public reproduction.
#
#   bash -c 'source dev/env.sh; echo $FSDRIVE_ADAPTER'
#
# WHY THIS FILE EXISTS
#   Every artefact used to have a different absolute path depending on which
#   box you were on, and three launch scripts disagreed about HF_HOME. That is
#   what "works on my box" bugs are made of. This file is the single place
#   where a path is defined; every script sources it and hard-codes nothing.
#
#   Override anything with an environment variable, e.g.
#     FSDRIVE_NUSCENES_ROOT=/data/nuScenes bash dev/train_full_sft_a100.sh 5
#
#   The private project has a machine-adaptive version of this file (it
#   distinguishes a dev box from a GPU box); the public one assumes a single
#   machine and deliberately contains no internal hostnames or addresses.

# ------------------------------------------------------------------ paths ---
if [ -z "${FSDRIVE_ROOT:-}" ]; then
  FSDRIVE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
export FSDRIVE_ROOT
export FSDRIVE_MACHINE="${FSDRIVE_MACHINE:-local}"

export FSDRIVE_DATA="$FSDRIVE_ROOT/data"
export FSDRIVE_RESULTS="$FSDRIVE_ROOT/results"
export FSDRIVE_LOGS="$FSDRIVE_ROOT/logs"

# LoRA adapter produced by dev/train_full_sft_a100.sh
export FSDRIVE_ADAPTER="${FSDRIVE_ADAPTER:-$FSDRIVE_ROOT/models/adapter_fulldata}"
export FSDRIVE_TRAIN_JSON="${FSDRIVE_TRAIN_JSON:-$FSDRIVE_ROOT/LLaMA-Factory/data/train_cot_motion.json}"

# Python interpreters. Override if your venvs live elsewhere.
export FSDRIVE_PY="${FSDRIVE_PY:-python3}"
export FSDRIVE_PY_NUSCENES="${FSDRIVE_PY_NUSCENES:-python3}"
export FSDRIVE_PY_MPL="${FSDRIVE_PY_MPL:-python3}"

# nuScenes root (trainval). Point this at your copy of the dataset.
export FSDRIVE_NUSCENES_ROOT="${FSDRIVE_NUSCENES_ROOT:-/data/nuscenes/nuScenes}"

# HuggingFace cache (base model + any local snapshot)
export HF_HOME="${HF_HOME:-$FSDRIVE_ROOT/hf_cache}"

# Val data: the enriched file (with system + conversations) is what inference needs.
export FSDRIVE_VAL_ENRICHED="${FSDRIVE_VAL_ENRICHED:-$FSDRIVE_DATA/val_cot_motion_enriched.json}"
export FSDRIVE_VAL_SINGLE="${FSDRIVE_VAL_SINGLE:-$FSDRIVE_DATA/val_cot_motion_single.json}"

# Base model: the repo id, NOT an absolute path. With HF_HUB_OFFLINE=1 it
# resolves to the local snapshot, so one config works on every machine.
export FSDRIVE_BASE_MODEL="${FSDRIVE_BASE_MODEL:-Qwen/Qwen2-VL-2B-Instruct}"

# ------------------------------------------------------------- offline env ---
# Set HF_HUB_OFFLINE=0 if you want to download the base model from the Hub.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-$HF_HUB_OFFLINE}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# -------------------------------------------------------- provenance stamp ---
# The code that produced a given number should be identifiable. Inside a git
# checkout we use the commit; outside it we fall back to "local".
if [ -f "$FSDRIVE_ROOT/.git_rev" ]; then
  FSDRIVE_CODE_STAMP="$(grep '^commit=' "$FSDRIVE_ROOT/.git_rev" | cut -d= -f2)"
elif git -C "$FSDRIVE_ROOT" rev-parse --short HEAD >/dev/null 2>&1; then
  FSDRIVE_CODE_STAMP="$(git -C "$FSDRIVE_ROOT" rev-parse --short HEAD)"
else
  FSDRIVE_CODE_STAMP="local"
fi
export FSDRIVE_CODE_STAMP

# --------------------------------------------------------------- path audit --
# Warn (not fail) when a path this machine is expected to have is missing.
# Print only when asked, to keep command output clean.
fsdrive_check_paths() {
  local missing=0
  for p in "$FSDRIVE_VAL_ENRICHED" "$FSDRIVE_ADAPTER"; do
    if [ ! -e "$p" ]; then
      echo "  MISSING: $p" >&2
      missing=1
    fi
  done
  return $missing
}

if [ "${FSDRIVE_DEBUG:-0}" = "1" ]; then
  echo "FSDRIVE_MACHINE=$FSDRIVE_MACHINE  root=$FSDRIVE_ROOT  stamp=$FSDRIVE_CODE_STAMP"
  echo "  adapter   : $FSDRIVE_ADAPTER"
  echo "  val       : $FSDRIVE_VAL_ENRICHED"
  echo "  results   : $FSDRIVE_RESULTS"
  echo "  HF_HOME   : $HF_HOME"
  echo "  python    : $FSDRIVE_PY"
fi
