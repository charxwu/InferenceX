#!/usr/bin/env bash
set -euo pipefail

# Local test: agentic trace replay benchmark against a disaggregated vLLM
# server on MI355X (MiniMax-M3 MXFP4, 1P1D TP4).
#
# Drives the CI-style recipe
#   benchmarks/multi_node/agentic/minimaxm3_fp4_mi355x_vllm-disagg.sh
# by exporting the env vars that recipe's check_env_vars requires.
# The recipe cd's into amd_utils and calls submit.sh.
#
# Run from the MI355X SLURM login node (must have sbatch/squeue access).
#
# Prerequisites:
#   git submodule update --init utils/aiperf
#
# Usage:
#   MODEL_PATH=/it-share/charwu bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu CONC=8 DURATION=300 bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu CONC="1 2 4 8" bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu SLURM_REUSE_JOBID=8626 bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu DRY_RUN=1 bash local_test_minimaxm3_agentic.sh

# Repo root: the recipe cd's into "$GITHUB_WORKSPACE/benchmarks/multi_node/amd_utils".
export GITHUB_WORKSPACE="${GITHUB_WORKSPACE:-$(cd "$(dirname "$0")" && pwd)}"

# ── Cluster / SLURM ──
# If you are already inside an salloc/sbatch shell, reuse that allocation
# automatically (avoids a fresh sbatch and wrong-partition errors).
export SLURM_ACCOUNT="${SLURM_ACCOUNT:-${USER}}"
# Fresh sbatch only: set the partition your cluster actually has (sinfo).
# amd-tw-mi355 login nodes often use amd-aim, not compute.
export SLURM_PARTITION="${SLURM_PARTITION:-amd-aim}"
export TIME_LIMIT="${TIME_LIMIT:-08:00:00}"
# Reuse an existing allocation (skips sbatch) when set. Defaults to the
# current SLURM_JOB_ID when already inside salloc/sbatch.
export SLURM_REUSE_JOBID="${SLURM_REUSE_JOBID:-${SLURM_JOB_ID:-}}"

# ── Model (amd-master.yaml minimaxm3-fp4-mi355x-vllm-disagg-agentic) ──
# MODEL_PATH: host dir searched by job.slurm for models--amd--MiniMax-M3-MXFP4
# (user-specific; pass at runtime — not defaulted here).
if [[ -z "${MODEL_PATH:-}" ]]; then
    echo "Error: MODEL_PATH is required (parent dir of models--amd--MiniMax-M3-MXFP4)" >&2
    echo "Example: MODEL_PATH=/it-share/charwu bash $0" >&2
    exit 1
fi
export MODEL_PATH
export MODEL_NAME="${MODEL_NAME:-MiniMax-M3-MXFP4}"
export MODEL_PREFIX="${MODEL_PREFIX:-minimaxm3}"

# ── Container ──
export IMAGE="${IMAGE:-rocm/vllm-dev:vllm-0.23.1-rocm723-mi35x-mori-0625}"
# vllm-router dated nightlies are GC'd quickly on Docker Hub; override if pull fails.
export VLLM_ROUTER_IMAGE="${VLLM_ROUTER_IMAGE:-vllm/vllm-router:nightly}"

# ── Framework / precision ──
export FRAMEWORK="${FRAMEWORK:-vllm-disagg}"
export PRECISION="${PRECISION:-fp4}"
export DISAGG="${DISAGG:-true}"

# ── Identity / result naming ──
export RUNNER_NAME="${RUNNER_NAME:-${USER}-minimaxm3-fp4-agentic-test}"
export RESULT_FILENAME="${RESULT_FILENAME:-${RUNNER_NAME}}"

# ── Agentic params ──
export IS_AGENTIC=1
export DURATION="${DURATION:-1800}"
# MiniMax-M3 supports 1M-token context; cap replay inputs to the served window.
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-1000000}"
# CONC is space-delimited; the recipe converts it to the 'x'-delimited CONC_LIST.
# Default conc=1 smoke matches amd-master.yaml initial dev sweep entry.
CONC="${CONC:-1}"
export CONC_LIST="$CONC"
# Placeholder seq lens for agentic trace replay (trace drives the real shapes),
# but they must be non-empty: the recipe passes $ISL $OSL as positional args to
# submit.sh, so empty values shift every following arg (concurrency, EP/DP, TP).
export ISL="${ISL:-1024}"
export OSL="${OSL:-1024}"
export RANDOM_RANGE_RATIO="${RANDOM_RANGE_RATIO:-0.8}"

export SPEC_DECODING="${SPEC_DECODING:-none}"

# ── KV cache offloading ──
# vLLM disagg on AMD has no DRAM offload path yet; agentic recipe enforces none-only.
export KV_OFFLOADING="${KV_OFFLOADING:-none}"

# ── Server metrics (vLLM /metrics for aiperf server-side scrape) ──
export ENABLE_METRICS="${ENABLE_METRICS:-1}"

# ── Topology (amd-master.yaml minimaxm3-fp4-mi355x-vllm-disagg-agentic, 1P1D TP4) ──
# Required so process_agentic_result.py derives tp/ep/num_gpus from
# PREFILL_TP/DECODE_TP instead of falling back to the single-node TP env var.
export IS_MULTINODE="${IS_MULTINODE:-true}"
export PREFILL_NODES="${PREFILL_NODES:-1}"
export DECODE_NODES="${DECODE_NODES:-1}"
export PREFILL_NUM_WORKERS="${PREFILL_NUM_WORKERS:-1}"
export DECODE_NUM_WORKERS="${DECODE_NUM_WORKERS:-1}"
export PREFILL_TP="${PREFILL_TP:-4}"
export DECODE_TP="${DECODE_TP:-4}"
export PREFILL_EP="${PREFILL_EP:-1}"
export DECODE_EP="${DECODE_EP:-1}"
export PREFILL_DP_ATTN="${PREFILL_DP_ATTN:-false}"
export DECODE_DP_ATTN="${DECODE_DP_ATTN:-false}"

# Optional: pin specific compute nodes (comma-separated, must match PREFILL_NODES+DECODE_NODES).
# export NODE_LIST="mia1-p01-g10,mia1-p01-g13"

# RDMA tuning for mia1* MI355X nodes (mirrors launch_mi355x-amds.sh multinode defaults).
export IBDEVICES="${IBDEVICES:-rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7}"
export MORI_RDMA_TC="${MORI_RDMA_TC:-104}"

# Call the CI-style recipe directly.
bash "$GITHUB_WORKSPACE/benchmarks/multi_node/agentic/minimaxm3_fp4_mi355x_vllm-disagg.sh"
