#!/usr/bin/env bash
set -euo pipefail

# Local test: agentic trace replay against disaggregated vLLM on MI355X
# (MiniMax-M3 MXFP4). Drives benchmarks/multi_node/agentic/
# minimaxm3_fp4_mi355x_vllm-disagg.sh with env vars matching
# configs/amd-master.yaml minimaxm3-fp4-mi355x-vllm-disagg-agentic.
#
# 1P1D TP8 only (tep / dep8 / dep8-dp). Requires a 2-node SLURM allocation.
#
# Prerequisites:
#   git submodule update --init utils/aiperf
#
# Usage:
#   MODEL_PATH=/it-share/charwu bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu TOPOLOGY=dep8 bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu TOPOLOGY=all bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu TOPOLOGY=all SMOKE=1 bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu TOPOLOGY=tep CONC=8 bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu SLURM_REUSE_JOBID=12103 TOPOLOGY=all bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu DRY_RUN=1 TOPOLOGY=all bash local_test_minimaxm3_agentic.sh
#   bash local_test_minimaxm3_agentic.sh LIST_TOPOLOGIES=1

export GITHUB_WORKSPACE="${GITHUB_WORKSPACE:-$(cd "$(dirname "$0")" && pwd)}"
RECIPE="$GITHUB_WORKSPACE/benchmarks/multi_node/agentic/minimaxm3_fp4_mi355x_vllm-disagg.sh"

# 1P1D TP8 topologies (matches amd-master.yaml search-space).
ALL_TOPOLOGIES=(
    tep
    dep8
    dep8-dp
)

# Shared conc sweep (conc 8–64 step 8).
DEFAULT_CONC_LIST="8 16 24 32 40 48 56 64"

usage() {
    cat <<EOF
1P1D TP8 topology presets (TOPOLOGY=..., 2 nodes):

  tep          TEP               conc ${DEFAULT_CONC_LIST}
  dep8         DEP8              conc ${DEFAULT_CONC_LIST}
  dep8-dp      DEP8+DP           conc ${DEFAULT_CONC_LIST}
  all          run all three above in sequence

Legacy aliases: tep-dense→tep, dep8-dense→dep8

Modifiers:
  SMOKE=1       one conc per topology (conc=8)
  CONC="..."    override conc list (space-separated)
  DRY_RUN=1     print config only, do not submit
  LIST_TOPOLOGIES=1   print topology list and exit
EOF
}

if [[ "${LIST_TOPOLOGIES:-0}" == "1" ]]; then
    usage
    exit 0
fi

# ── Cluster / SLURM ──
export SLURM_ACCOUNT="${SLURM_ACCOUNT:-${USER:-local}}"
export SLURM_PARTITION="${SLURM_PARTITION:-amd-aim}"
export TIME_LIMIT="${TIME_LIMIT:-08:00:00}"
export SLURM_REUSE_JOBID="${SLURM_REUSE_JOBID:-${SLURM_JOB_ID:-}}"

# ── Model ──
if [[ -z "${MODEL_PATH:-}" ]]; then
    echo "Error: MODEL_PATH is required (parent dir of models--amd--MiniMax-M3-MXFP4)" >&2
    echo "Example: MODEL_PATH=/it-share/charwu TOPOLOGY=all bash $0" >&2
    usage >&2
    exit 1
fi
export MODEL_PATH
export MODEL_NAME="${MODEL_NAME:-MiniMax-M3-MXFP4}"
export MODEL_PREFIX="${MODEL_PREFIX:-minimaxm3}"

# ── Container ──
export IMAGE="${IMAGE:-rocm/vllm-dev:vllm-0.23.1-rocm723-mi35x-mori-0625}"
export VLLM_ROUTER_IMAGE="${VLLM_ROUTER_IMAGE:-vllm/vllm-router:nightly}"

# ── Framework / precision ──
export FRAMEWORK="${FRAMEWORK:-vllm-disagg}"
export PRECISION="${PRECISION:-fp4}"
export DISAGG="${DISAGG:-true}"

# ── Identity ──
export RUNNER_NAME="${RUNNER_NAME:-${USER:-local}-minimaxm3-fp4-agentic-test}"

# ── Agentic params ──
export IS_AGENTIC=1
export DURATION="${DURATION:-1800}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-1000000}"
export ISL="${ISL:-1024}"
export OSL="${OSL:-1024}"
export RANDOM_RANGE_RATIO="${RANDOM_RANGE_RATIO:-0.8}"
export SPEC_DECODING="${SPEC_DECODING:-none}"
export KV_OFFLOADING="${KV_OFFLOADING:-none}"
export ENABLE_METRICS="${ENABLE_METRICS:-1}"

# ── Multinode base (1P1D TP8) ──
export IS_MULTINODE="${IS_MULTINODE:-true}"
export PREFILL_NODES=1
export DECODE_NODES=1
export PREFILL_NUM_WORKERS=1
export DECODE_NUM_WORKERS=1
export PREFILL_TP="${PREFILL_TP:-8}"
export DECODE_TP="${DECODE_TP:-8}"
export IBDEVICES="${IBDEVICES:-rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7}"
export MORI_RDMA_TC="${MORI_RDMA_TC:-104}"

normalize_topology() {
    case "$1" in
        tep|tep-dense) echo "tep" ;;
        dep8|dep8-dense) echo "dep8" ;;
        dep8-dp) echo "dep8-dp" ;;
        all) echo "all" ;;
        *)
            echo "Error: unknown TOPOLOGY='$1' (1P1D only: tep, dep8, dep8-dp, all)" >&2
            usage >&2
            exit 1
            ;;
    esac
}

apply_topology() {
    local topo="$1"
    TOPO_CONC="$DEFAULT_CONC_LIST"

    case "$topo" in
        tep)
            export PREFILL_EP=1 DECODE_EP=1
            export PREFILL_DP_ATTN=false DECODE_DP_ATTN=false
            ;;
        dep8)
            export PREFILL_EP=8 DECODE_EP=8
            export PREFILL_DP_ATTN=false DECODE_DP_ATTN=false
            ;;
        dep8-dp)
            export PREFILL_EP=8 DECODE_EP=8
            export PREFILL_DP_ATTN=true DECODE_DP_ATTN=true
            ;;
    esac
}

resolve_conc() {
    if [[ -n "${CONC:-}" ]]; then
        echo "$CONC"
        return
    fi
    if [[ "${SMOKE:-0}" == "1" ]]; then
        echo "8"
        return
    fi
    echo "$TOPO_CONC"
}

run_topology() {
    local topo="$1"
    apply_topology "$topo"
    local conc
    conc=$(resolve_conc)
    export CONC_LIST="$conc"
    export RESULT_FILENAME="${RESULT_FILENAME_BASE:-$RUNNER_NAME}-${topo}"

    echo "══════════════════════════════════════════════════════════════"
    echo "TOPOLOGY=$topo  layout=1P1D TP8  nodes=2  conc=[$conc]"
    echo "  PREFILL: ${PREFILL_NUM_WORKERS}xTP${PREFILL_TP} EP${PREFILL_EP} dp=${PREFILL_DP_ATTN}"
    echo "  DECODE:  ${DECODE_NUM_WORKERS}xTP${DECODE_TP} EP${DECODE_EP} dp=${DECODE_DP_ATTN}"
    echo "  RESULT_FILENAME=$RESULT_FILENAME"
    if [[ -n "${SLURM_REUSE_JOBID:-}" ]]; then
        echo "  SLURM_REUSE_JOBID=$SLURM_REUSE_JOBID (needs >=2 nodes in allocation)"
    fi
    echo "══════════════════════════════════════════════════════════════"

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "[DRY_RUN] skip submit"
        return 0
    fi

    bash "$RECIPE"
}

TOPOLOGY="$(normalize_topology "${TOPOLOGY:-tep}")"

if [[ "$TOPOLOGY" == "all" ]]; then
    echo "Running all ${#ALL_TOPOLOGIES[@]} 1P1D TP8 topologies"
    if [[ "${SMOKE:-0}" != "1" && -z "${CONC:-}" ]]; then
        echo "Note: 3 topologies × 8 conc × ${DURATION}s each — plan ~12+ hours. Use SMOKE=1 or DURATION=600 to shorten." >&2
    fi
    for topo in "${ALL_TOPOLOGIES[@]}"; do
        run_topology "$topo"
        echo ""
    done
else
    run_topology "$TOPOLOGY"
fi
