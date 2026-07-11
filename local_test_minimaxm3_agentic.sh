#!/usr/bin/env bash
set -euo pipefail

# Local test: agentic trace replay against disaggregated vLLM on MI355X
# (MiniMax-M3 MXFP4). Drives benchmarks/multi_node/agentic/
# minimaxm3_fp4_mi355x_vllm-disagg.sh with env vars matching
# configs/amd-master.yaml minimaxm3-fp4-mi355x-vllm-disagg-agentic.
#
# Run from the MI355X SLURM login node (or inside an salloc with enough nodes).
#
# Prerequisites:
#   git submodule update --init utils/aiperf
#
# Usage:
#   MODEL_PATH=/it-share/charwu bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu TOPOLOGY=dep8 bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu TOPOLOGY=all bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu TOPOLOGY=all SMOKE=1 bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu TOPOLOGY=tep-dense CONC=8 bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu SLURM_REUSE_JOBID=12103 TOPOLOGY=tep-dense bash local_test_minimaxm3_agentic.sh
#   MODEL_PATH=/it-share/charwu DRY_RUN=1 TOPOLOGY=all bash local_test_minimaxm3_agentic.sh
#   bash local_test_minimaxm3_agentic.sh LIST_TOPOLOGIES=1

export GITHUB_WORKSPACE="${GITHUB_WORKSPACE:-$(cd "$(dirname "$0")" && pwd)}"
RECIPE="$GITHUB_WORKSPACE/benchmarks/multi_node/agentic/minimaxm3_fp4_mi355x_vllm-disagg.sh"

# Topology names mirror amd-master.yaml search-space rows (in order).
ALL_TOPOLOGIES=(
    tep-dense
    dep8-dense
    tep
    dep8
    dep8-dp
    2p-tep
    2p-dep8
    2p-dep8-dp
)

usage() {
    cat <<'EOF'
Topology presets (TOPOLOGY=...), aligned with amd-master.yaml search-space:

  tep-dense    1P1D TP8 TEP      conc 1–16 dense
  dep8-dense   1P1D TP8 DEP8     conc 1–16 dense (paired with tep-dense)
  tep          1P1D TP8 TEP      conc 1–32
  dep8         1P1D TP8 DEP8     conc 2–32
  dep8-dp      1P1D TP8 DEP8+DP  conc 16–80
  2p-tep       2P1D TP8 TEP      conc 128/256/512 (needs 3 nodes)
  2p-dep8      2P1D TP8 DEP8     conc 128/256/512 (needs 3 nodes)
  2p-dep8-dp   2P1D TP8 DEP8+DP  conc 128/256/512 (needs 3 nodes)

  all          run every preset above in sequence

Modifiers:
  SMOKE=1       one conc per topology (1 for 1P1D, 128 for 2P1D)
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

# ── Multinode base (TP8 minimum) ──
export IS_MULTINODE="${IS_MULTINODE:-true}"
export PREFILL_TP="${PREFILL_TP:-8}"
export DECODE_TP="${DECODE_TP:-8}"
export IBDEVICES="${IBDEVICES:-rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7}"
export MORI_RDMA_TC="${MORI_RDMA_TC:-104}"

apply_topology() {
    local topo="$1"
    case "$topo" in
        tep-dense)
            export PREFILL_NODES=1 DECODE_NODES=1
            export PREFILL_NUM_WORKERS=1 DECODE_NUM_WORKERS=1
            export PREFILL_EP=1 DECODE_EP=1
            export PREFILL_DP_ATTN=false DECODE_DP_ATTN=false
            TOPO_CONC="1 2 3 4 5 6 7 8 9 10 12 14 16"
            TOPO_NODES=2
            ;;
        dep8-dense)
            export PREFILL_NODES=1 DECODE_NODES=1
            export PREFILL_NUM_WORKERS=1 DECODE_NUM_WORKERS=1
            export PREFILL_EP=8 DECODE_EP=8
            export PREFILL_DP_ATTN=false DECODE_DP_ATTN=false
            TOPO_CONC="1 2 3 4 5 6 7 8 9 10 12 14 16"
            TOPO_NODES=2
            ;;
        tep)
            export PREFILL_NODES=1 DECODE_NODES=1
            export PREFILL_NUM_WORKERS=1 DECODE_NUM_WORKERS=1
            export PREFILL_EP=1 DECODE_EP=1
            export PREFILL_DP_ATTN=false DECODE_DP_ATTN=false
            TOPO_CONC="1 2 4 8 10 12 14 16 18 20 22 24 26 28 32"
            TOPO_NODES=2
            ;;
        dep8)
            export PREFILL_NODES=1 DECODE_NODES=1
            export PREFILL_NUM_WORKERS=1 DECODE_NUM_WORKERS=1
            export PREFILL_EP=8 DECODE_EP=8
            export PREFILL_DP_ATTN=false DECODE_DP_ATTN=false
            TOPO_CONC="2 4 8 10 12 14 16 18 20 22 24 26 28 32"
            TOPO_NODES=2
            ;;
        dep8-dp)
            export PREFILL_NODES=1 DECODE_NODES=1
            export PREFILL_NUM_WORKERS=1 DECODE_NUM_WORKERS=1
            export PREFILL_EP=8 DECODE_EP=8
            export PREFILL_DP_ATTN=true DECODE_DP_ATTN=true
            TOPO_CONC="16 24 28 32 36 40 44 48 52 56 60 64 72 80"
            TOPO_NODES=2
            ;;
        2p-tep)
            export PREFILL_NODES=2 DECODE_NODES=1
            export PREFILL_NUM_WORKERS=2 DECODE_NUM_WORKERS=1
            export PREFILL_EP=1 DECODE_EP=1
            export PREFILL_DP_ATTN=false DECODE_DP_ATTN=false
            TOPO_CONC="128 256 512"
            TOPO_NODES=3
            ;;
        2p-dep8)
            export PREFILL_NODES=2 DECODE_NODES=1
            export PREFILL_NUM_WORKERS=2 DECODE_NUM_WORKERS=1
            export PREFILL_EP=8 DECODE_EP=8
            export PREFILL_DP_ATTN=false DECODE_DP_ATTN=false
            TOPO_CONC="128 256 512"
            TOPO_NODES=3
            ;;
        2p-dep8-dp)
            export PREFILL_NODES=2 DECODE_NODES=1
            export PREFILL_NUM_WORKERS=2 DECODE_NUM_WORKERS=1
            export PREFILL_EP=8 DECODE_EP=8
            export PREFILL_DP_ATTN=true DECODE_DP_ATTN=true
            TOPO_CONC="128 256 512"
            TOPO_NODES=3
            ;;
        *)
            echo "Error: unknown TOPOLOGY='$topo'" >&2
            usage >&2
            exit 1
            ;;
    esac
}

resolve_conc() {
    local topo="$1"
    if [[ -n "${CONC:-}" ]]; then
        echo "$CONC"
        return
    fi
    if [[ "${SMOKE:-0}" == "1" ]]; then
        case "$topo" in
            2p-*) echo "128" ;;
            dep8) echo "2" ;;
            dep8-dp) echo "16" ;;
            *) echo "1" ;;
        esac
        return
    fi
    echo "$TOPO_CONC"
}

run_topology() {
    local topo="$1"
    apply_topology "$topo"
    local conc
    conc=$(resolve_conc "$topo")
    export CONC_LIST="$conc"
    export RESULT_FILENAME="${RESULT_FILENAME_BASE:-$RUNNER_NAME}-${topo}"

    echo "══════════════════════════════════════════════════════════════"
    echo "TOPOLOGY=$topo  nodes=${TOPO_NODES}  conc=[$conc]"
    echo "  PREFILL: ${PREFILL_NUM_WORKERS}xTP${PREFILL_TP} EP${PREFILL_EP} dp=${PREFILL_DP_ATTN}"
    echo "  DECODE:  ${DECODE_NUM_WORKERS}xTP${DECODE_TP} EP${DECODE_EP} dp=${DECODE_DP_ATTN}"
    echo "  RESULT_FILENAME=$RESULT_FILENAME"
    if [[ -n "${SLURM_REUSE_JOBID:-}" ]]; then
        echo "  SLURM_REUSE_JOBID=$SLURM_REUSE_JOBID (needs >=${TOPO_NODES} nodes in allocation)"
    fi
    echo "══════════════════════════════════════════════════════════════"

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "[DRY_RUN] skip submit"
        return 0
    fi

    bash "$RECIPE"
}

TOPOLOGY="${TOPOLOGY:-tep-dense}"

if [[ "$TOPOLOGY" == "all" ]]; then
    echo "Running all ${#ALL_TOPOLOGIES[@]} topologies from amd-master.yaml search-space"
    if [[ "${SMOKE:-0}" != "1" && -z "${CONC:-}" ]]; then
        echo "Note: full conc sweeps — this will take a long time. Use SMOKE=1 for one conc per topology." >&2
    fi
    for topo in "${ALL_TOPOLOGIES[@]}"; do
        run_topology "$topo"
        echo ""
    done
else
    run_topology "$TOPOLOGY"
fi
