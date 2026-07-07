#!/bin/bash
# Multi-node agentic trace-replay runner (dual-engine).
#
# ENGINE=sglang-disagg (default): SGLang PD-disaggregated server
# ENGINE=vllm-disagg:             vLLM PD-disaggregated server
#
# Invoked by the engine server script (server_sglang.sh / server_vllm.sh) on the
# router/proxy node once all prefill/decode workers are healthy, when IS_AGENTIC=1.
# For each concurrency it drives an agentic trace replay via the shared agentic
# helpers in benchmark_lib.sh (resolve_trace_source / install_agentic_deps /
# build_replay_cmd / run_agentic_replay_and_write_outputs) and writes a per-conc
# result JSON that the CI pipeline collects.
#
# Usage: bash trace_replay.sh <model_path> <model_name> <concurrency_list> <log_path>

ENGINE="${ENGINE:-sglang-disagg}"

model_path=$1
model_name=$2
concurrency_list=${3:-"1"}
MODEL_PATH="${MODEL_PATH:-${model_path}/${model_name}}"
# vllm-disagg addresses the model by --served-model-name MODEL_NAME; sglang
# defaults to the on-disk MODEL_PATH.
if [[ "$ENGINE" == "vllm-disagg" ]]; then
    MODEL="${MODEL_NAME:-${MODEL_PATH}}"
else
    MODEL="${MODEL_PATH}"
fi
log_path=${4:-/run_logs}

# Split the x-delimited concurrency batch (e.g. "8x16x32") into an array. Falls
# back to 1 so the loop always runs at least once.
IFS='x' read -r -a chosen_concurrencies <<< "${concurrency_list}"

ROUTER_PORT="${ROUTER_PORT:-30000}"

export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false

RESULT_DIR="${RESULT_DIR:-${log_path}/agentic}"
mkdir -p "$RESULT_DIR"

source "$(dirname "$0")/../../benchmark_lib.sh"

PORT="${ROUTER_PORT}"
MODEL="${MODEL:-${BENCH_MODEL}}"
DURATION="${DURATION:-1800}"
export MODEL DURATION MAX_MODEL_LEN PORT
# Base name for the per-conc agg JSON written by process_agentic_result.py. The
# workflow guard / upload steps expect a "${RESULT_FILENAME}_conc<N>.json" file
# per concurrency, so each concurrency below is always suffixed with _conc<N>
# (matching agentic_srt.sh on the gb200 path).
RESULT_FILENAME_BASE="${RESULT_FILENAME:-agentic_bench}"

resolve_trace_source
install_agentic_deps

ANY_FAILED=0
for max_concurrency in "${chosen_concurrencies[@]}"; do

    echo "=========================================="
    echo "Agentic trace replay: conc=$max_concurrency"
    echo "=========================================="

    # Mirror agentic_srt.sh (the srtctl/gb200 path): every concurrency writes
    # its artifacts into a conc_<N>/ subdir of RESULT_DIR. The CI matrix explodes
    # agentic runs to one concurrency per job, but benchmark-multinode-tmpl.yml
    # still expects the per-conc nesting (LOGS/agentic/conc_*/...) and the
    # _conc<N> result-file suffix, so we always nest to keep the layout identical
    # across runners and avoid overwriting earlier runs in local multi-conc sweeps.
    CONC_RESULT_DIR="$RESULT_DIR/conc_${max_concurrency}"
    mkdir -p "$CONC_RESULT_DIR"

    CONC="$max_concurrency"
    USERS="$max_concurrency"
    export CONC USERS
    build_replay_cmd "$CONC_RESULT_DIR"

    # Per-conc result name consumed by write_agentic_result_json /
    # process_agentic_result.py. Always suffix with _conc<N> so the file matches
    # the workflow guard's "${RESULT_FILENAME}_conc*.json" glob (and the agg /
    # checkpoint upload steps) for both single-conc CI runs and multi-conc sweeps.
    export RESULT_FILENAME="${RESULT_FILENAME_BASE}_conc${max_concurrency}"
    if ! run_agentic_replay_and_write_outputs "$CONC_RESULT_DIR"; then
        echo "WARNING: agentic trace replay for conc=$max_concurrency failed (replay or validation) after writing available results" >&2
        ANY_FAILED=1
    fi

    echo "-----------------------------------------"

done

export RESULT_FILENAME="$RESULT_FILENAME_BASE"

if [ "$ANY_FAILED" -ne 0 ]; then
    echo "WARNING: at least one conc had a non-zero exit; per-conc result files were still written when possible." >&2
fi
