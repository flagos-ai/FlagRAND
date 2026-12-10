#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-test}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"

has_complete_corex_runtime() {
    [[ -f /.dockerenv ]] || [[ -x /flagos/bin/python3 ]] || [[ "${FLAGRAND_ILUVATAR_HOST_DIRECT:-0}" == "1" ]]
}

run_in_runtime() {
    case "$MODE" in
        test)
            ./setup.sh iluvatar
            source scripts/ci/backend_env.sh iluvatar
            GPU_OUTPUT="$(bash tools/gpu_check_iluvatar.sh)"
            echo "$GPU_OUTPUT"
            AVAILABLE_GPUS="$(echo "$GPU_OUTPUT" | sed -n 's/^Available GPUs: //p')"
            export AVAILABLE_GPUS
            export PYTHON_BIN="$PWD/.venv/bin/python"
            bash scripts/ci/run_backend_ci.sh iluvatar
            ;;
        cpp)
            ENABLE_CPP=1 ./setup.sh iluvatar
            source scripts/ci/backend_env.sh iluvatar
            GPU_OUTPUT="$(bash tools/gpu_check_iluvatar.sh)"
            echo "$GPU_OUTPUT"
            AVAILABLE_GPUS="$(echo "$GPU_OUTPUT" | sed -n 's/^Available GPUs: //p')"
            if [[ -n "$AVAILABLE_GPUS" ]]; then
                FIRST_DEVICE="${AVAILABLE_GPUS%%,*}"
                export ILUVATAR_VISIBLE_DEVICES="$FIRST_DEVICE"
                export CUDA_VISIBLE_DEVICES="$FIRST_DEVICE"
                echo "Selected BI-V150 GPU $FIRST_DEVICE for C++ wrapper tests"
            fi
            .venv/bin/python cpp/tests/test_wrapper.py
            ;;
        *)
            echo "Unsupported mode for run_iluvatar_ci.sh: $MODE (expected test or cpp)" >&2
            return 2
            ;;
    esac
}

detect_corex_version() {
    local corex_root="${COREX_HOME:-${COREX_ROOT:-/usr/local/corex}}"
    if [[ -x "$corex_root/bin/clang++" ]]; then
        local ver
        ver="$("$corex_root/bin/clang++" --version 2>/dev/null | head -n1 | sed -nE 's/.*\(([0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?)[ )].*/\1/p')"
        if [[ -n "$ver" ]]; then
            echo "$ver"
            return 0
        fi
    fi
    if [[ -e "$corex_root" ]]; then
        local resolved ver
        resolved="$(readlink -f "$corex_root" 2>/dev/null || echo "$corex_root")"
        ver="$(basename "$resolved" | grep -oE '[0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?' | head -n1 || true)"
        if [[ -n "$ver" ]]; then
            echo "$ver"
            return 0
        fi
    fi
    if command -v ixsmi >/dev/null 2>&1; then
        local ver
        ver="$(ixsmi 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -n1 || true)"
        if [[ -n "$ver" ]]; then
            echo "$ver"
            return 0
        fi
    fi
    echo "5.0.1"
}

candidate_container_images() {
    if [[ -n "${FLAGRAND_ILUVATAR_IMAGE:-}" ]]; then
        echo "$FLAGRAND_ILUVATAR_IMAGE"
        return 0
    fi
    local version="$1"
    local local_images
    local_images="$("${DOCKER_CMD[@]}" images --format '{{.Repository}}:{{.Tag}}' 2>/dev/null | grep -E 'flagos-runtime-iluvatar' | grep -v '<none>' || true)"
    {
        case "$version" in
            5.0.*)
                echo "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex5.0.1:2.3.0"
                if [[ -n "$local_images" ]]; then
                    printf '%s\n' "$local_images"
                fi
                echo "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex4.5.0:2.3.0"
                echo "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex4.4.0:2.3.0"
                ;;
            4.5.0*)
                echo "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex4.5.0:2.3.0"
                if [[ -n "$local_images" ]]; then
                    printf '%s\n' "$local_images"
                fi
                echo "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex5.0.1:2.3.0"
                echo "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex4.4.0:2.3.0"
                ;;
            4.4.0*|4.3.*)
                echo "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex4.4.0:2.3.0"
                if [[ -n "$local_images" ]]; then
                    printf '%s\n' "$local_images"
                fi
                ;;
            *)
                echo "Unsupported host CoreX version for container dispatch: $version" >&2
                return 2
                ;;
        esac
    } | awk '!seen[$0]++'
}

probe_container_image() {
    local candidate="$1"
    "${DOCKER_CMD[@]}" run --rm --privileged --ipc=host --network=host \
        -v /dev:/dev \
        -v /lib/modules:/lib/modules \
        "${PROXY_ARGS[@]}" \
        "$candidate" \
        /flagos/bin/python3 -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
}

if has_complete_corex_runtime; then
    run_in_runtime
    exit $?
fi

echo "Host diagnostics on $(hostname):"
ls -ld /usr/local/corex* 2>/dev/null || true
ixsmi 2>/dev/null | head -n 12 || true

COREX_VER="$(detect_corex_version)"

if docker info >/dev/null 2>&1; then
    DOCKER_CMD=(docker)
elif sudo -n docker info >/dev/null 2>&1; then
    DOCKER_CMD=(sudo -n docker)
else
    echo "Neither docker nor passwordless sudo docker is available on $(hostname)." >&2
    exit 1
fi

echo "Local CoreX/FlagOS images on $(hostname):"
"${DOCKER_CMD[@]}" images --format '{{.Repository}}:{{.Tag}}' 2>/dev/null | grep -iE 'iluvatar|corex|flagos' | sed -n '1,20p' || true

HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

PROXY_ARGS=()
for var in http_proxy https_proxy no_proxy all_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY ALL_PROXY; do
    if [[ -n "${!var:-}" ]]; then
        PROXY_ARGS+=(-e "$var=${!var}")
    fi
done

IMAGE=""
while IFS= read -r candidate; do
    [[ -n "$candidate" ]] || continue
    echo "Probing CoreX runtime container $candidate (host CoreX=$COREX_VER)..."
    if probe_output="$(probe_container_image "$candidate" 2>&1)"; then
        echo "Container probe succeeded for $candidate: $(echo "$probe_output" | tail -n 1)"
        IMAGE="$candidate"
        break
    else
        echo "Container probe failed for $candidate:" >&2
        echo "$probe_output" | tail -n 12 >&2
    fi
done < <(candidate_container_images "$COREX_VER")

if [[ -z "$IMAGE" ]]; then
    echo "No compatible CoreX runtime container found on $(hostname) for host CoreX=$COREX_VER." >&2
    exit 1
fi

echo "Dispatching Iluvatar CI mode=$MODE in container $IMAGE (host CoreX=$COREX_VER)"

"${DOCKER_CMD[@]}" run --rm --privileged --ipc=host --shm-size=64g --network=host \
    -v /dev:/dev \
    -v /lib/modules:/lib/modules \
    -v "$PROJECT_DIR:/workspace" \
    -w /workspace \
    "${PROXY_ARGS[@]}" \
    -e HOST_UID="$HOST_UID" \
    -e HOST_GID="$HOST_GID" \
    -e UV_LINK_MODE=copy \
    -e MODE="$MODE" \
    -e FLAGRAND_PERF_PROFILE="${FLAGRAND_PERF_PROFILE:-smoke}" \
    -e FLAGRAND_TEST_OP="${FLAGRAND_TEST_OP:-}" \
    -e FLAGRAND_STAGES="${FLAGRAND_STAGES:-stable}" \
    -e FLAGRAND_RUN_ID="${FLAGRAND_RUN_ID:-}" \
    -e FLAGRAND_REQUIRE_TRITON36="${FLAGRAND_REQUIRE_TRITON36:-1}" \
    -e GITHUB_RUN_ID="${GITHUB_RUN_ID:-}" \
    -e GITHUB_RUN_ATTEMPT="${GITHUB_RUN_ATTEMPT:-1}" \
    "$IMAGE" \
    bash -lc '
        set -euo pipefail
        cleanup() {
            chown -R "$HOST_UID:$HOST_GID" /workspace 2>/dev/null || true
        }
        trap cleanup EXIT
        git config --global --add safe.directory /workspace 2>/dev/null || true
        bash scripts/ci/run_iluvatar_ci.sh "$MODE"
    '
