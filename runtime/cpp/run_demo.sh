#!/bin/sh
set -e
cd "$(dirname "$0")"
REPO_ROOT="$(cd ../../../../.. && pwd)"
[ -f "$REPO_ROOT/tools/lib/prebuild_engine.sh" ] && . "$REPO_ROOT/tools/lib/prebuild_engine.sh" ||   { [ -f "$REPO_ROOT/utils/tools/lib/prebuild_engine.sh" ] && . "$REPO_ROOT/utils/tools/lib/prebuild_engine.sh"; }

DEVICE=""
ENGINE="${BST_BSNN_TARGET_ENGINE:-auto}"
while [ "$#" -gt 0 ]; do
    case "$1" in
        -A1000) DEVICE="A1000"; shift ;;
        -C1200) DEVICE="C1200"; shift ;;
        --engine) ENGINE="$2"; shift 2 ;;
        *) shift ;;
    esac
done
if [ -z "$DEVICE" ]; then
    case "$(uname -a 2>/dev/null | tr '[:upper:]' '[:lower:]')" in
        *a1000*) DEVICE="A1000" ;;
        *) DEVICE="C1200" ;;
    esac
fi
PLATFORM=$(echo "$DEVICE" | tr '[:upper:]' '[:lower:]')
MODEL_DIR="../../model/${PLATFORM}/rtdetr_r18vd-${PLATFORM}"
echo "============== Running RT-DETR-R18 ($DEVICE) =============="
./prebuild/app/rtdetr-infer -i ../../test_data/000000000139.jpg -m "$MODEL_DIR" -e "$ENGINE"
