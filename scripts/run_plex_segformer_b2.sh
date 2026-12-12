#!/bin/bash
# Every PLEX video (macular + ONH) with the SegFormer-B2 models.
#  1. Segmentation + registration, one shard per GPU -> SegRegPlexAll-SegFormerB2
#  2. SiNC fold, cycles, deltaY, deltaA, QC, GPU 0   -> FullPipeline-SINC-PlexAll-SegFormerB2
# Finished videos are skipped: to resume, run the same command again.
#
#   scripts/run_plex_segformer_b2.sh --dry-run
#   nohup scripts/run_plex_segformer_b2.sh > run_plex_segformer_b2.out 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

SEG=version-4.0.0
REG=reg_segformer_mit_b2_bmlines
export OCULARRIGIDITY_OUTPUT_ROOT=${OCULARRIGIDITY_OUTPUT_ROOT:-/media/clement/HD/Santiago/OcularRigidity}
SEGREG=$OCULARRIGIDITY_OUTPUT_ROOT/SegRegPlexAll-SegFormerB2
export OCULARRIGIDITY_RUN=FullPipeline-SINC-PlexAll-SegFormerB2
export OCULARRIGIDITY_MASKS=$SEGREG/masks
export OCULARRIGIDITY_REGISTERED_CACHE=$SEGREG
unset OCULARRIGIDITY_CARDIAC

python - "$SEG" "$REG" <<'PY'
import sys
from ocularrigidity.consts import REGISTRATOR_REVISION, SEGMENTATION_REVISION
found = [SEGMENTATION_REVISION, REGISTRATOR_REVISION]
if found != sys.argv[1:]:
    sys.exit(f"consts.py pins {found}, this run expects {sys.argv[1:]}")
PY

# A CUDA error kills the process: start it again, it resumes where it stopped.
retry() {
    local n
    for n in 1 2 3 4 5; do
        "$@" && return 0
        echo "attempt $n failed: $*" >&2
        sleep 30
    done
    return 1
}

trap 'trap - INT TERM; kill 0' INT TERM

pids=()
for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$g retry python -m ocularrigidity.scripts.segmentation.segment_and_register \
        --videos plex --out "$SEGREG" --num-shards 2 --shard $g "$@" &
    pids+=($!)
done
ok=1
for p in "${pids[@]}"; do wait "$p" || ok=0; done
if [ $ok = 0 ]; then
    echo "segmentation + registration did not finish, stopping before the fold" >&2
    exit 1
fi

CUDA_VISIBLE_DEVICES=0 retry python -m ocularrigidity.scripts.run_cohort \
    --videos plex --reuse-segreg "$@"
