#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pastis=/mnt/ssd1tb/pastis
workspace="${LORA_WORKSPACE:-$HOME/Área de trabalho/tcc/algoritmos}"
mode="${1:-}"
case "$mode" in
  prepare|tests|verify) gpu=() ;;
  smoke|run) gpu=(--gpus all) ;;
  *) echo "Uso: bash $0 {prepare|tests|verify|smoke|run}" >&2; exit 2 ;;
esac
mkdir -p "$here/logs"
exec 9>"$here/controller.lock"
flock -n 9
if [[ "$mode" == smoke || "$mode" == run ]]; then
  parent="$(dirname "$here")"
  exec 8<"$parent/segrefiner_cross_validation_80_20_20261124/controller.lock"
  if ! flock -sn 8; then
    echo 'Aguardando o SegRefiner de parcelas liberar a GPU.'
    flock -s 8
  fi
fi
stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
docker run --rm --pull=never --network none --shm-size=2g "${gpu[@]}" \
  --user "$(id -u):$(id -g)" --env HOME=/tmp --env PYTHONUNBUFFERED=1 \
  --env PYTHONPATH="/campaign/code:/workspace/pastis-refinement/.samrefiner-deps:/workspace/pastis-refinement/.promptmoe-deps" \
  --mount "type=bind,src=$workspace,dst=/workspace,readonly" \
  --mount "type=bind,src=$pastis,dst=$pastis,readonly" \
  --mount "type=bind,src=$here,dst=/campaign" \
  --workdir /campaign/code --entrypoint /opt/venv/bin/python pytorch-tensorflow-gpu:latest \
  -B run_campaign.py "$mode" 2>&1 | tee "$here/logs/$mode-$stamp.log"
