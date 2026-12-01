#!/usr/bin/env bash
# Prepara o layout esperado pelas campanhas do TCC.
# Uso: reproducao/preparar_layout.sh WORKSPACE
#   WORKSPACE   pasta montada como /workspace (recebe CascadePSP e SAMRefiner)
# Os dados ficam em /mnt/ssd1tb/pastis (caminho fixo no código das campanhas).
# PASTIS_ROOT só deve ser alterado para testar este script.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="${1:?informe a pasta WORKSPACE}"
PASTIS_ROOT="${PASTIS_ROOT:-/mnt/ssd1tb/pastis}"
CAMPAIGN=experiments/parcel_refinement_median_20261031

echo "== Upstreams (CascadePSP, SAMRefiner)"
"$REPO/third_party/setup_third_party.sh" "$WORKSPACE"

echo "== Campanhas -> $PASTIS_ROOT/$CAMPAIGN (sem sobrescrever)"
mkdir -p "$PASTIS_ROOT/$CAMPAIGN"
cp -r --update=none "$REPO/experimentos/parcel_refinement_median_20261031/." "$PASTIS_ROOT/$CAMPAIGN/"

echo "== Trava esperada pelo launch.sh do SegRefiner"
mkdir -p "$PASTIS_ROOT/experiments/milho_final_20261124"
touch "$PASTIS_ROOT/experiments/milho_final_20261124/campaign.lock"

echo "== PASTIS"
[ -d "$PASTIS_ROOT/PASTIS/DATA_S2" ] && echo "ok: $PASTIS_ROOT/PASTIS" \
  || echo "FALTA: baixe o PASTIS em $PASTIS_ROOT/PASTIS (https://github.com/VSainteuf/pastis-benchmark)"

echo "== Pesos"
missing=0
while read -r hash path; do
    file="${path/WORKSPACE/$WORKSPACE}"; file="${file/PASTIS_ROOT/$PASTIS_ROOT}"
    if [ ! -f "$file" ]; then echo "FALTA: $file"; missing=1; continue; fi
    if echo "$hash  $file" | sha256sum --check --status; then echo "ok: $file"
    else echo "SHA256 DIFERENTE: $file"; missing=1; fi
done < "$REPO/reproducao/pesos.sha256"
[ "$missing" = 0 ] && echo "Layout pronto." || echo "Complete os itens acima (ver reproducao/README.md, seção 3)."
