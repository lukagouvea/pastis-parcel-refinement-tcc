#!/usr/bin/env bash
# Clona os repositórios upstream nos commits exatos usados no TCC e aplica
# as modificações locais (patches). Uso:
#   third_party/setup_third_party.sh [WORKSPACE]   (padrão: /workspace)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${1:-/workspace}"

grep -v '^#' "$HERE/upstreams.tsv" | while IFS=$'\t' read -r name url commit dest patch; do
    [ -z "$name" ] && continue
    target="$WORKSPACE/$dest"
    if [ -d "$target/.git" ]; then
        echo "[$name] já existe em $target — pulando (apague a pasta para reinstalar)"
        continue
    fi
    echo "[$name] clonando $url @ ${commit:0:7} -> $target"
    mkdir -p "$(dirname "$target")"
    git clone --quiet "$url" "$target"
    git -C "$target" checkout --quiet "$commit"
    if [ "$patch" != "-" ]; then
        echo "[$name] aplicando $patch"
        git -C "$target" apply --whitespace=nowarn "$HERE/$patch"
    fi
done

echo "Concluído. Pesos pré-treinados: ver reproducao/README.md, seção 3."
