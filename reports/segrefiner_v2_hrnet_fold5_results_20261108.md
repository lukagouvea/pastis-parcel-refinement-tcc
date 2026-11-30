# SegRefiner v2 → HRNet real,fold5

496 patches de teste; checkpoint selecionado na época18 por validação sintética. Sem treino ou ajuste no teste.

| Métrica (%) | HRNet | HRNet + SegRefiner v2 | Diferença (p.p.) |
|---|---:|---:|---:|
| IoU | 72.014 | 72.100 | +0.085 |
| Boundary IoU | 73.513 | 73.492 | -0.021 |
| Precisão | 81.804 | 81.768 | -0.035 |
| Recall | 85.750 | 85.910 | +0.160 |
| AP50 próprio do produtor/refinador | 37.036 | 34.218 | -2.818 |
| AR50 | 45.477 | 45.919 | +0.442 |

AP50 auxiliar com confiança HRNet nas máscaras refinadas: 37.369%. Não houve escolha de mistura ou de checkpoint pelo teste.

Mesma mediana temporal de dez bandas, alvo de parcelas com margem como fundo e void19 ignorado, mesmas regras de inferência/métricas da campanha congelada. Coarses originais HRNet produtor1: treino1–3,val4,test5.

Checkpoint SHA256: `34850e66a055502525f43ec2956922ad88cd4c3283b0e05752aff36e5af67a60`.

A IoU aumentou apenas0,085p.p.; boundary IoU caiu0,021p.p. O AP50 com confiança própria caiu2,818p.p. Com confiança HRNet fixa, o AP50 passou de37,036% para37,369%(+0,333p.p.). Assim, esta avaliação não mostra ganho geométrico relevante e indica piora do AP com a confiança do refinador.

O refinador modificou12,097 de7,300,541 pixels válidos(0.166%). As máscaras reais foram pouco alteradas. Isso descreve o comportamento observado; não identifica sozinho sua causa.

Os patches, pesos da época18, limiar0,5, parâmetros e duas alternativas fixas de confiança foram definidos antes da inferência. Não foram avaliados outros checkpoints nem ajustadas misturas de confiança no teste. A seleção do modelo continua sendo a validação sintética. Todos os arquivos de entrada e os pesos originais foram preservados.

Auditoria:202 testes CPU aprovados; revisão independente sem problemas importantes/críticos; verificação de hashes e cobertura de496 máscaras/probabilidades; TP/FP/FN e pixels válidos de ambas as versões reproduzidos por contagem NumPy independente. Inicialização e manifesto temporal conferem com a proveniência do treinamento.

Tempo de inferência/métricas: 432.1s. Avaliação concluída em08/11/2026 às10h39 BRT. Raiz real: `/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/segrefiner_v2_hrnet_fold5_20261108`. Nenhuma nova otimização foi executada.

Os intervalos bootstrap por patch disponíveis no JSON são exploratórios e não capturam toda a dependência espacial. Não houve inferência nos folds1–4 nesta avaliação.

[Exemplo do primeiro patch de teste,10003](segrefiner_v2_hrnet_fold5_patch_10003_20261108.png), definido antes dos resultados.
