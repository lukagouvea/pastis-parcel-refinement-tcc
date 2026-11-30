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
