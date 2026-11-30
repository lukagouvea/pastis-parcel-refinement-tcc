# CascadePSP sintético v2: HRNet e U-Net2D

60 épocas; checkpoint selecionado na época 43 somente por validação sintética.

| Produtor | Métrica (%) | Coarse original | + CascadePSP | Diferença (p.p.) |
|---|---|---:|---:|---:|
| HRNet | IoU | 72.014 | 72.143 | +0.129 |
| HRNet | Boundary IoU | 73.513 | 73.453 | -0.060 |
| HRNet | Precisão | 81.804 | 81.618 | -0.186 |
| HRNet | Recall | 85.750 | 86.139 | +0.389 |
| HRNet | AP50 próprio | 37.036 | 34.585 | -2.450 |
| HRNet | AR50 | 45.477 | 45.513 | +0.036 |
| HRNet | AP50 confiança original (auxiliar) | 37.036 | 37.148 | +0.112 |
| U-Net2D | IoU | 71.317 | 71.440 | +0.123 |
| U-Net2D | Boundary IoU | 73.020 | 72.917 | -0.103 |
| U-Net2D | Precisão | 80.890 | 80.751 | -0.139 |
| U-Net2D | Recall | 85.768 | 86.103 | +0.336 |
| U-Net2D | AP50 próprio | 33.336 | 31.869 | -1.466 |
| U-Net2D | AR50 | 41.420 | 41.993 | +0.573 |
| U-Net2D | AP50 confiança original (auxiliar) | 33.336 | 33.785 | +0.450 |

Os dois testes usam exatamente os mesmos pesos; não houve ajuste ou seleção pelo fold5.
Checkpoint SHA256: `084175768af19192dbdfd41154577b1aeee1ddc61d06231c22454536264f2218`.
