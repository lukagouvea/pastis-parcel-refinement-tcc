# SAMRefiner IoU LoRA — fold 5

Treino folds1–3 exclusivamente HRNet/U-Net2D50/50. Validação fold4, teste fold5. NeuroFuser CNN foi aberta somente após seleção congelada, sem novo ajuste. ViT-B RGB,rank4/alpha1,1040 parâmetros treináveis apenas na última camada IoU. Candidatos permanecem idênticos bit a bit ao SAM original, verificados na GPU. Treino box-only, teste com os multi-prompts atuais.

Casos: coarse_rank (ranking pela coarse, auto-supervisionado no estilo SAMRefiner++) e gt_rank (ranking pelo GT, adaptação supervisionada). SGD,LR grid0.001/0.01/0.1,margem0.02,até20épocas/paciência5. Ambos selecionados na época1; LRs0.01 e0.001 respectivamente, pela média de IoU/BoundaryIoU emHRNet/U-Net2D na validação. Cada avaliação final contém496patches. Não é validação cruzada; não há DP entre folds para esses resultados.

`metrics_test5.csv` apresenta coarse/SAM/LoRA e deltas. AP50/AR50 usam tamanhoall; AP após refinar utiliza probabilidades da máscara escolhida. O score da cabeçaIoU escolhe o candidato e não substitui a confiança por pixel usada noAP. AP auxiliar com a confiança do produtor nos JSONs e no Excel.

LoRA melhora o SAMRefiner original, porém não supera as coarses originais emIoU/AP no teste5. A transferência paraCNN preserva o mesmo padrão. Resultados completos emsummary.json e test/<caso>/<produtor>/summary.json. Diagnóstico oracle local na validação emvalidation_diagnostic.json; somente a média deIoU porpatch do melhor dos três é limite superior, não a geometria agregada.

Coarses OOF existentes foram reutilizadas com a dependência indireta previamente aceita. ModelosCNN excluem diretamente o fold5 do treino e da seleção. Retomada: code/run_samrefiner_lora.py --root <esta pasta>. Nenhuma cópia completa do SAM nem embeddings de imagens foi salva.
