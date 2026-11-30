# Cascade: 80% reais e 20% sintéticas com dois produtores

Pedido: sortear a origem das coarses reais entre HRNet e U-Net2D, reutilizando os datasets OOF existentes.

Protocolo: CascadePSP de 10 bandas, mediana temporal, folds 1–3 treino / 4 validação / 5 teste. Cada patch tem cinco apresentações por época: quatro reais e uma sintética forte. Cada apresentação real sorteia HRNet/U-Net2D independentemente com probabilidade 50/50; a expectativa global é 40% HRNet, 40% U-Net2D e 20% sintéticas. Os números efetivamente consumidos ficam registrados por época.

Inicialização: mesmo checkpoint sintético selecionado na época43 usado pelo ajuste anterior. Otimizador Adam novo, LR2.25e-5, WD1e-4, batch4, AMP, clip1; BCE original nas seis saídas. Máximo30 épocas, paciência6, min_delta1e-4; scheduler plateau fator0.5/paciência2. A época0 pode vencer.

Validação: todos os 482 patches com cada produtor separadamente em cada época. Seleção de um único checkpoint pela média dos quatro valores IoU/Boundary IoU de HRNet/U-Net2D. Teste automático após concluir o treino: 496 patches do fold5, duas avaliações separadas usando o mesmo checkpoint. AP50 principal usa confiança própria; confiança de cada produtor é comparação auxiliar fixa. Threshold0.5 e nenhuma escolha no teste.

As sintéticas mantêm o gerador agressivo anterior: composições de2–3 operações, IoU alvo0.20–0.55 para GT não vazio, força0.55–1, até32 tentativas e fallback mais próximo registrado. Margem2 vira background; void19 é ignorado. Não há filtragem das alterações usando GT durante inferência.

OOF: os produtores existentes têm dependência indireta do fold5, já comunicada e aceita pelo usuário ao pedir sua reutilização. Isso permanece nos arquivos de proveniência e no relatório. Não interpretar como avaliação externa completamente independente.

Arquivos da campanha no SSD
`/mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascade_hrnet_unet_oof80_strong20_20261110`

Execução no container `pastis-median-campaign`, Python `/opt/venv/bin/python`. Preparar com `scripts/run_cascade_mixed_producers.py prepare --root <campanha> --config configs/cascade_mixed_producers.json`; a execução `run --root <campanha>` encaminha para o código congelado. Pipeline: preflight → train → test_hrnet → test_unet2d → report. Logs em `logs/`; progresso e histórico em `training/`; relatório final em `README.md` e `summary.json`.

Código/configuração/inputs possuem hashes fixados; os arrays de teste são abertos somente depois do treino. Retomada no limite de época restaura pesos, otimizador, scheduler, scaler, RNGs, sampler, histórico, melhor estado e paciência. Replay exato comprovado em CPU; não há promessa de equivalência bit a bit em GPU.

Estado da execução e verificações registrados no plano `docs/superpowers/plans/2026-11-10-cascade-mixed-producers-progress.md`.

O treino está em execução desde 10/11/2026. A verificação na GPU confirmou atualização dos pesos com amostras das três fontes. O teste no fold 5 e o relatório estão na mesma fila.
