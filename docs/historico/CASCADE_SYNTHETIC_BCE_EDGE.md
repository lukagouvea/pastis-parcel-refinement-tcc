# Cascade com BCE + Edge e coarses exclusivamente sintéticas

O usuário pediu treinar o Cascade apenas com coarses sintéticas e BCE + Edge, refinar HRNet e U-Net2D e produzir tabelas e painéis. Repetir o protocolo agnóstico anterior para comparar a mudança de loss. As escolhas abaixo são de implementação e foram comunicadas ao usuário.

Dez bandas e mediana temporal. Treino nos 1.455 patches dos folds 1–3, quatro corrupções por patch e época do gerador model_agnostic_v2. Mesma mistura de severidades do ensaio sintético anterior, incluindo 5% de identidade. Validação nos 482 patches do fold 4 com o banco sintético fixo existente. O banco de estresse é apenas diagnóstico após a seleção. Imagens e GT são reutilizados, sem abrir coarses reais durante preparação, treino ou seleção.

Inicialização no checkpoint RGB pré-treinado original do Cascade, expansão para dez bandas como anteriormente, todos os parâmetros treináveis. BCE + Edge com coeficientes 1 e 1, média das seis saídas. Adam novo, LR 2,25e-4, WD 1e-4, batch 4, AMP, clip 1, semente 42. Executar 60 épocas sem early stopping, como no controle sintético com BCE. Selecionar pesos pela média de IoU e Boundary IoU da validação sintética, incluindo a época zero, min_delta 1e-4. Preservar scheduler plateau e retomada completa no limite de época.

Depois do treino, o mesmo checkpoint refina os 496 patches do fold 5 com HRNet e U-Net2D separadamente. AP50 principal usa confiança própria e comparação auxiliar fixa usa confiança do respectivo produtor. Teste não escolhe loss, pesos ou thresholds. Manter a regra binária de parcela, margem como background e void ignorado.

Produzir automaticamente tabelas das seis métricas antes/depois e diferenças em pontos percentuais, além de AP50 com confiança do produtor e contagens de alterações corrigidas/prejudiciais. Produzir os painéis completos e ampliados com quatro patches, um sorteado por quartil de cobertura, semente 20261111, no mesmo estilo dos painéis anteriores. Conferir exports e valores por hash. PNG, PDF individuais e PDF com tabelas e painéis ficam em visuals, com proveniência e certificado de conclusão. Seleção de patches usa só GT; janelas ampliadas podem destacar alterações, com isso registrado na legenda.

Reutilizar como templates congelados os renderizadores já verificados em reports/bce_edge_panel_fold5_20261111, importando apenas suas funções de desenho. O novo adaptador lê os exports agnósticos e não executa os main dos templates nem consulta o experimento 80/20. Copiar os templates para code/artifact_templates antes de calcular a proveniência, ajustando a legenda para o treino exclusivamente sintético. Gerar o PDF conjunto com matplotlib PdfPages, sem instalar dependências. A fila é preflight, train, hrnet, unet2d, artifacts, summary. A fase artifacts exige os dois testes concluídos e confere seus arquivos. O resumo final inclui os links dos artefatos antes de ser selado. Relatórios anteriores e campanhas congeladas permanecem preservados.

## Plano de implementação

- [ ] Adicionar testes que falham para seleção de BCE + Edge em treino sintético, validação, preflight e teste, compatibilidade do padrão BCE e bloqueio de artefatos antes dos testes.
- [ ] Tornar a loss explícita no treinador/runner com padrão BCE para os callers existentes. Registrar e verificar a loss nos resumos e preflight. Configurar a campanha de 60 épocas.
- [ ] Criar scripts/cascade_synthetic_artifacts.py, que verifica resultados, calcula métricas por patch e usa templates congelados para desenhar tabelas e painéis. Adicionar fila e certificado de artefatos sem alterar o resumo científico já selado.
- [ ] Rodar testes focados e suíte completa, revisão independente e smoke visual com exports antigos concluídos. Conferir a renderização de PDF e os cálculos.
- [ ] Preparar e congelar a campanha no SSD, iniciar a fila, confirmar preflight e primeiros batches e registrar a previsão de duração.

Sem commits ou reorganização do checkout de pesquisa, que não é rastreado pelo Git pai. Mudanças preparadas em /tmp e instaladas no projeto /mnt/ssd1tb/pastis-parcel-refinement. Fontes e configuração da execução são congeladas em uma nova pasta da campanha.
