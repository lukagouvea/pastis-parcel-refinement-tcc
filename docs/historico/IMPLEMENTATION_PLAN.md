# HRNet PASTIS — plano de execução

Objetivo: treinar cinco produtores HRNet OOF com a primeira aquisição Sentinel-2, três classes no treinamento e avaliação binária sem void.

Implementação isolada nesta pasta, preservando o código HRNet recebido e as campanhas antigas. Tecnologias: PyTorch, NumPy, SciPy, TensorBoard. Referências: README.md e HRNET.md.

- [x] Testar e implementar geração de margem por instâncias, passo 1, união das janelas e preservação de void.
- [x] Testar e implementar IoU, GTC, Recall, Precision, AP50 e AR50, mascarando void antes da avaliação de pixels e objetos.
- [x] Implementar leitura da primeira aquisição, splits geográficos oficiais, normalização estimada somente no treino e manifests verificáveis.
- [x] Implementar treino com saída principal e auxiliar, seleção por IoU binária de validação, checkpoints retomáveis e logs TensorBoard por fase.
- [x] Validar passagem real na GPU, exportação OOF, metadados, imagens TensorBoard e estimativa de duração.
- [x] Congelar as fontes e enfileirar treino e exportação de cada fold, com estado persistente e bloqueio contra execução duplicada.

Verificações prioritárias: parcelas vizinhas do mesmo crop; void em janelas e métricas; batches totalmente void; primeiro timestamp sem agregação temporal; ausência do patch exportado no treino e na seleção do checkpoint; retomada sem alteração de configuração; cobertura OOF exata dos patches anotados.

Configuração inicial: 100 épocas, Adam com learning rate 0,001, seed 1 e bf16, seguindo a campanha U-Net 2D anterior. Batch será fixado após medir memória e desempenho. Loss proposta: CE principal + 0,4 × CE auxiliar, ambas ignorando void. Margem=2; void=19 fora das três saídas. AP/AR usam componentes com conectividade 8 e IoU estritamente maior que 0,5; GTC mantém conectividade 4 e ponderação por área predita da implementação histórica. Casos sem objetos são registrados explicitamente.

O uso OOF global reproduz a organização solicitada. A divisão dos refinadores será definida posteriormente, sem introduzir nesta campanha treinamento de refinadores ou validação cruzada deles.

Validação: 15 testes unitários passaram; ciclo real de treino/seleção/exportação/auditoria passou em oito patches held-out; evento TensorBoard conferido nas três fases, com seis métricas, losses e quatro painéis por fase. Retomada real após interrupção controlada carregou a época 1 e concluiu a época 2. GTC/AP50/AR50 concordaram com as funções históricas em 100 pares sintéticos.

Revisão independente: três achados corrigidos antes da fila definitiva — generator exclusivo do embaralhamento para retomada, conferência dos hashes do cache/manifest e trava mantida pelo processo do fold. Testes de regressão passaram. Batch 4 adotado após benchmark real: aproximadamente 5,01 GiB de memória alocada e projeção inicial de 18,36 horas para 500 épocas no total.

Fila de produção iniciada em 2026-10-30 02:51:42 UTC (29/10/2026 23:51:42 em São Paulo), com fold 1 ativo e folds 2–5 pendentes. O estado atual é mantido em `runs/hrnet_first_timestamp_oof_20261029/queue_status.json`; concluir o plano de preparação não significa que os treinamentos terminaram.
