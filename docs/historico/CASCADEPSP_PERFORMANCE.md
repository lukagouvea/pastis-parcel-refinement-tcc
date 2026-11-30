# CascadePSP — otimização de I/O sem alterar a comparação

Em01/11/2026, o usuário apontou baixa ocupação de VRAM/GPU e confirmou preservar a triagem e otimizar I/O. Batch4, seeds, dados, augmentation, otimizador, losses, quantidade de updates e fontes científicas permanecem iguais.

## Medições

- Durante os batches, a amostragem observou78–96%de utilização da GPU e cerca de3,3GiB de VRAM.
- Os candidatos concluídos gastaram40–70segundos fora dos blocos de treino e avaliação. Essa diferença inclui checkpoints e outras tarefas; não atribuir todo esse tempo somente ao disco.
- O último checkpoint tem aproximadamente1,01GiB, além do melhor checkpoint.
- O SSD está montado via FUSE/NTFS. Um ensaio separado de128MiB com dados incompressíveis e fsync, duas repetições, mediu895–905MiB/s no filesystem nativo e89–95MiB/s no SSD. Esse ganho de aproximadamente10×refere-se à gravação do ensaio, não ao treino inteiro.
- Houve tráfego de swap observado. Não foram desativados swap, serviços ou aplicações do usuário.

## Mudança aplicada

Um controlador separado redireciona apenas diretórios ainda não criados de próximos candidatos para staging no filesystem nativo do workspace. Nenhum diretório do trabalhador já ativo é movido. O treino continua com o mesmo caminho lógico e a mesma fonte congelada.

Depois de um candidato terminar, o controlador copia seus arquivos para `.checkpoint_archive` no SSD, faz fsync, verifica todos os hashes e troca o apontador de forma atômica. Só então remove a cópia temporária verificada. Para um treinamento completo, espera também o teste correspondente terminar, para não mover uma árvore que ainda recebe predições.

O orçamento considera3GiB de pico por entrada, incluindo checkpoints temporários de substituição, mais2GiB de margem. Há no máximo duas entradas pendentes. Se não houver espaço suficiente, novos diretórios continuam no SSD. A recuperação conserva o manifesto completo mesmo se a limpeza da duplicata for interrompida.

O controlador foi ativado às22h07BRT. O primeiro diretório preparado foi `trials/10bands_bce_tanimoto`; o candidato ativo `10bands_bce` ficou intacto. A fila e o manifesto original de fontes mantiveram os mesmos hashes. As métricas e os modelos seguem numericamente o protocolo anterior; o ganho total de tempo será medido nos próximos candidatos.

Passaram81testesCPU, incluindo7testes de staging. A revisão independente encontrou três falhas de robustez no controlador inicial; foram corrigidas com regressões observadas falhando antes e passando depois. O teste funcional entre os filesystems reais passou por cópia, fsync, verificação, publicação atômica e remoção da duplicata.

## Acompanhamento

- [Estado do controlador](../../runs/cascadepsp_losses_20261101/performance_staging/status.json).
- [Fonte congelada e proveniência](../../runs/cascadepsp_losses_20261101/performance_staging/controller_provenance.json).
- [Ensaio de gravação](../../runs/cascadepsp_losses_20261101/performance_probe/checkpoint_io_benchmark.json).
- [Log do controlador](../../runs/cascadepsp_losses_20261101/performance_staging/controller.log).

Staging nativo: `/workspace/pastis-parcel-refinement/performance_staging/cascadepsp_20261101` dentro do container, correspondente à pasta ignorada `performance_staging/` do workspace. Artefatos arquivados permanecem acessíveis pelos caminhos originais da campanha.

Para retomar somente o controlador, se necessário:

```bash
docker exec -d pastis-median-campaign /bin/bash -lc 'exec /opt/venv/bin/python -u /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascadepsp_losses_20261101/performance_staging/controller.py --campaign /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascadepsp_losses_20261101 --native /workspace/pastis-parcel-refinement/performance_staging/cascadepsp_20261101 >> /mnt/ssd1tb/pastis/experiments/parcel_refinement_median_20261031/cascadepsp_losses_20261101/performance_staging/controller.log 2>&1'
```
