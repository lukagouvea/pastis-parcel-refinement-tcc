# SegRefiner com dez bandas — verificação de viabilidade

Solicitação de 02/11/2026: verificar como adaptar o SegRefiner para dez bandas. Esta análise não modifica o modelo RGB, seu vendor, checkpoints ou campanhas. Foi executado somente um diagnóstico em CPU da primeira convolução com os pesos reais do pré-treinado e entradas sintéticas; não houve treinamento ou inferência da U-Net completa nesta verificação.

## Resultado

A adaptação direta é viável na arquitetura local. O denoiser recebe a imagem concatenada com uma máscara em difusão e devolve um logit binário. Ampliar somente sua primeira convolução de 4 para 11 canais preserva os 128 canais de saída dessa camada; as camadas seguintes, os skips internos da U-Net, a saída binária e o processo de seis passos não precisam mudar de dimensão.

O código local deriva do [SegRefiner oficial](https://github.com/MengyuWang826/SegRefiner), cuja base é refinamento por difusão discreta. A extensão espectral descrita aqui é uma proposta para o projeto, não uma configuração multiespectral fornecida pelo repositório oficial.

## Expansão do pré-treinado

Peso confirmado no checkpoint: `denoise_model.input_blocks.0.0.weight`, shape `[128,4,3,3]`, bias `[128]`. A entrada RGB atual é `[R,G,B,mask]`. Com imagem na ordem natural do PASTIS, a entrada nova será `[band0,…,band9,mask]`, com RGB nos índices `[2,1,0]` e máscara no índice 10.

Criar peso `[128,11,3,3]` inicialmente zerado e copiar as quatro fatias originais para `[2,1,0,10]`, preservando o bias. São apenas 8.064 pesos adicionais (`128×7×3×3`). Todos os demais tensores do checkpoint são reutilizados sem alterações; o carregamento deve continuar estrito depois da transformação explícita desse tensor.

O teste CPU da convolução com os pesos reais encontrou diferença máxima de `7,15e-7` entre a entrada RGB e a expandida com as mesmas bandas RGB/máscara. Quando habilitado o gradiente do peso expandido, todas as sete fatias extras receberam gradientes não nulos. O [registro do teste](../../reports/segrefiner_10bands_feasibility_20261102.json) contém shapes, mapeamento, diferença e gradientes por banda. Esse teste valida a camada de entrada; ainda não comprova equivalência dos logits ou máscaras da rede completa.

## Bloqueio relevante: congelamento atual

`legacy_optimization.configure_stage()` congela todos os `input_blocks` no estágio decoder. No estágio late_encoder, libera somente os últimos seis blocos, mantendo a primeira convolução congelada. Portanto, simplesmente expandir a camada com zeros não permitirá usar as bandas extras no treinamento atual: essas conexões permaneceriam zeradas, e a rede continuaria dependendo apenas de RGB/máscara.

Há duas políticas possíveis para uma implementação futura:

1. **Conexões espectrais + decoder:** preservar os filtros RGB/máscara originais e treinar as sete fatias novas desde a primeira época. Usar parametrização com parâmetros espectrais separados, como já feito na adaptação histórica do CascadePSP; acrescentar exceção explícita às mudanças de estágio e um grupo de otimizador próprio. Não confiar somente em zerar gradientes de parte de um tensor, pois momentum/weight decay podem alterar fatias que deveriam ficar preservadas.
2. **Encoder treinável:** liberar a primeira convolução ou a U-Net completa, mantendo um controle RGB com a mesma política. É mais simples, mas varia o regime de ajuste em relação aos SegRefiner anteriores e precisa ser comparado de forma pareada.

A primeira política é a proposta inicial para isolar a contribuição espectral com o pré-treinado preservado. As novas fatias não devem ficar automaticamente no grupo do encoder com LR congelada/reduzida sem uma decisão explícita.

Embora haja poucos pesos novos, treinar a entrada obriga a retropropagar através do encoder até essas conexões. Mesmo que seus demais pesos permaneçam congelados, pode ser necessário armazenar suas ativações. Assim, a memória de treinamento pode aumentar bem mais do que os 32 KiB dos pesos extras; batch e consumo real precisam de um preflight GPU.

## Dados, treino, inferência e figuras

| Ponto atual | Mudança necessária |
| --- | --- |
| `SegRefinerDataset.native()` seleciona somente `[2,1,0]` | Ler as dez bandas medianas já existentes no cache HRNet; não gerar novas coarses |
| `crop_triplet()` converte uma imagem RGB para 8 bits | Normalização por banda; preservar exatamente quantização/normalização dos três canais RGB para a equivalência inicial; bandas extras podem permanecer float32 |
| `refine()` exige `rgb_uint8()` e normaliza três canais | Wrapper espectral para receber e normalizar dez canais, igual ao treino |
| Treino concatena imagem e máscara | Imagem com 10 canais + máscara ruidosa com 1 = 11; a máscara não recebe normalização espectral |
| Cropper usa `img[:, :, y0:y1, x0:x1]` e interpolação | Já aceita qualquer número de canais; manter mesma ROI/padding/resize nos dez canais |
| Diffusion sampler concatena `img` com `x` | Já é genérico por canal; preservar a saída de 1 canal, seis passos e transições atuais |
| Paste da predição usa apenas dimensão espacial | Continua binário e nativo 128×128 |
| TensorBoard chama helpers RGB | Separar imagem multiespectral do RGB de visualização; mostrar `[2,1,0]` sem alimentar só esses três canais no modelo |
| Otimizador/estágios atuais usam prefixos de encoder | Incluir explicitamente conexões novas e preservar sua treinabilidade após resume/mudança de estágio |

Manter o problema crop/background, margem como background, void excluído, coarses vazias preservadas/incluídas e ausência de bypass de 512 pixels. As losses binárias existentes continuam compatíveis, pois recebem o mesmo logit de saída e alvo binário. A seleção dos novos modelos deve usar somente a validação; o teste fica reservado para depois do treinamento completo.

## Alternativa: adaptador 10→3

Outra possibilidade é uma convolução 1×1 treinável que projete dez bandas normalizadas em três canais, antes do denoiser RGB original. Inicializar essa projeção para selecionar exatamente `[2,1,0]`; concatenar a máscara somente depois. Isso conserva o checkpoint de quatro canais intacto, mas comprime a informação espectral em três misturas e exige incluir o adaptador no otimizador. Também precisa de retropropagação pelo denoiser até a projeção. Para a primeira investigação, a expansão direta para 11 canais evita essa compressão e altera apenas a camada de entrada da U-Net.

## Validações antes de uma campanha

- Equivalência dos logits da U-Net completa por timestep e predições nativas com seeds fixas, antes de treinar, dentro de tolerâncias numéricas declaradas. Pequenas diferenças podem afetar os limiares discretos da difusão.
- Paridade entre treino/inferência da normalização RGB, sete bandas extras, ROI e resize; nenhum quantizador RGB deve descartar bandas extras.
- Gradientes não nulos e updates reais nas sete conexões, com filtros que deveriam permanecer congelados inalterados, inclusive após resume e mudança de estágio.
- Canais/shapes corretos nos seis passos, saída de 1 canal, void sem supervisão e avaliação das coarses vazias/pequenas conforme protocolo.
- VRAM, throughput e finitude com pesos reais em GPU; medir em vez de presumir que 8.064 pesos extras implicam custo de memória desprezível.
- Comparação RGB/dez bandas com mesma loss, split, seed, orçamento de épocas e regra de validação. Para isolar canais, começar por uma loss fixa e só depois comparar outras losses se houver interesse.

Uma implementação deve ficar em arquivos/variantes próprios, com novas configurações e snapshots, preservando os resultados RGB existentes.
