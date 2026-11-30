# CascadePSP: três classes, GDL, RGB e dez bandas

Dois treinamentos completos independentes, com a mediana temporal e as coarses OOF da HRNet já produzidas. Treino: folds 1–3 (1.455 patches); validação: fold 4 (482); teste: fold 5 (496). Sem validação cruzada do refinador.

## Representação e supervisão

- Background=0, crop=1, margem=2; void=19 excluído da loss e das métricas.
- O alvo mantém a margem artificial do processamento já existente. A entrada coarse usa as classes originais preditas pela HRNet, codificadas em três canais one-hot com valores −1/+1.
- Os três estágios da cascata recebem os três canais de feedback; seus seis outputs produzem três logits. A supervisão usa softmax e Generalized Dice Loss GDL_v, com peso inverso ao quadrado do volume válido de cada classe, calculado por patch. Classes ausentes recebem o maior peso finito; patches inteiramente void não entram na média. A loss final é a média das seis saídas.
- Inicialização no CascadePSP binário pré-treinado: pesos de crop copiados, novos pesos de feedback zerados; head background com pesos/bias zero e margem com pesos zero/bias −4. Todas as camadas são treináveis, incluindo as bandas adicionais da versão de dez bandas. O pré-teste verifica a preservação dos logits iniciais de crop e a atualização dos classificadores de margem.

## Treinamento e seleção

Adam, learning rate 0,000225, weight decay 0,0001, batch 4, AMP, gradient clipping 1, seed 42. Até 30 épocas por entrada; redução do learning rate por 0,1 nas épocas 15 e 24 e early stopping após seis épocas sem melhora superior a 0,0001 na média AP50/AR50 de toda a validação. A avaliação inicial (época zero) também participa da seleção.

Augmentation somente no treino: rotações em múltiplos de 90°, flips horizontal/vertical com probabilidade 0,5 cada; brightness/contrast ±10%, aplicação conjunta com probabilidade 0,5 e os mesmos fatores nas dez bandas. Máscaras recebem apenas as transformações geométricas.

## Avaliação e acompanhamento

O problema avaliado continua binário: `argmax(softmax) == crop`; margem é background somente na avaliação. A confiança usada para AP/AR é a probabilidade softmax de crop. Mantemos as definições anteriores de IoU, Boundary IoU, recall, precision, GTC e AP50/AR50, incluindo small/medium. Também registramos matriz de confusão, IoU e Dice das três classes, especialmente margem.

O teste é executado após a seleção do checkpoint por validação. São exportadas classes, probabilidades de três canais, máscara binária e probabilidade de crop. TensorBoard inclui loss por batch, métricas por época, learning rate e visualizações RGB/GT/coarse/refinamento/probabilidades.

## Execução

Configuração: `configs/cascade_three_class_gdl.json`. Runner: `scripts/run_cascade_three_class_gdl.py`.

A campanha congela código, configuração e proveniência; autentica as coarses OOF e executa: pré-teste GPU → treino RGB → teste RGB → treino dez bandas → teste dez bandas → relatório. Checkpoints permitem retomada por época. As entradas de teste só são lidas após a seleção do respectivo modelo.
