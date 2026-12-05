// =====================================================================
//  ETAPA 4 — MODELOS: definir a arquitetura das redes
// =====================================================================
//  Usado só pelo worker (é lá que o TensorFlow.js roda e onde a variável
//  global `tf` existe).
//
//  Parte comum: 4 entradas → Dense(16, relu) → Dense(8, relu)
//
//  Por que assim?
//  • São só 4 entradas e um conjunto pequeno de dados. Uma rede pequena
//    tem capacidade suficiente para aprender relações não lineares e
//    combinações entre as features, sem tantos pesos a ponto de
//    "decorar" o treino (overfitting).
//  • ReLU nas camadas ocultas: é o que permite à rede aprender curvas e
//    interações. Sem ativação não linear, várias camadas equivaleriam
//    a uma única regressão linear.
//  • 2ª camada oculta (menor): combina os padrões que a 1ª encontrou.
//  • Adam: otimizador que ajusta o passo de cada peso automaticamente.
// ---------------------------------------------------------------------

import { N_FEATURES, LEARNING_RATE } from './config.js';

/** Camadas ocultas idênticas nos dois modelos. */
function addHiddenLayers(m) {
  m.add(tf.layers.dense({ inputShape: [N_FEATURES], units: 16, activation: 'relu' }));
  m.add(tf.layers.dense({ units: 8, activation: 'relu' }));
}

/**
 * REGRESSÃO
 *  • Saída com 1 neurônio e ativação linear: queremos um número
 *    contínuo (tempo normalizado), não uma classe.
 *  • Loss MSE (erro quadrático médio): penaliza mais os erros grandes.
 *    Métrica MAE: mais fácil de interpretar ("erra X em média").
 */
export function createRegressionModel() {
  const m = tf.sequential();
  addHiddenLayers(m);
  m.add(tf.layers.dense({ units: 1, activation: 'linear' }));
  m.compile({
    optimizer: tf.train.adam(LEARNING_RATE),
    loss: 'meanSquaredError',
    metrics: ['mae'],
  });
  return m;
}

/**
 * CLASSIFICAÇÃO — o que muda em relação à regressão, e por quê:
 *
 *  1. ÚLTIMA CAMADA: 1 neurônio → 1 neurônio POR FAIXA (nBands).
 *     Cada neurônio dá a "nota" de uma faixa. A pergunta deixou de ser
 *     "quantos minutos?" e passou a ser "qual destas faixas?".
 *
 *  2. ATIVAÇÃO DA SAÍDA: linear → SOFTMAX.
 *     A linear devolve qualquer número. A softmax transforma as notas em
 *     probabilidades: cada uma entre 0 e 1 e todas somando 1 (100%).
 *     Assim dá para ler "73% de chance de ser 30-40".
 *
 *  3. LOSS: meanSquaredError → CATEGORICAL CROSSENTROPY.
 *     O MSE mede distância numérica, que só faz sentido para um número
 *     contínuo. A cross-entropy mede quanta probabilidade a rede deu à
 *     faixa CERTA: perto de 100% → loss perto de 0; perto de 0% → loss
 *     muito alta. É a loss natural para saída softmax.
 *     Métrica: MAE → ACCURACY (% de pedidos cuja faixa mais provável é a real).
 *
 *  4. FORMATO DO ALVO: escalar normalizado [n, 1] → vetor ONE-HOT [n, n_faixas].
 *     Ex.: 30-40 → [0,0,1,0,0,0,0]. É a "probabilidade ideal" (100% na
 *     faixa certa) que a softmax tenta imitar. Usar 0,1,2,... como número
 *     faria a rede achar que errar 10-20 por 70-80 é "mais errado" só
 *     pela posição, e a softmax/cross-entropy exigem um vetor por classe.
 *
 *  Todo o resto é IGUAL: mesmas 4 features, mesmo pré-processamento,
 *  mesmas camadas ocultas, mesmo otimizador e hiperparâmetros.
 */
export function createClassificationModel(nBands) {
  const m = tf.sequential();
  addHiddenLayers(m);
  m.add(tf.layers.dense({ units: nBands, activation: 'softmax' }));
  m.compile({
    optimizer: tf.train.adam(LEARNING_RATE),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });
  return m;
}
