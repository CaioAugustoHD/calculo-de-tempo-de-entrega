// =====================================================================
//  WEB WORKER — onde o TensorFlow.js vive
// =====================================================================
//  Tudo que é pesado roda aqui, numa thread separada da página:
//  criar tensores, treinar (model.fit) e prever (model.predict).
//  A página continua respondendo (rolar, digitar) durante o treino.
//
//  A página e o worker NÃO compartilham memória: conversam só por
//  mensagens (postMessage). Por isso os modelos e os tensores existem
//  apenas aqui; a página recebe números comuns de volta.
//
//  Protocolo (toda mensagem tem um `id`; a resposta traz o mesmo `id`):
//    setData  { trainRows, valRows, normParams, bandCategories } → descarta os modelos
//    train    { kind: 'reg' | 'cls' } → várias mensagens 'epoch', depois a resposta
//    predict  { rows }                → { minutes | null, probs | null }
// =====================================================================

import 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
import { N_FEATURES, EPOCHS, BATCH_SIZE } from './config.js';
import { normalizeRow, scale, unscale, oneHot } from './preprocess.js';
import { createRegressionModel, createClassificationModel } from './models.js';

let data = null;                       // dados e normalização vindos da página
const models = { reg: null, cls: null };
let training = false;                  // true enquanto um model.fit está rodando


// =====================================================================
//  ETAPA 3 — TENSORES: converter arrays JS em estruturas do TensorFlow
// =====================================================================
//  Tensor = matriz otimizada que o TF.js processa (inclusive na GPU).
//    xs (entradas, iguais nos dois modelos): [n_pedidos, 4]
//    ys da regressão:     [n_pedidos, 1]        → tempo normalizado (0..1)
//    ys da classificação: [n_pedidos, n_faixas] → one-hot da faixa (0 ou 1)
// ---------------------------------------------------------------------

function featureTensor(rows) {
  return tf.tensor2d(rows.map((r) => normalizeRow(r, data.normParams)), [rows.length, N_FEATURES]);
}

function targetTensor(kind, rows) {
  if (kind === 'reg') {
    return tf.tensor2d(rows.map((r) => [scale(r.time, data.normParams.time)]), [rows.length, 1]);
  }
  const bands = data.bandCategories;
  return tf.tensor2d(rows.map((r) => oneHot(r.band, bands)), [rows.length, bands.length]);
}

/**
 * Libera um modelo da memória: pesos E estado do otimizador.
 * Atenção: model.dispose() sozinho NÃO libera o otimizador quando ele foi
 * criado por nós e passado no compile (tf.train.adam(...)). O Adam guarda
 * 2 tensores por peso (médias móveis do gradiente) + 2 acumuladores; sem
 * isto, cada re-treino deixaria esses tensores esquecidos na memória.
 */
function releaseModel(model) {
  model.optimizer?.dispose();
  model.dispose();
}

function disposeModel(kind) {
  if (models[kind]) releaseModel(models[kind]);
  models[kind] = null;
}


// =====================================================================
//  ETAPA 5 — TREINO
// =====================================================================
//  Em cada época a rede prevê os pedidos de treino, compara com a
//  resposta real (loss) e ajusta os pesos. No fim da época mede a loss
//  na validação (val_loss), dados que ela NUNCA usa para ajustar pesos.
//  Os números de cada época vão para a página, que desenha o gráfico.
// ---------------------------------------------------------------------

async function train({ kind }, { id }) {
  if (!data) throw new Error('Nenhum dado carregado no worker.');
  if (training) throw new Error('Já existe um treino em andamento.');
  training = true;
  try {
    disposeModel(kind);
    const model = kind === 'reg'
      ? createRegressionModel()
      : createClassificationModel(data.bandCategories.length);

    const xs = featureTensor(data.trainRows);
    const ys = targetTensor(kind, data.trainRows);
    const valXs = featureTensor(data.valRows);
    const valYs = targetTensor(kind, data.valRows);
    try {
      await model.fit(xs, ys, {
        epochs: EPOCHS,
        batchSize: BATCH_SIZE,
        shuffle: true, // embaralha os lotes a cada época
        validationData: [valXs, valYs],
        callbacks: {
          onEpochEnd: (epoch, logs) => {
            postMessage({ type: 'epoch', id, epoch, logs: { ...logs } });
          },
        },
      });
    } catch (err) {
      releaseModel(model);
      throw err;
    } finally {
      // Libera os tensores (o TF.js não usa garbage collector neles)
      tf.dispose([xs, ys, valXs, valYs]);
    }

    models[kind] = model;
    // Quantos tensores ainda existem: deve ficar estável entre treinos.
    // Se crescer a cada treino, há vazamento de memória.
    return { numTensors: tf.memory().numTensors };
  } finally {
    training = false;
  }
}


// =====================================================================
//  ETAPA 6 — PREVISÃO (em lote)
// =====================================================================
//  Todos os pedidos recebidos de uma vez viram UM tensor [n, 4] e passam
//  pela rede em UMA chamada de predict — o mesmo que o projeto de
//  e-commerce faz ao pontuar todos os produtos de uma vez.
//  tf.tidy libera automaticamente os tensores intermediários.
// ---------------------------------------------------------------------

function predict({ rows }) {
  if (!data) throw new Error('Nenhum dado carregado no worker.');

  let minutes = null;
  if (models.reg) {
    const normalized = tf.tidy(() => models.reg.predict(featureTensor(rows)).dataSync());
    minutes = Array.from(normalized, (v) => unscale(v, data.normParams.time));
  }

  let probs = null;
  if (models.cls) {
    const flat = tf.tidy(() => models.cls.predict(featureTensor(rows)).dataSync());
    const n = data.bandCategories.length;
    probs = rows.map((_, i) => Array.from(flat.slice(i * n, (i + 1) * n)));
  }

  return { minutes, probs };
}

/** Recebe uma nova divisão treino/validação: os modelos antigos deixam de valer. */
function setData(payload) {
  if (training) throw new Error('Não é possível trocar os dados durante um treino.');
  disposeModel('reg');
  disposeModel('cls');
  data = payload;
  return { numTensors: tf.memory().numTensors };
}


// ---------------------------------------------------------------------
//  Roteamento das mensagens
// ---------------------------------------------------------------------

const handlers = { setData, train, predict };

self.onmessage = async ({ data: message }) => {
  const { id, type, payload } = message;
  try {
    const handler = handlers[type];
    if (!handler) throw new Error(`Mensagem desconhecida: ${type}`);
    const result = await handler(payload, message);
    postMessage({ type: 'result', id, ok: true, result });
  } catch (err) {
    postMessage({ type: 'result', id, ok: false, error: err.message });
  }
};
