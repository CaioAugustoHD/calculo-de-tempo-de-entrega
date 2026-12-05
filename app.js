// =====================================================================
//  Previsão de entrega com TensorFlow.js — dois modos
//    • REGRESSÃO     → prevê o tempo em minutos (um número contínuo)
//    • CLASSIFICAÇÃO → prevê a faixa de entrega (10-20, 20-30, ...)
//  Fluxo: DADOS → TENSORES → MODELO → TREINO → PREVISÃO
//
//  Importante: aqui NÃO existe nenhuma fórmula ou regra de negócio.
//  As redes recebem exemplos (entrada → resposta real) e ajustam seus
//  pesos sozinhas até errar o mínimo possível.
// =====================================================================

// ---------------------------------------------------------------------
//  Estado global da aplicação
// ---------------------------------------------------------------------
let allRows = [];        // todas as linhas válidas do CSV
let trainRows = [];      // 80% para treino      } MESMA divisão para os dois
let valRows = [];        // 20% para validação   } modelos (comparação justa)
let normParams = null;   // min/max aprendidos do TREINO (usados na previsão)
let bandCategories = []; // faixas encontradas nos dados, ordenadas
let regModel = null;     // rede de regressão treinada
let clsModel = null;     // rede de classificação treinada
let busy = false;        // true enquanto algum treino está rodando

// Categorias aceitas para o clima. A ordem define a posição no one-hot.
const WEATHER_CATEGORIES = ['noite_limpa', 'chuva'];

// Número de entradas da rede: [sabores, distancia, clima_noite_limpa, clima_chuva]
// Repare: tempo_entrega_min NÃO entra. Na classificação ele entregaria a
// resposta (a faixa é só o tempo agrupado) — isso seria vazamento de dados.
const N_FEATURES = 4;

// Hiperparâmetros do treino (valores que NÓS escolhemos, não a rede).
// Os dois modelos usam os mesmos, para a comparação ser justa.
const EPOCHS = 150;          // quantas vezes a rede vê o conjunto de treino inteiro
const BATCH_SIZE = 32;       // quantos exemplos por ajuste de pesos
const LEARNING_RATE = 0.01;  // tamanho do "passo" de cada ajuste
const TRAIN_RATIO = 0.8;     // 80% treino / 20% validação

// Faixas com menos exemplos que isto na validação recebem um aviso:
// a accuracy delas oscila muito de um sorteio para outro.
const SMALL_BAND_WARNING = 5;

// Atalho para pegar elementos da página
const $ = (id) => document.getElementById(id);


// =====================================================================
//  ETAPA 1 — DADOS: ler e interpretar o CSV
// =====================================================================

/**
 * Converte o texto do CSV em uma lista de objetos.
 * As colunas são encontradas pelo NOME no cabeçalho, então a ordem
 * delas no arquivo não importa. A coluna "id" é ignorada, porque é só
 * um identificador e não ajuda a prever nada.
 */
function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const header = lines[0].split(',').map((h) => h.trim());

  // Descobre em qual posição está cada coluna que nos interessa
  const idx = {
    flavors: header.indexOf('sabores'),
    distance: header.indexOf('distancia_km'),
    weather: header.indexOf('clima'),
    time: header.indexOf('tempo_entrega_min'),
    band: header.indexOf('faixa_entrega'),
  };
  const missing = Object.entries(idx).filter(([, i]) => i === -1);
  if (missing.length > 0) {
    throw new Error('Colunas obrigatórias ausentes no CSV.');
  }

  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',').map((c) => c.trim());
    if (cols.length < header.length) continue; // linha vazia ou quebrada

    const row = {
      flavors: parseFloat(cols[idx.flavors]),
      distance: parseFloat(cols[idx.distance]),
      weather: cols[idx.weather],
      time: parseFloat(cols[idx.time]),
      band: cols[idx.band],
    };

    // Descarta linhas com número inválido, clima desconhecido ou sem faixa
    const valid =
      Number.isFinite(row.flavors) &&
      Number.isFinite(row.distance) &&
      Number.isFinite(row.time) &&
      WEATHER_CATEGORIES.includes(row.weather) &&
      row.band !== '';
    if (valid) rows.push(row);
  }
  return rows;
}

/**
 * Lê o início e o fim de um rótulo de faixa: "10-20" → { lo: 10, hi: 20 }.
 * Isso não é regra de negócio: é só ler o que o próprio rótulo diz.
 */
function parseBand(label) {
  const [lo, hi] = label.split('-').map(Number);
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    throw new Error(`Faixa com formato inesperado: "${label}" (esperado "início-fim").`);
  }
  return { lo, hi };
}

/**
 * Lista de faixas tirada dos PRÓPRIOS dados (sem lista fixa no código),
 * ordenada numericamente pelo início. Ordenar como texto falharia com
 * algo como "5-10", que ficaria depois de "40-50".
 */
function extractBands(rows) {
  const unique = [...new Set(rows.map((r) => r.band))];
  return unique.sort((a, b) => parseBand(a).lo - parseBand(b).lo);
}

/**
 * Embaralha uma cópia do array (algoritmo Fisher-Yates).
 * Embaralhar é essencial: se o CSV estiver ordenado de alguma forma,
 * o corte 80/20 sem shuffle daria à validação dados "diferentes" do treino.
 */
function shuffle(array) {
  const copy = [...array];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

/**
 * Separa os dados em treino (80%) e validação (20%), de forma
 * ESTRATIFICADA por faixa: o corte 80/20 é feito dentro de cada faixa.
 * Motivo: algumas faixas têm pouquíssimos pedidos (ex.: 10). Um sorteio
 * simples poderia deixar nenhum deles na validação — e aí não daria
 * para medir o acerto nessa faixa.
 */
function splitData(rows) {
  const train = [];
  const val = [];
  for (const band of extractBands(rows)) {
    const group = shuffle(rows.filter((r) => r.band === band));
    const cut = Math.round(group.length * TRAIN_RATIO);
    train.push(...group.slice(0, cut));
    val.push(...group.slice(cut));
  }
  // Embaralha de novo para as faixas não ficarem em blocos
  return { train: shuffle(train), val: shuffle(val) };
}


// =====================================================================
//  ETAPA 2 — NORMALIZAÇÃO: colocar tudo na escala 0 a 1
// =====================================================================
//  Por que normalizar? A rede soma "entrada × peso". Se uma feature vai
//  de 0 a 1 e outra de 0 a 50, a maior domina os gradientes e o treino
//  fica instável. Com tudo entre 0 e 1, todas começam em pé de igualdade.
//
//  Fórmula min-max: x_norm = (x - min) / (max - min)
//    → o menor valor vira 0 e o maior vira 1.
//
//  Os min/max são calculados SOMENTE com o treino. Se usássemos a
//  validação também, a rede "espiaria" dados que deveriam ser novos.
//  Consequência: um pedido da validação (ou da simulação) pode ter valor
//  fora do intervalo do treino e cair abaixo de 0 ou acima de 1. Por isso
//  todo valor normalizado passa por clip01 → nenhum tensor sai de 0..1.
// ---------------------------------------------------------------------

/** Calcula min e max de cada coluna numérica, usando só o treino. */
function computeNormParams(rows) {
  const minMax = (key) => {
    const values = rows.map((r) => r[key]);
    return { min: Math.min(...values), max: Math.max(...values) };
  };
  return {
    flavors: minMax('flavors'),
    distance: minMax('distance'),
    time: minMax('time'), // alvo da regressão também é normalizado
  };
}

/** Garante que o valor fique entre 0 e 1. */
function clip01(value) {
  return Math.min(1, Math.max(0, value));
}

/** Aplica min-max (já limitado a 0..1). Se min == max, evita divisão por zero. */
function scale(value, { min, max }) {
  const range = max - min || 1;
  return clip01((value - min) / range);
}

/** Desfaz o min-max: converte a saída da rede (0..1) de volta para minutos. */
function unscale(value, { min, max }) {
  return value * (max - min) + min;
}

/**
 * One-hot: cada categoria vira uma posição com 1 ou 0.
 *   clima: noite_limpa → [1, 0]   chuva → [0, 1]
 *   faixa: 10-20 → [1,0,0,0,0,0,0]   20-30 → [0,1,0,0,0,0,0] ...
 * Assim a rede não interpreta categorias como números ordenados.
 */
function oneHot(value, categories) {
  return categories.map((c) => (c === value ? 1 : 0));
}

/**
 * Transforma um pedido em um vetor de 4 números que a rede entende:
 *   [sabores_norm, distancia_norm, clima_noite_limpa, clima_chuva]
 * É o MESMO pré-processamento para os dois modelos.
 */
function normalizeRow(row, params) {
  return [
    scale(row.flavors, params.flavors),
    scale(row.distance, params.distance),
    ...oneHot(row.weather, WEATHER_CATEGORIES),
  ];
}


// =====================================================================
//  ETAPA 3 — TENSORES: converter arrays JS em estruturas do TensorFlow
// =====================================================================
//  Tensor = matriz otimizada que o TF.js processa (inclusive na GPU).
//    xs (entradas, iguais nos dois modelos): [n_pedidos, 4]
//    ys da regressão:     [n_pedidos, 1]        → tempo normalizado (0..1)
//    ys da classificação: [n_pedidos, n_faixas] → one-hot da faixa (0 ou 1)
// ---------------------------------------------------------------------

function featureTensor(rows) {
  return tf.tensor2d(rows.map((r) => normalizeRow(r, normParams)), [rows.length, N_FEATURES]);
}

function regressionTensors(rows) {
  return {
    xs: featureTensor(rows),
    ys: tf.tensor2d(rows.map((r) => [scale(r.time, normParams.time)]), [rows.length, 1]),
  };
}

function classificationTensors(rows) {
  return {
    xs: featureTensor(rows),
    ys: tf.tensor2d(
      rows.map((r) => oneHot(r.band, bandCategories)),
      [rows.length, bandCategories.length]
    ),
  };
}


// =====================================================================
//  ETAPA 4 — MODELOS: definir a arquitetura das redes
// =====================================================================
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
function createRegressionModel() {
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
 *  1. ÚLTIMA CAMADA: 1 neurônio → 1 neurônio POR FAIXA (bandCategories.length).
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
function createClassificationModel() {
  const m = tf.sequential();
  addHiddenLayers(m);
  m.add(tf.layers.dense({ units: bandCategories.length, activation: 'softmax' }));
  m.compile({
    optimizer: tf.train.adam(LEARNING_RATE),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });
  return m;
}


// =====================================================================
//  ETAPA 5 — TREINO: a rede ajusta os pesos olhando os exemplos
// =====================================================================
//  Em cada época:
//    1. a rede prevê os pedidos de treino;
//    2. compara com a resposta real (loss);
//    3. o otimizador ajusta os pesos para reduzir a loss.
//  Ao final de cada época, ela também mede a loss na validação
//  (val_loss), que são dados que ela NUNCA usa para ajustar pesos.
//  Se a loss de treino cai e a de validação sobe → overfitting.
// ---------------------------------------------------------------------

/**
 * Sorteia a divisão treino/validação (uma vez por CSV, ou ao clicar em
 * "Novo sorteio") e calcula a normalização. Os dois modelos usam o
 * resultado — por isso trocar a divisão descarta ambos.
 */
function prepareSplit() {
  const split = splitData(allRows);
  trainRows = split.train;
  valRows = split.val;
  normParams = computeNormParams(trainRows);

  if (regModel) regModel.dispose();
  if (clsModel) clsModel.dispose();
  regModel = null;
  clsModel = null;

  for (const id of ['lossChartReg', 'lossChartCls', 'statusReg', 'statusCls',
    'summaryReg', 'summaryCls', 'perBandTable', 'cmCls', 'cmReg', 'examplesTable',
    'predictResultReg', 'predictResultCls', 'predictWarning']) {
    $(id).innerHTML = '';
  }
  $('comparisonInfo').textContent = 'Treine pelo menos um modelo para ver os resultados.';

  const valCounts = bandCategories.map((b) => `${b}: ${valRows.filter((r) => r.band === b).length}`);
  $('splitInfo').textContent =
    `Divisão atual: ${trainRows.length} treino / ${valRows.length} validação ` +
    `(validação por faixa → ${valCounts.join(' · ')}).`;
  updateButtons();
}

/** Treino genérico: usado pelos dois modelos, cada um com seu gráfico. */
async function fitModel(model, train, val, chartEl, statusEl, metricLabel) {
  chartEl.innerHTML = '';
  const chartCallbacks = tfvis.show.fitCallbacks(
    chartEl,
    ['loss', 'val_loss'],
    { callbacks: ['onEpochEnd'], height: 240 }
  );

  await model.fit(train.xs, train.ys, {
    epochs: EPOCHS,
    batchSize: BATCH_SIZE,
    shuffle: true, // embaralha os lotes a cada época
    validationData: [val.xs, val.ys],
    callbacks: {
      onEpochEnd: async (epoch, logs) => {
        // O TF.js registra a métrica 'accuracy' como 'acc'
        const metric = logs[`val_${metricLabel}`] ?? logs.val_acc;
        statusEl.textContent =
          `Época ${epoch + 1}/${EPOCHS} — loss ${logs.loss.toFixed(4)} · ` +
          `val_loss ${logs.val_loss.toFixed(4)}` +
          (metric !== undefined ? ` · val_${metricLabel} ${metric.toFixed(3)}` : '');
        await chartCallbacks.onEpochEnd(epoch, logs);
      },
    },
  });
  statusEl.textContent += ' — concluído ✔';
}

async function trainRegression() {
  setBusy(true);
  try {
    if (regModel) regModel.dispose();
    regModel = null;
    const model = createRegressionModel();
    const train = regressionTensors(trainRows);
    const val = regressionTensors(valRows);
    try {
      await fitModel(model, train, val, $('lossChartReg'), $('statusReg'), 'mae');
    } finally {
      // Libera os tensores (o TF.js não usa garbage collector neles)
      tf.dispose([train.xs, train.ys, val.xs, val.ys]);
    }
    regModel = model;
    renderComparison();
  } finally {
    setBusy(false);
  }
}

async function trainClassification() {
  setBusy(true);
  try {
    if (clsModel) clsModel.dispose();
    clsModel = null;
    const model = createClassificationModel();
    const train = classificationTensors(trainRows);
    const val = classificationTensors(valRows);
    try {
      await fitModel(model, train, val, $('lossChartCls'), $('statusCls'), 'accuracy');
    } finally {
      tf.dispose([train.xs, train.ys, val.xs, val.ys]);
    }
    clsModel = model;
    renderComparison();
  } finally {
    setBusy(false);
  }
}


// =====================================================================
//  ETAPA 6 — PREVISÃO: usar as redes treinadas
// =====================================================================

/**
 * Prevê o tempo (em minutos) de uma lista de pedidos.
 * Normaliza com os MESMOS normParams do treino → tensor → predict →
 * desnormaliza para minutos. tf.tidy libera os tensores intermediários.
 */
function predictMinutes(rows) {
  const normalized = tf.tidy(() => regModel.predict(featureTensor(rows)).dataSync());
  return Array.from(normalized, (v) => unscale(v, normParams.time));
}

/** Prevê as probabilidades de cada faixa: uma lista [p_faixa1, p_faixa2, ...] por pedido. */
function predictBandProbs(rows) {
  const flat = tf.tidy(() => clsModel.predict(featureTensor(rows)).dataSync());
  const n = bandCategories.length;
  return rows.map((_, i) => Array.from(flat.slice(i * n, (i + 1) * n)));
}

/** Índice do maior valor (a faixa mais provável). */
function argMax(values) {
  return values.reduce((best, v, i) => (v > values[best] ? i : best), 0);
}

/**
 * Converte minutos previstos pela regressão em faixa, para comparar com
 * a classificação. Usa só os limites escritos nos rótulos ("10-20").
 * Intervalo [início, fim): nos dados, 20.0 min está rotulado como 20-30.
 * Abaixo da primeira faixa → primeira; acima da última → última.
 */
function minutesToBand(minutes) {
  for (const band of bandCategories) {
    if (minutes < parseBand(band).hi) return band;
  }
  return bandCategories[bandCategories.length - 1];
}


// =====================================================================
//  VALIDAÇÃO — comparar os dois modelos no MESMO conjunto
// =====================================================================

/** Matriz de confusão: linhas = faixa real, colunas = faixa prevista. */
function confusionMatrix(realBands, predictedBands) {
  const index = Object.fromEntries(bandCategories.map((b, i) => [b, i]));
  const matrix = bandCategories.map(() => bandCategories.map(() => 0));
  realBands.forEach((real, i) => { matrix[index[real]][index[predictedBands[i]]] += 1; });
  return matrix;
}

/** Accuracy geral = soma da diagonal / total. */
function accuracyFromMatrix(matrix) {
  const total = matrix.flat().reduce((a, b) => a + b, 0);
  const correct = matrix.reduce((sum, row, i) => sum + row[i], 0);
  return total ? correct / total : 0;
}

const pct = (v) => `${(v * 100).toFixed(1)}%`;

function renderComparison() {
  if (!regModel && !clsModel) return;
  $('comparisonInfo').textContent =
    `Os dois modelos são avaliados nos mesmos ${valRows.length} pedidos de validação ` +
    '(nunca usados no treino).';

  const realBands = valRows.map((r) => r.band);
  let regMinutes = null, regBands = null, regCm = null;
  let clsProbs = null, clsBands = null, clsCm = null;

  if (regModel) {
    regMinutes = predictMinutes(valRows);
    regBands = regMinutes.map(minutesToBand);
    regCm = confusionMatrix(realBands, regBands);
    const mae = valRows.reduce((s, r, i) => s + Math.abs(r.time - regMinutes[i]), 0) / valRows.length;
    $('summaryReg').innerHTML =
      `<h3>Regressão</h3>` +
      `<p>MAE: <span class="big">${mae.toFixed(2)} min</span></p>` +
      `<p>Acerto de faixa (tempo previsto → faixa): <span class="big">${pct(accuracyFromMatrix(regCm))}</span></p>`;
    renderConfusion($('cmReg'), regCm, 'Regressão (convertida em faixa)');
  }

  if (clsModel) {
    clsProbs = predictBandProbs(valRows);
    clsBands = clsProbs.map((p) => bandCategories[argMax(p)]);
    clsCm = confusionMatrix(realBands, clsBands);
    $('summaryCls').innerHTML =
      `<h3>Classificação</h3>` +
      `<p>Accuracy: <span class="big">${pct(accuracyFromMatrix(clsCm))}</span></p>`;
    renderConfusion($('cmCls'), clsCm, 'Classificação');
  }

  // Accuracy por faixa real: dos pedidos que REALMENTE eram da faixa X,
  // quantos % cada modelo colocou em X (diagonal / total da linha).
  const perBand = bandCategories.map((band, i) => {
    const count = realBands.filter((b) => b === band).length;
    const cell = (cm) => (cm && count ? pct(cm[i][i] / count) : '—');
    const warn = count < SMALL_BAND_WARNING ? ' ⚠' : '';
    return [band, `${count}${warn}`, cell(regCm), cell(clsCm)];
  });
  renderTable($('perBandTable'),
    ['Faixa real', 'Pedidos na validação', 'Regressão', 'Classificação'], perBand);
  if (perBand.some((r) => r[1].includes('⚠'))) {
    $('perBandTable').insertAdjacentHTML('beforeend',
      `<p class="warning">⚠ Menos de ${SMALL_BAND_WARNING} pedidos na validação: ` +
      'a accuracy dessa faixa é pouco confiável (cada pedido vale muitos pontos percentuais).</p>');
  }

  // Tabela de exemplos
  const examples = valRows.slice(0, 15).map((r, i) => {
    const probs = clsProbs ? clsProbs[i] : null;
    const best = probs ? argMax(probs) : -1;
    return [
      r.flavors,
      r.distance.toFixed(1),
      r.weather,
      r.time.toFixed(1),
      r.band,
      regMinutes ? regMinutes[i].toFixed(1) : '—',
      regBands ? markHit(regBands[i], r.band) : '—',
      probs ? markHit(bandCategories[best], r.band) : '—',
      probs ? pct(probs[best]) : '—',
    ];
  });
  renderTable($('examplesTable'),
    ['Sabores', 'Km', 'Clima', 'Real (min)', 'Faixa real',
      'Regressão (min)', 'Regressão → faixa', 'Classificação', 'Prob.'],
    examples);
}

/** Marca em verde/vermelho se a faixa prevista bate com a real. */
function markHit(predicted, real) {
  return `<span class="${predicted === real ? 'hit' : 'miss'}">${predicted}</span>`;
}


// =====================================================================
//  SIMULAÇÃO — um pedido novo, os dois modelos lado a lado
// =====================================================================

function predictOrder(event) {
  event.preventDefault();
  if (!normParams || (!regModel && !clsModel)) return;

  const order = {
    flavors: parseFloat($('inFlavors').value),
    distance: parseFloat($('inDistance').value),
    weather: $('inWeather').value,
  };
  if (!Number.isFinite(order.distance)) {
    $('predictWarning').textContent = 'Informe uma distância válida.';
    return;
  }

  // Regressão: minutos
  if (regModel) {
    const [minutes] = predictMinutes([order]);
    $('predictResultReg').innerHTML =
      `<p class="result">${minutes.toFixed(1)} min</p>` +
      `<p class="muted">equivale à faixa ${minutesToBand(minutes)}</p>`;
  } else {
    $('predictResultReg').innerHTML = '<p class="muted">Modelo não treinado.</p>';
  }

  // Classificação: probabilidade de cada faixa
  if (clsModel) {
    const [probs] = predictBandProbs([order]);
    const best = argMax(probs);
    $('predictResultCls').innerHTML = bandCategories.map((band, i) => `
      <div class="bar-row${i === best ? ' top' : ''}">
        <span class="bar-label">${band}</span>
        <div class="bar"><div class="bar-fill" style="width:${(probs[i] * 100).toFixed(1)}%"></div></div>
        <span class="bar-value">${pct(probs[i])}</span>
      </div>`).join('');
  } else {
    $('predictResultCls').innerHTML = '<p class="muted">Modelo não treinado.</p>';
  }

  // As redes só "conhecem" o intervalo visto no treino. Fora dele, o
  // valor é cortado em 0 ou 1 (clip) e a previsão fica menos confiável.
  const warnings = [];
  const { distance, flavors } = normParams;
  if (order.distance < distance.min || order.distance > distance.max) {
    warnings.push(`distância fora do intervalo de treino (${distance.min}–${distance.max} km)`);
  }
  if (order.flavors < flavors.min || order.flavors > flavors.max) {
    warnings.push(`sabores fora do intervalo de treino (${flavors.min}–${flavors.max})`);
  }
  $('predictWarning').textContent = warnings.length
    ? `⚠ Atenção: ${warnings.join('; ')}. Previsão menos confiável.`
    : '';
}


// =====================================================================
//  Interface: utilidades e eventos
// =====================================================================

/** Monta uma tabela HTML simples. */
function renderTable(container, headers, rows) {
  const head = `<tr>${headers.map((h) => `<th>${h}</th>`).join('')}</tr>`;
  const body = rows
    .map((row) => `<tr>${row.map((c) => `<td>${c}</td>`).join('')}</tr>`)
    .join('');
  container.innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

/** Desenha a matriz de confusão com a diagonal (acertos) destacada. */
function renderConfusion(container, matrix, title) {
  const head = `<tr><th>Real ↓ / Prevista →</th>${bandCategories.map((b) => `<th>${b}</th>`).join('')}</tr>`;
  const body = matrix.map((row, i) => `<tr><th>${bandCategories[i]}</th>${row
    .map((v, j) => `<td class="${i === j ? 'cm-diag' : v > 0 ? 'cm-off' : ''}">${v}</td>`)
    .join('')}</tr>`).join('');
  container.innerHTML =
    `<h3>Matriz de confusão — ${title}</h3>` +
    `<div class="table-wrap"><table class="cm"><thead>${head}</thead><tbody>${body}</tbody></table></div>`;
}

function setBusy(value) {
  busy = value;
  updateButtons();
}

function updateButtons() {
  const hasData = allRows.length >= 10;
  $('trainRegBtn').disabled = busy || !hasData;
  $('trainClsBtn').disabled = busy || !hasData;
  $('resplitBtn').disabled = busy || !hasData;
  $('predictBtn').disabled = busy || (!regModel && !clsModel);
}

/** Ao escolher o arquivo: lê, interpreta, sorteia a divisão e mostra a prévia. */
$('csvInput').addEventListener('change', (event) => {
  const file = event.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = () => {
    try {
      allRows = parseCsv(reader.result);
      bandCategories = extractBands(allRows);
    } catch (err) {
      allRows = [];
      $('dataInfo').textContent = `Erro: ${err.message}`;
      updateButtons();
      return;
    }

    $('dataInfo').textContent =
      `${file.name}: ${allRows.length} pedidos válidos. ` +
      `Faixas encontradas: ${bandCategories.join(', ')}. Prévia das 10 primeiras linhas:`;
    renderTable(
      $('previewTable'),
      ['Sabores', 'Km', 'Clima', 'Tempo (min)', 'Faixa'],
      allRows.slice(0, 10).map((r) => [r.flavors, r.distance, r.weather, r.time, r.band])
    );
    if (allRows.length >= 10) prepareSplit();
    else updateButtons();
  };
  reader.readAsText(file);
});

$('trainRegBtn').addEventListener('click', () => {
  trainRegression().catch((err) => { $('statusReg').textContent = `Erro no treino: ${err.message}`; });
});

$('trainClsBtn').addEventListener('click', () => {
  trainClassification().catch((err) => { $('statusCls').textContent = `Erro no treino: ${err.message}`; });
});

$('resplitBtn').addEventListener('click', prepareSplit);

$('predictForm').addEventListener('submit', predictOrder);
