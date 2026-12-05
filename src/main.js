// =====================================================================
//  Previsão de entrega com TensorFlow.js — dois modos
//    • REGRESSÃO     → prevê o tempo em minutos (um número contínuo)
//    • CLASSIFICAÇÃO → prevê a faixa de entrega (10-20, 20-30, ...)
//  Fluxo: DADOS → TENSORES → MODELO → TREINO → PREVISÃO
//
//  Importante: aqui NÃO existe nenhuma fórmula ou regra de negócio.
//  As redes recebem exemplos (entrada → resposta real) e ajustam seus
//  pesos sozinhas até errar o mínimo possível.
//
//  Onde está cada etapa:
//    src/data.js            1. ler o CSV e dividir treino/validação
//    src/preprocess.js      2. normalização (compartilhada com o worker)
//    src/trainingWorker.js  3. tensores, 5. treino, 6. previsão (TensorFlow)
//    src/models.js          4. arquitetura das redes
//    src/metrics.js         métricas da validação
//    src/ui.js              desenho de tabelas e gráficos
//    src/main.js            (este arquivo) estado da página e eventos
// =====================================================================

import { MIN_ROWS, SMALL_BAND_WARNING, WEATHER_CATEGORIES, EPOCHS, CURVE_STEP_KM, CURVE_OVERSHOOT } from './config.js';
import { parseCsv, extractBands, splitData } from './data.js';
import { computeNormParams } from './preprocess.js';
import {
  argMax, minutesToBand, bandMidpoint, confusionMatrix, accuracyFromMatrix, meanAbsoluteError, pct,
} from './metrics.js';
import {
  $, renderTable, renderConfusion, markHit, renderProbBars, renderLossChart, renderCurveChart,
} from './ui.js';
import { createWorkerClient } from './workerClient.js';

// ---------------------------------------------------------------------
//  Estado da página (os modelos em si ficam no worker)
// ---------------------------------------------------------------------
let allRows = [];        // todas as linhas válidas do CSV
let trainRows = [];      // 80% para treino      } MESMA divisão para os dois
let valRows = [];        // 20% para validação   } modelos (comparação justa)
let normParams = null;   // min/max aprendidos do TREINO
let bandCategories = []; // faixas encontradas nos dados, ordenadas
const trained = { reg: false, cls: false };
let busy = false;        // true enquanto o worker está treinando ou recebendo dados

const worker = createWorkerClient(new URL('./trainingWorker.js', import.meta.url));

const WEATHER_LABELS = { noite_limpa: 'noite limpa', chuva: 'chuva' };

const KINDS = {
  reg: { chart: 'lossChartReg', status: 'statusReg', metric: 'mae' },
  cls: { chart: 'lossChartCls', status: 'statusCls', metric: 'acc' }, // TF.js registra 'accuracy' como 'acc'
};


// =====================================================================
//  DIVISÃO TREINO/VALIDAÇÃO
// =====================================================================

/**
 * Sorteia a divisão treino/validação (uma vez por CSV, ou ao clicar em
 * "Novo sorteio"), calcula a normalização e envia tudo ao worker.
 * Os dois modelos dependem disso — por isso trocar a divisão descarta ambos.
 */
async function prepareSplit() {
  setBusy(true);
  try {
    const split = splitData(allRows);
    trainRows = split.train;
    valRows = split.val;
    normParams = computeNormParams(trainRows);
    trained.reg = false;
    trained.cls = false;

    await worker.call('setData', { trainRows, valRows, normParams, bandCategories });

    for (const id of ['lossChartReg', 'lossChartCls', 'statusReg', 'statusCls',
      'summaryReg', 'summaryCls', 'perBandTable', 'cmCls', 'cmReg', 'examplesTable',
      'predictResultReg', 'predictResultCls', 'predictWarning',
      'curveChartReg', 'curveChartCls', 'curveTable']) {
      $(id).innerHTML = '';
    }
    $('comparisonInfo').textContent = 'Treine pelo menos um modelo para ver os resultados.';
    $('curveInfo').textContent = 'Treine pelo menos um modelo para ver as curvas.';

    const valCounts = bandCategories.map((b) => `${b}: ${valRows.filter((r) => r.band === b).length}`);
    $('splitInfo').textContent =
      `Divisão atual: ${trainRows.length} treino / ${valRows.length} validação ` +
      `(validação por faixa → ${valCounts.join(' · ')}).`;
  } finally {
    setBusy(false);
  }
}


// =====================================================================
//  TREINO (executado no worker)
// =====================================================================

async function train(kind) {
  const { chart, status, metric } = KINDS[kind];
  const statusEl = $(status);
  const history = [];
  setBusy(true);
  trained[kind] = false;
  $(chart).innerHTML = '';
  statusEl.textContent = 'Iniciando treino no worker...';
  try {
    const { numTensors } = await worker.call('train', { kind }, (epoch, logs) => {
      history.push(logs);
      const val = logs[`val_${metric}`];
      statusEl.textContent =
        `Época ${epoch + 1}/${EPOCHS} — loss ${logs.loss.toFixed(4)} · ` +
        `val_loss ${logs.val_loss.toFixed(4)}` +
        (val !== undefined ? ` · val_${metric} ${val.toFixed(3)}` : '');
      renderLossChart($(chart), history);
    });
    trained[kind] = true;
    statusEl.textContent += ` — concluído ✔ (tensores no worker: ${numTensors})`;
  } catch (err) {
    statusEl.textContent = `Erro no treino: ${err.message}`;
  } finally {
    setBusy(false);
  }
  if (trained[kind]) {
    await renderComparison();
    await renderCurves();
  }
}


// =====================================================================
//  VALIDAÇÃO — comparar os dois modelos no MESMO conjunto
// =====================================================================

async function renderComparison() {
  if (!trained.reg && !trained.cls) return;
  $('comparisonInfo').textContent =
    `Os dois modelos são avaliados nos mesmos ${valRows.length} pedidos de validação ` +
    '(nunca usados no treino).';

  // Uma única ida ao worker: os dois modelos preveem todos os pedidos de validação
  const { minutes: regMinutes, probs: clsProbs } = await worker.call('predict', { rows: valRows });

  const realBands = valRows.map((r) => r.band);
  let regBands = null, regCm = null, clsBands = null, clsCm = null;

  if (regMinutes) {
    regBands = regMinutes.map((m) => minutesToBand(m, bandCategories));
    regCm = confusionMatrix(realBands, regBands, bandCategories);
    const mae = meanAbsoluteError(valRows.map((r) => r.time), regMinutes);
    $('summaryReg').innerHTML =
      `<h3>Regressão</h3>` +
      `<p>MAE: <span class="big">${mae.toFixed(2)} min</span></p>` +
      `<p>Acerto de faixa (tempo previsto → faixa): <span class="big">${pct(accuracyFromMatrix(regCm))}</span></p>`;
    renderConfusion($('cmReg'), regCm, 'Regressão (convertida em faixa)', bandCategories);
  }

  if (clsProbs) {
    clsBands = clsProbs.map((p) => bandCategories[argMax(p)]);
    clsCm = confusionMatrix(realBands, clsBands, bandCategories);
    $('summaryCls').innerHTML =
      `<h3>Classificação</h3>` +
      `<p>Accuracy: <span class="big">${pct(accuracyFromMatrix(clsCm))}</span></p>`;
    renderConfusion($('cmCls'), clsCm, 'Classificação', bandCategories);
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


// =====================================================================
//  CURVA — previsão em lote sobre uma grade de distâncias
// =====================================================================
//  Em vez de prever um pedido por vez, montamos uma grade com centenas
//  de pedidos fictícios (cada distância × clima × sabores) e mandamos
//  TODOS numa única chamada de predict. É a mesma ideia do projeto de
//  e-commerce, que pontua todos os produtos de uma vez para ordenar.
//
//  O resultado mostra "como a rede enxerga" a distância:
//   • regressão     → uma curva contínua;
//   • classificação → degraus (ela só sabe responder faixas);
//   • depois do fim do treino a linha fica plana: o clip01 trava a
//     distância normalizada em 1, então 12 km e 20 km viram a mesma entrada.
// ---------------------------------------------------------------------

function buildCurveGrid() {
  const maxKm = normParams.distance.max * CURVE_OVERSHOOT;
  const steps = Math.round(maxKm / CURVE_STEP_KM);
  const distances = Array.from({ length: steps + 1 }, (_, i) => Number((i * CURVE_STEP_KM).toFixed(2)));

  const flavorValues = [...new Set([normParams.flavors.min, normParams.flavors.max])];
  const combos = [];
  for (const weather of WEATHER_CATEGORIES) {
    for (const flavors of flavorValues) {
      const flavorText = `${flavors} ${flavors === 1 ? 'sabor' : 'sabores'}`;
      combos.push({ weather, flavors, name: `${WEATHER_LABELS[weather]} · ${flavorText}` });
    }
  }
  const rows = combos.flatMap((c) =>
    distances.map((distance) => ({ flavors: c.flavors, distance, weather: c.weather })));
  return { distances, combos, rows, maxKm };
}

async function renderCurves() {
  if (!trained.reg && !trained.cls) return;
  const { distances, combos, rows, maxKm } = buildCurveGrid();
  const { minutes, probs } = await worker.call('predict', { rows });
  const n = distances.length;
  const limitKm = normParams.distance.max;

  $('curveInfo').textContent =
    `${rows.length} pedidos fictícios (${n} distâncias × ${combos.length} combinações) ` +
    'previstos numa única chamada de predict.';

  // Valor de cada série em cada ponto da grade
  const regValue = (ci, di) => minutes[ci * n + di];
  const clsBand = (ci, di) => bandCategories[argMax(probs[ci * n + di])];

  const toSeries = (valueAt, labelAt) => combos.map((c, ci) => ({
    name: c.name,
    points: distances.map((x, di) => ({ x, y: valueAt(ci, di), label: labelAt(ci, di) })),
  }));

  if (minutes) {
    renderCurveChart($('curveChartReg'),
      toSeries(regValue, (ci, di) => `${regValue(ci, di).toFixed(1)} min`),
      { yLabel: 'Minutos previstos', limitKm });
  } else {
    $('curveChartReg').innerHTML = '<p class="muted">Modelo não treinado.</p>';
  }
  if (probs) {
    // A classificação não dá minutos: desenhamos o meio da faixa escolhida
    renderCurveChart($('curveChartCls'),
      toSeries((ci, di) => bandMidpoint(clsBand(ci, di)), clsBand),
      { yLabel: 'Meio da faixa prevista (min)', limitKm });
  } else {
    $('curveChartCls').innerHTML = '<p class="muted">Modelo não treinado.</p>';
  }

  // Tabela com os mesmos números (para ler os valores sem depender das cores)
  const sampleKm = [];
  for (let km = 1; km <= maxKm; km += 2) sampleKm.push(km);
  const tableRows = combos.map((c, ci) => [
    c.name,
    ...sampleKm.map((km) => {
      const di = Math.round(km / CURVE_STEP_KM);
      const parts = [];
      if (minutes) parts.push(`${regValue(ci, di).toFixed(1)} min`);
      if (probs) parts.push(clsBand(ci, di));
      return parts.join(' · ');
    }),
  ]);
  renderTable($('curveTable'),
    ['Clima · sabores', ...sampleKm.map((km) => `${km} km${km > limitKm ? ' ⚠' : ''}`)],
    tableRows);
  if (sampleKm.some((km) => km > limitKm)) {
    $('curveTable').insertAdjacentHTML('beforeend',
      `<p class="muted">⚠ Distância maior que a maior do treino (${limitKm} km): ` +
      'a rede recebe a mesma entrada que no limite, por isso o valor não muda.</p>');
  }
}


// =====================================================================
//  SIMULAÇÃO — um pedido novo, os dois modelos lado a lado
// =====================================================================

async function predictOrder(event) {
  event.preventDefault();
  if (!normParams || (!trained.reg && !trained.cls)) return;

  const order = {
    flavors: parseFloat($('inFlavors').value),
    distance: parseFloat($('inDistance').value),
    weather: $('inWeather').value,
  };
  if (!Number.isFinite(order.distance)) {
    $('predictWarning').textContent = 'Informe uma distância válida.';
    return;
  }

  const { minutes, probs } = await worker.call('predict', { rows: [order] });

  // Regressão: minutos
  if (minutes) {
    const [m] = minutes;
    $('predictResultReg').innerHTML =
      `<p class="result">${m.toFixed(1)} min</p>` +
      `<p class="muted">equivale à faixa ${minutesToBand(m, bandCategories)}</p>`;
  } else {
    $('predictResultReg').innerHTML = '<p class="muted">Modelo não treinado.</p>';
  }

  // Classificação: probabilidade de cada faixa
  if (probs) {
    const [p] = probs;
    renderProbBars($('predictResultCls'), bandCategories, p, argMax(p));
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
//  Botões e eventos
// =====================================================================

function setBusy(value) {
  busy = value;
  updateButtons();
}

function updateButtons() {
  const hasData = allRows.length >= MIN_ROWS;
  // Trocar o CSV durante um treino mudaria os dados no meio do model.fit
  $('csvInput').disabled = busy;
  $('trainRegBtn').disabled = busy || !hasData;
  $('trainClsBtn').disabled = busy || !hasData;
  $('resplitBtn').disabled = busy || !hasData;
  $('predictBtn').disabled = busy || (!trained.reg && !trained.cls);
}

/** Ao escolher o arquivo: lê, interpreta, sorteia a divisão e mostra a prévia. */
$('csvInput').addEventListener('change', (event) => {
  const file = event.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = async () => {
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
    if (allRows.length >= MIN_ROWS) await runSafely(prepareSplit, $('splitInfo'));
    else updateButtons();
  };
  reader.readAsText(file);
});

/** Executa uma ação e mostra o erro (ex.: worker não carregou) em vez de falhar em silêncio. */
async function runSafely(action, errorEl) {
  try {
    await action();
  } catch (err) {
    errorEl.textContent = `Erro: ${err.message}`;
  }
}

$('trainRegBtn').addEventListener('click', () => runSafely(() => train('reg'), $('statusReg')));
$('trainClsBtn').addEventListener('click', () => runSafely(() => train('cls'), $('statusCls')));
$('resplitBtn').addEventListener('click', () => runSafely(prepareSplit, $('splitInfo')));
$('predictForm').addEventListener('submit', (event) =>
  runSafely(() => predictOrder(event), $('predictWarning')));
