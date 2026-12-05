// =====================================================================
//  ETAPA 1 — DADOS: ler e interpretar o CSV, dividir treino/validação
// =====================================================================

import { WEATHER_CATEGORIES, TRAIN_RATIO } from './config.js';

/**
 * Converte o texto do CSV em uma lista de objetos.
 * As colunas são encontradas pelo NOME no cabeçalho, então a ordem
 * delas no arquivo não importa. A coluna "id" é ignorada, porque é só
 * um identificador e não ajuda a prever nada.
 */
export function parseCsv(text) {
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
export function parseBand(label) {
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
export function extractBands(rows) {
  const unique = [...new Set(rows.map((r) => r.band))];
  return unique.sort((a, b) => parseBand(a).lo - parseBand(b).lo);
}

/**
 * Embaralha uma cópia do array (algoritmo Fisher-Yates).
 * Embaralhar é essencial: se o CSV estiver ordenado de alguma forma,
 * o corte 80/20 sem shuffle daria à validação dados "diferentes" do treino.
 */
export function shuffle(array) {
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
export function splitData(rows) {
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
