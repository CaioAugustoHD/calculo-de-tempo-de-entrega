// =====================================================================
//  MÉTRICAS — funções puras sobre as previsões devolvidas pelo worker
// =====================================================================

import { parseBand } from './data.js';

/** Índice do maior valor (a faixa mais provável). */
export function argMax(values) {
  return values.reduce((best, v, i) => (v > values[best] ? i : best), 0);
}

/**
 * Converte minutos previstos pela regressão em faixa, para comparar com
 * a classificação. Usa só os limites escritos nos rótulos ("10-20").
 * Intervalo [início, fim): nos dados, 20.0 min está rotulado como 20-30.
 * Abaixo da primeira faixa → primeira; acima da última → última.
 */
export function minutesToBand(minutes, bands) {
  for (const band of bands) {
    if (minutes < parseBand(band).hi) return band;
  }
  return bands[bands.length - 1];
}

/** Ponto médio de uma faixa: "30-40" → 35. Usado na curva da classificação. */
export function bandMidpoint(band) {
  const { lo, hi } = parseBand(band);
  return (lo + hi) / 2;
}

/** Matriz de confusão: linhas = faixa real, colunas = faixa prevista. */
export function confusionMatrix(realBands, predictedBands, bands) {
  const index = Object.fromEntries(bands.map((b, i) => [b, i]));
  const matrix = bands.map(() => bands.map(() => 0));
  realBands.forEach((real, i) => { matrix[index[real]][index[predictedBands[i]]] += 1; });
  return matrix;
}

/** Accuracy geral = soma da diagonal / total. */
export function accuracyFromMatrix(matrix) {
  const total = matrix.flat().reduce((a, b) => a + b, 0);
  const correct = matrix.reduce((sum, row, i) => sum + row[i], 0);
  return total ? correct / total : 0;
}

/** Erro absoluto médio, em minutos. */
export function meanAbsoluteError(realMinutes, predictedMinutes) {
  const total = realMinutes.reduce((s, v, i) => s + Math.abs(v - predictedMinutes[i]), 0);
  return total / realMinutes.length;
}

export const pct = (v) => `${(v * 100).toFixed(1)}%`;
