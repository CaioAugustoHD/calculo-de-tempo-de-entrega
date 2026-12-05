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
//
//  Este arquivo é puro JavaScript (sem TensorFlow): é usado tanto pela
//  página quanto pelo worker, garantindo o MESMO pré-processamento.
// ---------------------------------------------------------------------

import { WEATHER_CATEGORIES } from './config.js';

/** Calcula min e max de cada coluna numérica, usando só o treino. */
export function computeNormParams(rows) {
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
export function clip01(value) {
  return Math.min(1, Math.max(0, value));
}

/** Aplica min-max (já limitado a 0..1). Se min == max, evita divisão por zero. */
export function scale(value, { min, max }) {
  const range = max - min || 1;
  return clip01((value - min) / range);
}

/** Desfaz o min-max: converte a saída da rede (0..1) de volta para minutos. */
export function unscale(value, { min, max }) {
  return value * (max - min) + min;
}

/**
 * One-hot: cada categoria vira uma posição com 1 ou 0.
 *   clima: noite_limpa → [1, 0]   chuva → [0, 1]
 *   faixa: 10-20 → [1,0,0,0,0,0,0]   20-30 → [0,1,0,0,0,0,0] ...
 * Assim a rede não interpreta categorias como números ordenados.
 */
export function oneHot(value, categories) {
  return categories.map((c) => (c === value ? 1 : 0));
}

/**
 * Transforma um pedido em um vetor de 4 números que a rede entende:
 *   [sabores_norm, distancia_norm, clima_noite_limpa, clima_chuva]
 * É o MESMO pré-processamento para os dois modelos.
 */
export function normalizeRow(row, params) {
  return [
    scale(row.flavors, params.flavors),
    scale(row.distance, params.distance),
    ...oneHot(row.weather, WEATHER_CATEGORIES),
  ];
}
