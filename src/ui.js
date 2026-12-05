// =====================================================================
//  INTERFACE — funções que só desenham (não sabem nada de TensorFlow)
// =====================================================================

import { pct } from './metrics.js';

export const $ = (id) => document.getElementById(id);

// Cores das séries (paleta categórica validada para daltonismo, em ordem
// fixa: a mesma série tem sempre a mesma cor).
export const SERIES_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600'];
const REFERENCE_COLOR = '#8a8a8a'; // linha de referência (neutra, não é uma série)

/** Monta uma tabela HTML simples. */
export function renderTable(container, headers, rows) {
  const head = `<tr>${headers.map((h) => `<th>${h}</th>`).join('')}</tr>`;
  const body = rows
    .map((row) => `<tr>${row.map((c) => `<td>${c}</td>`).join('')}</tr>`)
    .join('');
  container.innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

/** Desenha a matriz de confusão com a diagonal (acertos) destacada. */
export function renderConfusion(container, matrix, title, bands) {
  const head = `<tr><th>Real ↓ / Prevista →</th>${bands.map((b) => `<th>${b}</th>`).join('')}</tr>`;
  const body = matrix.map((row, i) => `<tr><th>${bands[i]}</th>${row
    .map((v, j) => `<td class="${i === j ? 'cm-diag' : v > 0 ? 'cm-off' : ''}">${v}</td>`)
    .join('')}</tr>`).join('');
  container.innerHTML =
    `<h3>Matriz de confusão — ${title}</h3>` +
    `<div class="table-wrap"><table class="cm"><thead>${head}</thead><tbody>${body}</tbody></table></div>`;
}

/** Marca em verde/vermelho se a faixa prevista bate com a real. */
export function markHit(predicted, real) {
  return `<span class="${predicted === real ? 'hit' : 'miss'}">${predicted}</span>`;
}

/** Barras de probabilidade por faixa, com a mais provável destacada. */
export function renderProbBars(container, bands, probs, best) {
  container.innerHTML = bands.map((band, i) => `
    <div class="bar-row${i === best ? ' top' : ''}">
      <span class="bar-label">${band}</span>
      <div class="bar"><div class="bar-fill" style="width:${(probs[i] * 100).toFixed(1)}%"></div></div>
      <span class="bar-value">${pct(probs[i])}</span>
    </div>`).join('');
}

/**
 * Gráfico de loss × época. O treino roda no worker (sem acesso à página),
 * então a página guarda os logs de cada época e redesenha o gráfico.
 */
export function renderLossChart(container, history) {
  const toPoints = (key) => history.map((logs, epoch) => ({ x: epoch + 1, y: logs[key] }));
  tfvis.render.linechart(
    container,
    { values: [toPoints('loss'), toPoints('val_loss')], series: ['loss', 'val_loss'] },
    { xLabel: 'Época', yLabel: 'Loss', height: 240, seriesColors: SERIES_COLORS.slice(0, 2) }
  );
}

/**
 * Curva de previsão em SVG próprio.
 * (O tfvis.render.linechart da versão 1.5.1 usa a POSIÇÃO no array como
 * eixo x e ignora o x informado — serve para "loss × época", mas não
 * para "minutos × km".)
 *
 *   series: [{ name, points: [{ x, y, label }] }]   label = texto do tooltip
 *   limitKm: fim do intervalo de treino (linha vertical tracejada)
 */
export function renderCurveChart(container, series, { yLabel, limitKm }) {
  const width = Math.max(300, container.clientWidth || 400);
  const height = 300;
  const m = { top: 20, right: 16, bottom: 40, left: 48 };
  const plotW = width - m.left - m.right;
  const plotH = height - m.top - m.bottom;

  const xs = series[0].points.map((p) => p.x);
  const allY = series.flatMap((s) => s.points.map((p) => p.y));
  const xMax = xs[xs.length - 1];
  const yMin = Math.floor(Math.min(...allY) / 10) * 10;
  const yMax = Math.ceil(Math.max(...allY) / 10) * 10;
  const sx = (x) => m.left + (x / xMax) * plotW;
  const sy = (y) => m.top + plotH - ((y - yMin) / (yMax - yMin || 1)) * plotH;

  // Grade horizontal (a cada 10 min) e marcas do eixo x (a cada 2 km)
  const yTicks = [];
  for (let y = yMin; y <= yMax; y += 10) yTicks.push(y);
  const xTicks = [];
  for (let x = 0; x <= xMax; x += 2) xTicks.push(x);

  const grid = yTicks.map((y) => `
    <line x1="${m.left}" x2="${m.left + plotW}" y1="${sy(y)}" y2="${sy(y)}" class="chart-grid"/>
    <text x="${m.left - 6}" y="${sy(y)}" class="chart-tick" text-anchor="end" dominant-baseline="middle">${y}</text>`).join('');
  const xAxis = xTicks.map((x) => `
    <text x="${sx(x)}" y="${m.top + plotH + 16}" class="chart-tick" text-anchor="middle">${x}</text>`).join('');

  const lines = series.map((s, i) => {
    const d = s.points.map((p, j) => `${j ? 'L' : 'M'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join('');
    return `<path d="${d}" fill="none" stroke="${SERIES_COLORS[i]}" stroke-width="2" stroke-linejoin="round"/>`;
  }).join('');

  const limitX = sx(limitKm);
  const limit = `
    <line x1="${limitX}" x2="${limitX}" y1="${m.top}" y2="${m.top + plotH}" stroke="${REFERENCE_COLOR}" stroke-width="1.5" stroke-dasharray="4 4"/>
    <text x="${limitX - 4}" y="${m.top - 6}" class="chart-tick" text-anchor="end">fim do treino (${limitKm} km)</text>`;

  const legend = series.map((s, i) =>
    `<span class="legend-item"><span class="legend-swatch" style="background:${SERIES_COLORS[i]}"></span>${s.name}</span>`).join('');

  container.innerHTML = `
    <div class="chart-legend">${legend}</div>
    <div class="chart-wrap">
      <svg width="${width}" height="${height}" role="img" aria-label="${yLabel} por distância">
        ${grid}
        <line x1="${m.left}" x2="${m.left + plotW}" y1="${m.top + plotH}" y2="${m.top + plotH}" class="chart-axis"/>
        ${xAxis}
        <text x="${m.left + plotW / 2}" y="${height - 4}" class="chart-label" text-anchor="middle">Distância (km)</text>
        <text transform="translate(12 ${m.top + plotH / 2}) rotate(-90)" class="chart-label" text-anchor="middle">${yLabel}</text>
        ${limit}
        ${lines}
        <line class="chart-crosshair" y1="${m.top}" y2="${m.top + plotH}" visibility="hidden"/>
        <rect class="chart-hit" x="${m.left}" y="${m.top}" width="${plotW}" height="${plotH}" fill="transparent"/>
      </svg>
      <div class="chart-tooltip" hidden></div>
    </div>`;

  // Hover: linha vertical + tooltip com o valor de cada série naquele km
  const svg = container.querySelector('svg');
  const crosshair = svg.querySelector('.chart-crosshair');
  const tooltip = container.querySelector('.chart-tooltip');
  const hit = svg.querySelector('.chart-hit');

  hit.addEventListener('mousemove', (event) => {
    const box = svg.getBoundingClientRect();
    const px = event.clientX - box.left;
    const x = ((px - m.left) / plotW) * xMax;
    const idx = Math.max(0, Math.min(xs.length - 1, Math.round((x / xMax) * (xs.length - 1))));
    const cx = sx(xs[idx]);
    crosshair.setAttribute('x1', cx);
    crosshair.setAttribute('x2', cx);
    crosshair.setAttribute('visibility', 'visible');
    tooltip.innerHTML =
      `<strong>${xs[idx].toFixed(1)} km</strong>${xs[idx] > limitKm ? ' <span class="muted">(fora do treino)</span>' : ''}` +
      series.map((s, i) => `<div><span class="legend-swatch" style="background:${SERIES_COLORS[i]}"></span>` +
        `${s.name}: <strong>${s.points[idx].label}</strong></div>`).join('');
    tooltip.hidden = false;
    const left = cx + 12 + tooltip.offsetWidth > width ? cx - 12 - tooltip.offsetWidth : cx + 12;
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${m.top}px`;
  });
  hit.addEventListener('mouseleave', () => {
    crosshair.setAttribute('visibility', 'hidden');
    tooltip.hidden = true;
  });
}
