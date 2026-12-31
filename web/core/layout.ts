/** Positions for the dot field: each group becomes one packed disc. */
import type { Row } from "./customers";

export interface Disc {
  x: number;
  y: number;
  r: number;
}

export interface Layout {
  /** x, y pairs, indexed like the rows. */
  points: Float32Array;
  discs: Disc[];
  spacing: number;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
const LABEL_SPACE = 46;

export function layout(
  rows: Row[],
  groupOf: (r: Row) => number,
  groupCount: number,
  width: number,
  height: number,
): Layout {
  const members: number[][] = Array.from({ length: groupCount }, () => []);
  rows.forEach((r, i) => members[groupOf(r)].push(i));
  // Churners sit in the middle, so the size of the core shows the churn rate.
  for (const m of members) m.sort((a, b) => Number(rows[b].churned) - Number(rows[a].churned));

  // Try every column count and keep the one that allows the largest dots.
  const largest = Math.sqrt(Math.max(...members.map((m) => m.length)));
  const labels = groupCount > 1 ? LABEL_SPACE : 0;
  let cols = 1, spacing = 0;
  for (let c = 1; c <= groupCount; c++) {
    const cellW = width / c;
    const cellH = height / Math.ceil(groupCount / c) - labels;
    const s = (Math.min(cellW, cellH) / 2 - 6) / largest;
    if (s > spacing) [cols, spacing] = [c, s];
  }
  const rowsCount = Math.ceil(groupCount / cols);
  const cellH = height / rowsCount;

  const points = new Float32Array(rows.length * 2);
  const discs = members.map((m, g) => {
    const row = Math.floor(g / cols);
    const inRow = row === rowsCount - 1 ? groupCount - row * cols : cols;
    const x = (width / inRow) * ((g % cols) + 0.5);
    const y = cellH * row + (cellH - labels) / 2;
    m.forEach((i, k) => {
      const r = spacing * Math.sqrt(k + 0.5);
      points[i * 2] = x + r * Math.cos(k * GOLDEN_ANGLE);
      points[i * 2 + 1] = y + r * Math.sin(k * GOLDEN_ANGLE);
    });
    return { x, y, r: spacing * Math.sqrt(m.length) };
  });
  return { points, discs, spacing };
}
