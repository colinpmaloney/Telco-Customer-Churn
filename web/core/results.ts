import raw from "@/data/results.json";
import { testRows } from "./customers";

export type ModelId = "lr" | "nn" | "xgb";
export interface Model {
  id: ModelId;
  name: string;
  threshold: number;
  metrics: Partial<Record<string, string>>;
  probs: number[];
}

export const models = raw.models as unknown as Model[];

/** Cells of the confusion matrix, in reading order. */
export const CELLS = ["Left, flagged", "Left, missed", "Stayed, flagged", "Stayed, cleared"] as const;

export const cellOf = (m: Model, i: number): number =>
  (testRows[i].churned ? 0 : 2) + (m.probs[i] >= m.threshold ? 0 : 1);

export function confusion(m: Model): [caught: number, missed: number, falseAlarms: number, cleared: number] {
  const n: [number, number, number, number] = [0, 0, 0, 0];
  m.probs.forEach((_, i) => n[cellOf(m, i)]++);
  return n;
}

export const BINS = 20;

/** Share of each group whose score lands in each bin, like the README's confidence plots. */
export function histogram(m: Model): { left: number; stayed: number }[] {
  const totals = { left: testRows.filter((r) => r.churned).length, stayed: 0 };
  totals.stayed = testRows.length - totals.left;
  const bins = Array.from({ length: BINS }, () => ({ left: 0, stayed: 0 }));
  m.probs.forEach((p, i) => {
    const key = testRows[i].churned ? "left" : "stayed";
    bins[Math.min(Math.floor(p * BINS), BINS - 1)][key] += 1 / totals[key];
  });
  return bins;
}

/** "Churn-128-64-d0.05" becomes "128-64, dropout 0.05". */
export const sweep = raw.sweep.map(({ name, f1 }) => {
  const [, layers, dropout] = name.match(/^Churn-(.+)-d([\d.]+)$/)!;
  return { id: name, name: `${layers}, ${Number(dropout) ? `dropout ${Number(dropout).toFixed(2)}` : "no dropout"}`, f1 };
});
