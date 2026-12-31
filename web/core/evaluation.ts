import raw from "@/data/evaluation.json";

export type ModelId = "lr" | "nn" | "xgb";
export type Model = Omit<(typeof raw.models)[number], "id"> & { id: ModelId };

export const models = raw.models as Model[];
export const actual = Array.from(raw.churned, (c) => c === "1");
export const f1Gap = raw.gap as [low: number, high: number];
const monthly = raw.monthly;

export interface Offer {
  /** Dollars spent on each customer we contact. */
  cost: number;
  /** Share of real churners who accept and stay, 0 to 1. */
  saveRate: number;
}

export interface Outcome {
  threshold: number;
  caught: number;
  missed: number;
  falseAlarms: number;
  leftAlone: number;
  precision: number;
  recall: number;
  f1: number;
  /** A year of bills from the customers saved, minus the cost of every offer. */
  net: number;
}

export function evaluate(probs: number[], threshold: number, offer: Offer): Outcome {
  let caught = 0, missed = 0, falseAlarms = 0, leftAlone = 0, savedBills = 0;
  probs.forEach((p, i) => {
    if (p >= threshold) {
      if (actual[i]) {
        caught++;
        savedBills += monthly[i] * 12;
      } else falseAlarms++;
    } else if (actual[i]) missed++;
    else leftAlone++;
  });
  const flagged = caught + falseAlarms;
  return {
    threshold, caught, missed, falseAlarms, leftAlone,
    precision: flagged ? caught / flagged : 0,
    recall: caught / (caught + missed),
    f1: (2 * caught) / (2 * caught + falseAlarms + missed),
    net: savedBills * offer.saveRate - flagged * offer.cost,
  };
}

export const THRESHOLDS = Array.from({ length: 95 }, (_, i) => (i + 1) / 100);

export const curve = (probs: number[], offer: Offer): Outcome[] =>
  THRESHOLDS.map((t) => evaluate(probs, t, offer));

export const best = (outcomes: Outcome[]): Outcome =>
  outcomes.reduce((a, b) => (b.net > a.net ? b : a));
