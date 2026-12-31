import { describe, expect, it } from "vitest";
import { rows, testRows } from "@/core/customers";
import { layout } from "@/core/layout";
import { confusion, histogram, models } from "@/core/results";

describe("data", () => {
  it("covers the cleaned dataset and its 80/10/10 split", () => {
    expect(rows).toHaveLength(7032);
    expect([0, 1, 2].map((s) => rows.filter((r) => r.split === s).length)).toEqual([5626, 703, 703]);
  });
});

describe("results", () => {
  it("rebuilds the exact F1 score the Python code reported", () => {
    for (const m of models) {
      const [caught, missed, falseAlarms, cleared] = confusion(m);
      expect(caught + missed + falseAlarms + cleared).toBe(testRows.length);
      expect(((2 * caught) / (2 * caught + missed + falseAlarms)).toFixed(4)).toBe(m.metrics["F1-Score"]);
    }
  });
  it("matches the logistic regression figures in the README", () => {
    const lr = models.find((m) => m.id === "lr")!;
    expect(lr.metrics).toMatchObject({ Accuracy: "0.7952", "F1-Score": "0.5472", "Cost (J)": "0.4173" });
  });
  it("puts every customer in the histogram", () => {
    for (const m of models) {
      const bins = histogram(m);
      expect(bins.reduce((s, b) => s + b.left, 0)).toBeCloseTo(1);
      expect(bins.reduce((s, b) => s + b.stayed, 0)).toBeCloseTo(1);
    }
  });
});

describe("dot layout", () => {
  it("keeps every dot on the canvas, wide or narrow", () => {
    for (const [w, h] of [[800, 600], [330, 400]]) {
      const { points } = layout(rows, (i) => rows[i].split, 3, w, h);
      for (let i = 0; i < points.length; i += 2) {
        expect(points[i] >= 0 && points[i] <= w).toBe(true);
        expect(points[i + 1] >= 0 && points[i + 1] <= h).toBe(true);
      }
    }
  });
});
