import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { rows, testRows } from "@/core/customers";
import { layout } from "@/core/layout";
import { confusion, histogram, models, sweep } from "@/core/results";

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
  it("shows one score for the network that appears in both charts", () => {
    const nn = models.find((m) => m.id === "nn")!;
    expect(sweep).toHaveLength(14);
    expect(sweep.find((s) => s.id === nn.metrics.Model)!.f1.toFixed(4)).toBe(nn.metrics["F1-Score"]);
  });
  it("agrees with the tables in the README", () => {
    const readme = readFileSync(new URL("../../README.md", import.meta.url), "utf8");
    const row = (label: string) => readme.split("\n").find((l) => l.startsWith(`| ${label}`))!;
    for (const m of models) {
      expect(row("**F1-Score**")).toContain(m.metrics["F1-Score"]);
      expect(row("**Training Latency**")).toContain(m.metrics.Latency);
      expect(row("**Threshold**")).toContain(m.threshold.toFixed(2));
    }
    for (const s of sweep) expect(row(`\`${s.id}\``)).toContain(s.f1.toFixed(4));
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
