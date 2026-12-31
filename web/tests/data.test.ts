import { describe, expect, it } from "vitest";
import { churnRate, heatmap, isHotspot, rows } from "@/core/customers";
import { actual, best, curve, evaluate, models } from "@/core/evaluation";
import { layout } from "@/core/layout";

const offer = { cost: 50, saveRate: 0.3 };

describe("customers", () => {
  it("covers the cleaned dataset", () => {
    expect(churnRate(rows)).toMatchObject({ n: 7032, churned: 1869 });
    expect(rows.every((r) => r.band >= 0)).toBe(true);
  });
  it("finds the hotspot", () => {
    expect(churnRate(rows.filter(isHotspot))).toMatchObject({ n: 916, churned: 643 });
  });
  it("counts everyone exactly once in the heatmap", () => {
    expect(heatmap(null).flat().reduce((s, c) => s + c.n, 0)).toBe(7032);
    const byInternet = [0, 1, 2].flatMap((i) => heatmap(i).flat());
    expect(byInternet.reduce((s, c) => s + c.n, 0)).toBe(7032);
  });
});

describe("evaluation", () => {
  it("reproduces the F1 scores computed in Python", () => {
    for (const m of models) {
      expect(evaluate(m.probs, m.threshold, offer).f1).toBeCloseTo(m.f1, 2);
      expect(evaluate(m.probs, m.fixedThreshold, offer).f1).toBeCloseTo(m.f1Fixed, 2);
    }
  });
  it("accounts for every customer at every threshold", () => {
    for (const o of curve(models[2].probs, offer))
      expect(o.caught + o.missed + o.falseAlarms + o.leftAlone).toBe(actual.length);
  });
  it("picks the most profitable threshold", () => {
    const outcomes = curve(models[2].probs, offer);
    expect(best(outcomes).net).toBe(Math.max(...outcomes.map((o) => o.net)));
  });
});

describe("dot layout", () => {
  it("keeps every dot on the canvas, wide or narrow", () => {
    for (const [w, h] of [[800, 600], [360, 420]]) {
      const { points } = layout(rows, (r) => r.band, 7, w, h, true);
      for (let i = 0; i < points.length; i += 2) {
        expect(points[i] >= 0 && points[i] <= w).toBe(true);
        expect(points[i + 1] >= 0 && points[i + 1] <= h).toBe(true);
      }
    }
  });
});
