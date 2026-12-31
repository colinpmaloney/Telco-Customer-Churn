import { describe, expect, it } from "vitest";
import { testCustomers } from "@/core/customers";
import { MODEL_THRESHOLD, engineer, normalize, predict } from "@/core/model";
import { models } from "@/core/results";

const xgb = models.find((m) => m.id === "xgb")!;

describe("XGBoost in TypeScript", () => {
  it("matches Python on every test customer", () => {
    expect(testCustomers).toHaveLength(703);
    testCustomers.forEach((c, i) => expect(Math.abs(predict(c) - xgb.probs[i])).toBeLessThan(2e-5));
  });
  it("uses the threshold the Python sweep picked", () => {
    expect(MODEL_THRESHOLD).toBe(xgb.threshold);
  });
  it("scores a cleaned customer the same as the original", () => {
    for (const c of testCustomers) expect(predict(normalize(c))).toBe(predict(c));
  });
  it("flags high risk by the rule in data_processing.py", () => {
    const c = { ...testCustomers[0], MonthlyCharges: 70, tenure: 12, Contract: "Month-to-month",
      InternetService: "Fiber optic", PhoneService: "Yes" } as const;
    expect(engineer(c).IsHighRisk).toBe(1);
    expect(engineer({ ...c, tenure: 13 }).IsHighRisk).toBe(0);
    expect(engineer({ ...c, Contract: "Two year" }).IsHighRisk).toBe(0);
  });
});
