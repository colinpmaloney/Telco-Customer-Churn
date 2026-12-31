import { describe, expect, it } from "vitest";
import golden from "./golden.json";
import { monthlyBill, predict, predictBilled, whatIfs, type BilledCustomer, type Customer } from "@/core/model";

const newFiber: Customer = {
  gender: "Female", SeniorCitizen: 0, Partner: "No", Dependents: "No", tenure: 2,
  PhoneService: "Yes", MultipleLines: "No", OnlineSecurity: "No", OnlineBackup: "No",
  DeviceProtection: "No", TechSupport: "No", StreamingTV: "No", StreamingMovies: "No",
  InternetService: "Fiber optic", Contract: "Month-to-month", PaperlessBilling: "Yes",
  PaymentMethod: "Electronic check",
};

describe("XGBoost port", () => {
  it("matches Python on every held-out customer", () => {
    expect(golden).toHaveLength(703);
    for (const { input, p } of golden)
      expect(Math.abs(predictBilled(input as BilledCustomer) - p)).toBeLessThan(1e-5);
  });
});

describe("simulator", () => {
  it("prices a plan close to the real dataset", () => {
    const errors = golden.map(({ input }) =>
      Math.abs(monthlyBill(input as BilledCustomer) - input.MonthlyCharges));
    expect(errors.reduce((a, b) => a + b) / errors.length).toBeLessThan(1.5);
  });
  it("ranks what-ifs best first and reports the true change", () => {
    const list = whatIfs(newFiber);
    expect(list.length).toBeGreaterThan(4);
    expect(list.map((w) => w.delta)).toEqual(list.map((w) => w.delta).toSorted((a, b) => a - b));
    for (const w of list)
      expect(predict({ ...newFiber, ...w.patch })).toBeCloseTo(predict(newFiber) + w.delta, 10);
  });
  it("offers no internet add-ons to a phone-only customer", () => {
    const labels = whatIfs({ ...newFiber, InternetService: "No" }).map((w) => w.label);
    expect(labels.some((l) => /online|tech support|DSL/.test(l))).toBe(false);
  });
});
