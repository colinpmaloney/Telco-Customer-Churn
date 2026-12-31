import raw from "@/data/customers.json";
import test from "@/data/test-customers.json";
import type { Customer } from "./model";

export const CONTRACTS = ["Month-to-month", "One year", "Two year"] as const;
export const INTERNETS = ["No internet", "DSL", "Fiber"] as const;

export interface Row {
  split: number;
  contract: number;
  internet: number;
  tenure: number;
  monthly: number;
  churned: boolean;
}

/** Every customer data_processing.py keeps, in its order. */
export const rows: Row[] = raw.tenure.map((tenure, i) => ({
  split: Number(raw.split[i]),
  contract: Number(raw.contract[i]),
  internet: Number(raw.internet[i]),
  tenure,
  monthly: raw.monthly[i],
  churned: raw.churn[i] === "1",
}));

/** The held-out 10%, in the order the models scored them. */
export const testRows = rows.filter((r) => r.split === 2);
export const testCustomers = test.rows.map(
  (r) => Object.fromEntries(test.columns.map((c, i) => [c, r[i]])) as unknown as Customer,
);
