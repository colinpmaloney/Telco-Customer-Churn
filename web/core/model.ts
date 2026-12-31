/**
 * XGBoost inference in TypeScript.
 *
 * The trees are exported from the Python model by scripts/export_data.py, and
 * tests/model.test.ts checks this port against Python on every test-set customer.
 */
import raw from "@/data/model.json";

export type YesNo = "Yes" | "No";
export type Internet = "No" | "DSL" | "Fiber optic";
export type Contract = "Month-to-month" | "One year" | "Two year";
export type Payment =
  | "Electronic check"
  | "Mailed check"
  | "Bank transfer (automatic)"
  | "Credit card (automatic)";

export interface Customer {
  gender: "Male" | "Female";
  SeniorCitizen: 0 | 1;
  Partner: YesNo;
  Dependents: YesNo;
  tenure: number;
  PhoneService: YesNo;
  MultipleLines: YesNo;
  OnlineSecurity: YesNo;
  OnlineBackup: YesNo;
  DeviceProtection: YesNo;
  TechSupport: YesNo;
  StreamingTV: YesNo;
  StreamingMovies: YesNo;
  InternetService: Internet;
  Contract: Contract;
  PaperlessBilling: YesNo;
  PaymentMethod: Payment;
}

/** A customer with prices attached, which is what the model actually sees. */
export interface BilledCustomer extends Customer {
  MonthlyCharges: number;
  TotalCharges: number;
}

export const INTERNET_ADDONS = [
  "OnlineSecurity",
  "OnlineBackup",
  "DeviceProtection",
  "TechSupport",
  "StreamingTV",
  "StreamingMovies",
] as const;

interface Tree {
  f: number[];
  v: number[];
  l: number[];
  r: number[];
}

const model = raw as unknown as {
  features: string[];
  norm: Record<string, [mean: number, std: number]>;
  bill: Record<string, number>;
  baseMargin: number;
  threshold: number;
  trees: Tree[];
};

export const TREE_COUNT = model.trees.length;
export const MODEL_THRESHOLD = model.threshold;

/** Drop choices that can't exist, such as online backup without internet. */
export function normalize(c: Customer): Customer {
  const next = { ...c };
  if (next.InternetService === "No") for (const k of INTERNET_ADDONS) next[k] = "No";
  if (next.PhoneService === "No") next.MultipleLines = "No";
  return next;
}

/** Monthly price, from a linear fit on the dataset (R² = 0.999). */
export function monthlyBill(c: Customer): number {
  const { bill } = model;
  let total = bill.base;
  if (c.InternetService === "DSL") total += bill.dsl;
  if (c.InternetService === "Fiber optic") total += bill.fiber;
  if (c.PhoneService === "Yes") total += bill.PhoneService;
  if (c.MultipleLines === "Yes") total += bill.MultipleLines;
  for (const k of INTERNET_ADDONS) if (c[k] === "Yes") total += bill[k];
  return total;
}

export function withBill(c: Customer): BilledCustomer {
  const clean = normalize(c);
  const MonthlyCharges = monthlyBill(clean);
  return { ...clean, MonthlyCharges, TotalCharges: MonthlyCharges * clean.tenure };
}

/** The same encoding and feature engineering as data_processing.py. */
export function encode(c: BilledCustomer): Float32Array {
  const hasInternet = c.InternetService !== "No";
  const yes = (v: string) => (v === "Yes" ? 1 : 0);
  const core = Number(hasInternet) + yes(c.PhoneService);

  const values: Record<string, number> = {
    SeniorCitizen: c.SeniorCitizen,
    tenure: c.tenure,
    MonthlyCharges: c.MonthlyCharges,
    TotalCharges: c.TotalCharges,
    gender_Male: Number(c.gender === "Male"),
    Partner_Yes: yes(c.Partner),
    Dependents_Yes: yes(c.Dependents),
    PhoneService_Yes: yes(c.PhoneService),
    "MultipleLines_No phone service": 1 - yes(c.PhoneService),
    MultipleLines_Yes: yes(c.MultipleLines),
    PaperlessBilling_Yes: yes(c.PaperlessBilling),
    "InternetService_Fiber optic": Number(c.InternetService === "Fiber optic"),
    InternetService_No: Number(!hasInternet),
    "Contract_One year": Number(c.Contract === "One year"),
    "Contract_Two year": Number(c.Contract === "Two year"),
    "PaymentMethod_Credit card (automatic)": Number(c.PaymentMethod === "Credit card (automatic)"),
    "PaymentMethod_Electronic check": Number(c.PaymentMethod === "Electronic check"),
    "PaymentMethod_Mailed check": Number(c.PaymentMethod === "Mailed check"),
    CoreProductsCount: core,
    InternetAddonsCount:
      yes(c.OnlineSecurity) + yes(c.TechSupport) + yes(c.DeviceProtection) + yes(c.OnlineBackup),
    Unprotected: Number(c.OnlineSecurity !== "Yes" && c.TechSupport !== "Yes"),
    Relationships: Number(c.Partner === "Yes" || c.Dependents === "Yes"),
    IsHighRisk: Number(
      c.MonthlyCharges >= 70 && c.tenure <= 12 && c.Contract !== "Two year" && core === 2,
    ),
  };
  for (const k of INTERNET_ADDONS) {
    values[`${k}_No internet service`] = Number(!hasInternet);
    values[`${k}_Yes`] = yes(c[k]);
  }

  return Float32Array.from(model.features, (name) => {
    const v = values[name];
    if (v === undefined) throw new Error(`Unknown model feature: ${name}`);
    const n = model.norm[name];
    return n ? (v - n[0]) / n[1] : v;
  });
}

function leaf(tree: Tree, x: Float32Array): number {
  let i = 0;
  // XGBoost compares 32-bit floats, so round the split the same way.
  while (tree.l[i] !== -1) i = x[tree.f[i]] < Math.fround(tree.v[i]) ? tree.l[i] : tree.r[i];
  return tree.v[i];
}

export function predictBilled(c: BilledCustomer): number {
  const x = encode(c);
  const margin = model.trees.reduce((sum, t) => sum + leaf(t, x), model.baseMargin);
  return 1 / (1 + Math.exp(-margin));
}

export const predict = (c: Customer): number => predictBilled(withBill(c));

export interface WhatIf {
  label: string;
  patch: Partial<Customer>;
  risk: number;
  delta: number;
}

const CHANGES: { label: string; patch: Partial<Customer> }[] = [
  { label: "Sign a one-year contract", patch: { Contract: "One year" } },
  { label: "Sign a two-year contract", patch: { Contract: "Two year" } },
  { label: "Add online security", patch: { OnlineSecurity: "Yes" } },
  { label: "Add tech support", patch: { TechSupport: "Yes" } },
  { label: "Add online backup", patch: { OnlineBackup: "Yes" } },
  { label: "Pay by automatic credit card", patch: { PaymentMethod: "Credit card (automatic)" } },
  { label: "Switch from fiber to DSL", patch: { InternetService: "DSL" } },
];

/** Score every single change that applies to this customer, best first. */
export function whatIfs(c: Customer): WhatIf[] {
  const clean = normalize(c);
  const now = predict(clean);
  return CHANGES.filter(({ patch }) => {
    if (patch.InternetService && clean.InternetService !== "Fiber optic") return false;
    if (patch.Contract === "One year" && clean.Contract === "Two year") return false;
    if (clean.InternetService === "No" && INTERNET_ADDONS.some((k) => k in patch)) return false;
    return (Object.keys(patch) as (keyof Customer)[]).some((k) => patch[k] !== clean[k]);
  })
    .map((change) => {
      const risk = predict({ ...clean, ...change.patch });
      return { ...change, risk, delta: risk - now };
    })
    .sort((a, b) => a.delta - b.delta);
}
