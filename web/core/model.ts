/**
 * XGBoost inference in TypeScript.
 *
 * The trees are exported from the Python model by scripts/export_data.py, and
 * tests/model.test.ts checks this port against Python on every test-set customer.
 */
import raw from "@/data/model.json";

export type YesNo = "Yes" | "No" | "No internet service" | "No phone service";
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
  baseMargin: number;
  threshold: number;
  trees: Tree[];
  importance: { feature: string; gain: number }[];
};

export const TREE_COUNT = model.trees.length;
export const MODEL_THRESHOLD = model.threshold;
export const IMPORTANCE = model.importance;

/** Drop choices that can't exist, such as online backup without internet. */
export function normalize(c: Customer): Customer {
  const next = { ...c };
  if (next.InternetService === "No") for (const k of INTERNET_ADDONS) next[k] = "No";
  if (next.PhoneService === "No") next.MultipleLines = "No";
  return next;
}

const yes = (v: string) => (v === "Yes" ? 1 : 0);

/** The five features data_processing.py derives. */
export function engineer(c: Customer) {
  const core = Number(c.InternetService !== "No") + yes(c.PhoneService);
  return {
    CoreProductsCount: core,
    InternetAddonsCount:
      yes(c.OnlineSecurity) + yes(c.TechSupport) + yes(c.DeviceProtection) + yes(c.OnlineBackup),
    Unprotected: Number(c.OnlineSecurity !== "Yes" && c.TechSupport !== "Yes"),
    Relationships: Number(c.Partner === "Yes" || c.Dependents === "Yes"),
    IsHighRisk: Number(
      c.MonthlyCharges >= 70 && c.tenure <= 12 && c.Contract !== "Two year" && core === 2,
    ),
  };
}

/** The same encoding as data_processing.py. */
export function encode(c: Customer): Float32Array {
  const hasInternet = c.InternetService !== "No";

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
    ...engineer(c),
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

export function predict(c: Customer): number {
  const x = encode(c);
  const margin = model.trees.reduce((sum, t) => sum + leaf(t, x), model.baseMargin);
  return 1 / (1 + Math.exp(-margin));
}
