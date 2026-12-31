import raw from "@/data/customers.json";

export const CONTRACTS = ["Month-to-month", "One year", "Two year"] as const;
export const INTERNETS = ["No internet", "DSL", "Fiber"] as const;
export const TENURE_BANDS = [
  { label: "0–6 mo", max: 6 },
  { label: "7–12 mo", max: 12 },
  { label: "13–24 mo", max: 24 },
  { label: "25–36 mo", max: 36 },
  { label: "37–48 mo", max: 48 },
  { label: "49–60 mo", max: 60 },
  { label: "61–72 mo", max: 72 },
] as const;

export interface Row {
  contract: number;
  internet: number;
  tenure: number;
  band: number;
  monthly: number;
  churned: boolean;
}

export const rows: Row[] = raw.tenure.map((tenure, i) => ({
  contract: Number(raw.contract[i]),
  internet: Number(raw.internet[i]),
  tenure,
  band: TENURE_BANDS.findIndex((b) => tenure <= b.max),
  monthly: raw.monthly[i],
  churned: raw.churn[i] === "1",
}));

export interface Rate {
  n: number;
  churned: number;
  rate: number;
}

export function churnRate(subset: Row[]): Rate {
  const churned = subset.reduce((s, r) => s + Number(r.churned), 0);
  return { n: subset.length, churned, rate: subset.length ? churned / subset.length : 0 };
}

/** New, month-to-month fiber customers: a small group that does most of the damage. */
export const isHotspot = (r: Row) => r.contract === 0 && r.internet === 2 && r.tenure <= 12;

/** Tenure band (rows) by contract (columns). Pass an internet type to narrow it. */
export function heatmap(internet: number | null): Rate[][] {
  const subset = internet === null ? rows : rows.filter((r) => r.internet === internet);
  return TENURE_BANDS.map((_, band) =>
    CONTRACTS.map((_, contract) =>
      churnRate(subset.filter((r) => r.band === band && r.contract === contract)),
    ),
  );
}
