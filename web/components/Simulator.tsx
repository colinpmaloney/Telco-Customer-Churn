"use client";

import { useMemo, useState } from "react";
import { int, pct } from "@/core/format";
import {
  MODEL_THRESHOLD, normalize, predict, whatIfs, withBill,
  type Customer, type Payment, type YesNo,
} from "@/core/model";
import Choice from "./Choice";

const NEWCOMER: Customer = {
  gender: "Female", SeniorCitizen: 0, Partner: "No", Dependents: "No", tenure: 2,
  PhoneService: "Yes", MultipleLines: "No", OnlineSecurity: "No", OnlineBackup: "No",
  DeviceProtection: "No", TechSupport: "No", StreamingTV: "Yes", StreamingMovies: "Yes",
  InternetService: "Fiber optic", Contract: "Month-to-month", PaperlessBilling: "Yes",
  PaymentMethod: "Electronic check",
};

const PRESETS: { name: string; customer: Customer }[] = [
  { name: "The streamer", customer: NEWCOMER },
  {
    name: "The settled family",
    customer: {
      ...NEWCOMER, Partner: "Yes", Dependents: "Yes", tenure: 48, MultipleLines: "Yes",
      OnlineSecurity: "Yes", TechSupport: "Yes", OnlineBackup: "Yes", InternetService: "DSL",
      Contract: "One year", PaymentMethod: "Credit card (automatic)",
    },
  },
  {
    name: "Just a phone",
    customer: {
      ...NEWCOMER, SeniorCitizen: 1, tenure: 20, InternetService: "No", StreamingTV: "No",
      StreamingMovies: "No", PaperlessBilling: "No", PaymentMethod: "Mailed check",
    },
  },
];

const ADDONS = [
  ["OnlineSecurity", "Online security"],
  ["TechSupport", "Tech support"],
  ["OnlineBackup", "Online backup"],
  ["DeviceProtection", "Device protection"],
  ["StreamingTV", "Streaming TV"],
  ["StreamingMovies", "Streaming movies"],
] as const;

const PAYMENTS: Payment[] = [
  "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)",
];

const options = <const T extends string>(...pairs: (readonly [T, string])[]) =>
  pairs.map(([value, label]) => ({ value, label }));

export default function Simulator() {
  const [raw, setCustomer] = useState<Customer>(NEWCOMER);
  const c = useMemo(() => normalize(raw), [raw]);
  const risk = useMemo(() => predict(c), [c]);
  const ideas = useMemo(() => whatIfs(c), [c]);
  const set = (patch: Partial<Customer>) => setCustomer((old) => ({ ...old, ...patch }));
  const flagged = risk >= MODEL_THRESHOLD;

  const toggle = (label: string, on: boolean, change: (v: YesNo) => void, disabled = false) => (
    <label key={label} className="toggle">
      <input type="checkbox" checked={on} disabled={disabled} onChange={(e) => change(e.target.checked ? "Yes" : "No")} />
      <span>{label}</span>
    </label>
  );

  return (
    <div className="panel sim">
      <div className="controls">
        <div className="presets">
          <span>Start with</span>
          {PRESETS.map((p) => (
            <button key={p.name} type="button" onClick={() => setCustomer(p.customer)}>{p.name}</button>
          ))}
        </div>

        <Choice
          label="Contract" value={c.Contract} onChange={(Contract) => set({ Contract })}
          options={options(["Month-to-month", "Monthly"], ["One year", "One year"], ["Two year", "Two years"])}
        />
        <Choice
          label="Internet" value={c.InternetService}
          onChange={(InternetService) =>
            // The company never sells "nothing": dropping internet keeps the phone line.
            set(InternetService === "No" ? { InternetService, PhoneService: "Yes" } : { InternetService })}
          options={options(["Fiber optic", "Fiber"], ["DSL", "DSL"], ["No", "None"])}
        />
        <label className="slider">
          <span>Time with the company <b>{c.tenure} {c.tenure === 1 ? "month" : "months"}</b></span>
          <input type="range" min={1} max={72} value={c.tenure} onChange={(e) => set({ tenure: Number(e.target.value) })} />
        </label>
        <label className="select">
          <span>Pays by</span>
          <select value={c.PaymentMethod} onChange={(e) => set({ PaymentMethod: e.target.value as Payment })}>
            {PAYMENTS.map((p) => <option key={p}>{p}</option>)}
          </select>
        </label>

        <fieldset className="toggles">
          <legend>Add-ons</legend>
          {ADDONS.map(([key, label]) =>
            toggle(label, c[key] === "Yes", (v) => set({ [key]: v }), c.InternetService === "No"))}
        </fieldset>
        <details>
          <summary>Household and phone</summary>
          <div className="toggles">
            {toggle("Phone service", c.PhoneService === "Yes", (v) => set({ PhoneService: v }), c.InternetService === "No")}
            {toggle("Multiple lines", c.MultipleLines === "Yes", (v) => set({ MultipleLines: v }), c.PhoneService === "No")}
            {toggle("Paperless billing", c.PaperlessBilling === "Yes", (v) => set({ PaperlessBilling: v }))}
            {toggle("Has a partner", c.Partner === "Yes", (v) => set({ Partner: v }))}
            {toggle("Has dependents", c.Dependents === "Yes", (v) => set({ Dependents: v }))}
            {toggle("Senior citizen", c.SeniorCitizen === 1, (v) => set({ SeniorCitizen: v === "Yes" ? 1 : 0 }))}
          </div>
        </details>
      </div>

      <div className="result">
        <div className="live" aria-live="polite" aria-atomic="true">
          <p className="risk"><strong>{pct(risk)}</strong> chance of leaving</p>
          <p className="verdict">
            {flagged ? "Worth a call." : "Probably staying."} The model flags anyone at{" "}
            {pct(MODEL_THRESHOLD)} or higher. This plan costs about ${int(withBill(c).MonthlyCharges)} a month.
          </p>
        </div>
        <div className="people" aria-hidden="true">
          {Array.from({ length: 100 }, (_, i) => <i key={i} data-left={i < Math.round(risk * 100) || undefined} />)}
        </div>
        <p className="note">Out of 100 customers like this one, the model expects the orange ones to leave.</p>

        <h3>What one change would do</h3>
        <ul className="ideas">
          {ideas.map((w) => {
            const points = Math.round(w.delta * 100);
            return (
              <li key={w.label}>
                <button type="button" onClick={() => set(w.patch)}>
                  <span>{w.label}</span>
                  <b>{points === 0 ? "no change" : `${points < 0 ? "−" : "+"}${Math.abs(points)} pts`}</b>
                </button>
              </li>
            );
          })}
          {ideas.length === 0 && <li>Nothing left to try. This one is as settled as it gets.</li>}
        </ul>
        <p className="note">
          These are patterns in past customers, not proof of cause. People who sign a two-year
          contract may have been planning to stay anyway.
        </p>
      </div>
    </div>
  );
}
