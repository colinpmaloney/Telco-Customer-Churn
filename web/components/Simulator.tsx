"use client";

import { useMemo, useState } from "react";
import { testCustomers, testRows } from "@/core/customers";
import { pct } from "@/core/format";
import { MODEL_THRESHOLD, engineer, normalize, predict, type Customer, type Payment, type YesNo } from "@/core/model";
import Choice from "./Choice";

const TOGGLES = [
  ["PhoneService", "Phone service"],
  ["MultipleLines", "Multiple lines"],
  ["OnlineSecurity", "Online security"],
  ["OnlineBackup", "Online backup"],
  ["DeviceProtection", "Device protection"],
  ["TechSupport", "Tech support"],
  ["StreamingTV", "Streaming TV"],
  ["StreamingMovies", "Streaming movies"],
  ["Partner", "Has a partner"],
  ["Dependents", "Has dependents"],
  ["PaperlessBilling", "Paperless billing"],
] as const;
const NEEDS_INTERNET = new Set<string>([
  "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]);
const PAYMENTS: Payment[] = [
  "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)",
];
const ENGINEERED = [
  ["CoreProductsCount", "Core products"],
  ["InternetAddonsCount", "Internet add-ons"],
  ["Unprotected", "Unprotected"],
  ["Relationships", "Relationships"],
  ["IsHighRisk", "High risk"],
] as const;

const options = <const T extends string>(...pairs: (readonly [T, string])[]) =>
  pairs.map(([value, label]) => ({ value, label }));

export default function Simulator() {
  const [index, setIndex] = useState(0);
  const [edited, setEdited] = useState<Customer | null>(null);
  const c = edited ?? testCustomers[index];
  const risk = useMemo(() => predict(c), [c]);
  const features = engineer(c);
  const set = (patch: Partial<Customer>) => setEdited(normalize({ ...c, ...patch }));
  const go = (step: number) => {
    setIndex((index + step + testCustomers.length) % testCustomers.length);
    setEdited(null);
  };
  const flagged = risk >= MODEL_THRESHOLD;
  const left = testRows[index].churned;

  return (
    <div className="panel sim">
      <div className="controls">
        <div className="presets">
          <button type="button" onClick={() => go(-1)}>Previous</button>
          <span>Test customer {index + 1} of {testCustomers.length}</span>
          <button type="button" onClick={() => go(1)}>Next</button>
          {edited && <button type="button" onClick={() => setEdited(null)}>Undo changes</button>}
        </div>
        <Choice
          label="Contract" value={c.Contract} onChange={(Contract) => set({ Contract })}
          options={options(["Month-to-month", "Monthly"], ["One year", "One year"], ["Two year", "Two years"])}
        />
        <Choice
          label="Internet" value={c.InternetService} onChange={(InternetService) => set({ InternetService })}
          options={options(["Fiber optic", "Fiber"], ["DSL", "DSL"], ["No", "None"])}
        />
        <label className="slider">
          <span>Months with the company <b>{c.tenure}</b></span>
          <input type="range" min={1} max={72} value={c.tenure} onChange={(e) => set({ tenure: Number(e.target.value) })} />
        </label>
        <label className="slider">
          <span>Monthly charges <b>${c.MonthlyCharges.toFixed(2)}</b></span>
          <input type="range" min={18} max={119} step={0.05} value={c.MonthlyCharges} onChange={(e) => set({ MonthlyCharges: Number(e.target.value) })} />
        </label>
        <label className="slider">
          <span>Total charges so far <b>${c.TotalCharges.toFixed(2)}</b></span>
          <input type="range" min={18} max={8700} step={0.05} value={c.TotalCharges} onChange={(e) => set({ TotalCharges: Number(e.target.value) })} />
        </label>
        <label className="select">
          <span>Pays by</span>
          <select value={c.PaymentMethod} onChange={(e) => set({ PaymentMethod: e.target.value as Payment })}>
            {PAYMENTS.map((p) => <option key={p}>{p}</option>)}
          </select>
        </label>
        <Choice
          label="Gender" value={c.gender} onChange={(gender) => set({ gender })}
          options={options(["Female", "Female"], ["Male", "Male"])}
        />
        <fieldset className="toggles">
          <legend>Services and household</legend>
          {TOGGLES.map(([key, label]) => (
            <label key={key} className="toggle">
              <input
                type="checkbox" checked={c[key] === "Yes"}
                disabled={(NEEDS_INTERNET.has(key) && c.InternetService === "No") || (key === "MultipleLines" && c.PhoneService !== "Yes")}
                onChange={(e) => set({ [key]: (e.target.checked ? "Yes" : "No") satisfies YesNo })}
              />
              <span>{label}</span>
            </label>
          ))}
          <label className="toggle">
            <input type="checkbox" checked={c.SeniorCitizen === 1} onChange={(e) => set({ SeniorCitizen: e.target.checked ? 1 : 0 })} />
            <span>Senior citizen</span>
          </label>
        </fieldset>
      </div>

      <div className="result">
        <div className="live" aria-live="polite" aria-atomic="true">
          <p className="risk"><strong>{pct(risk)}</strong> predicted chance of leaving</p>
          <p className="verdict">
            {flagged ? "Flagged as leaving" : "Predicted to stay"}, using the model&apos;s{" "}
            {MODEL_THRESHOLD.toFixed(2)} threshold.{" "}
            {edited
              ? "You changed this customer, so there is no real outcome to check."
              : `In the data, this customer ${left ? "left" : "stayed"}.`}
          </p>
        </div>
        <div>
          <h3>Engineered features</h3>
          <p className="note">Worked out from the choices here, as in the training code</p>
          <table className="data">
            <tbody>
              {ENGINEERED.map(([key, label]) => (
                <tr key={key}>
                  <th scope="row">{label}</th>
                  <td>{key.endsWith("Count") ? features[key] : features[key] ? "Yes" : "No"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
