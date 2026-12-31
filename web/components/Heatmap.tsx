"use client";

import { useMemo, useState } from "react";
import { CONTRACTS, INTERNETS, TENURE_BANDS, heatmap } from "@/core/customers";
import { int, pct } from "@/core/format";
import Choice from "./Choice";

const FILTERS = [{ value: -1, label: "Everyone" }, ...INTERNETS.map((label, value) => ({ value, label }))];
/** Below this many customers, one person moves the rate too much to show it. */
const MIN_GROUP = 20;

export default function Heatmap() {
  const [internet, setInternet] = useState(-1);
  const cells = useMemo(() => heatmap(internet < 0 ? null : internet), [internet]);

  return (
    <div className="panel">
      <Choice label="Internet service" value={internet} options={FILTERS} onChange={setInternet} />
      <table className="heat">
        <caption>Share of customers who left, by contract and time with the company</caption>
        <thead>
          <tr>
            <td />
            {CONTRACTS.map((c) => <th key={c} scope="col">{c}</th>)}
          </tr>
        </thead>
        <tbody>
          {cells.map((row, i) => (
            <tr key={TENURE_BANDS[i].label}>
              <th scope="row">{TENURE_BANDS[i].label}</th>
              {row.map((c, j) => {
                const small = c.n < MIN_GROUP;
                return (
                  <td key={CONTRACTS[j]}>
                    <div
                      className="cell"
                      style={{ background: small ? "transparent" : `color-mix(in oklab, var(--churn) ${(c.rate * 90).toFixed(1)}%, var(--cell))` }}
                    >
                      <strong>{small ? "–" : pct(c.rate)}</strong>
                      <span>{small ? `only ${c.n}` : `${int(c.churned)} of ${int(c.n)}`}</span>
                    </div>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">Groups under {MIN_GROUP} customers are left blank because one person would swing the rate.</p>
    </div>
  );
}
