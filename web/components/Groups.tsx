"use client";

import { useState } from "react";
import { CONTRACTS, TENURE_BANDS, churnRate, isHotspot, rows, type Row } from "@/core/customers";
import { int, pct } from "@/core/format";
import Choice from "./Choice";
import DotField from "./DotField";

export interface Grouping {
  label: string;
  title: string;
  body: string;
  groupOf: (r: Row) => number;
  groups: string[];
}

function buildGroupings(): Grouping[] {
  const all = churnRate(rows);
  const byContract = CONTRACTS.map((_, i) => churnRate(rows.filter((r) => r.contract === i)));
  const firstMonths = churnRate(rows.filter((r) => r.band === 0));
  const longest = churnRate(rows.filter((r) => r.band === TENURE_BANDS.length - 1));
  const hot = churnRate(rows.filter(isHotspot));

  return [
    {
      label: "Everyone",
      title: `${pct(all.rate)} of customers left`,
      body: `Every dot is one of ${int(all.n)} customers. The orange ones cancelled. Point at any dot to see who it is.`,
      groupOf: () => 0, groups: ["Everyone"],
    },
    {
      label: "Contract",
      title: "Most had no contract to break",
      body: `Month-to-month customers left ${pct(byContract[0].rate)} of the time. On a two-year contract it was ${pct(byContract[2].rate)}.`,
      groupOf: (r) => r.contract, groups: [...CONTRACTS],
    },
    {
      label: "Time with company",
      title: "The first six months are the hardest",
      body: `${pct(firstMonths.rate)} of the newest customers left. Among those past five years, only ${pct(longest.rate)} did.`,
      groupOf: (r) => r.band, groups: TENURE_BANDS.map((b) => b.label),
    },
    {
      label: "Highest risk",
      title: "One group stands out",
      body: `Customers in their first year on month-to-month fiber are ${pct(hot.n / all.n)} of the base and ${pct(hot.churned / all.churned)} of everyone who left. ${pct(hot.rate)} of them are gone.`,
      groupOf: (r) => (isHotspot(r) ? 0 : 1),
      groups: ["First year, monthly, fiber", "Everyone else"],
    },
  ];
}

const GROUPINGS = buildGroupings();
const OPTIONS = GROUPINGS.map((g, value) => ({ value, label: g.label }));

export default function Groups() {
  const [active, setActive] = useState(0);
  const grouping = GROUPINGS[active];
  return (
    <div className="panel groups">
      <div className="explain">
        <Choice label="Group customers by" value={active} options={OPTIONS} onChange={setActive} />
        <div aria-live="polite">
          <h2>{grouping.title}</h2>
          <p>{grouping.body}</p>
        </div>
      </div>
      <DotField grouping={grouping} />
    </div>
  );
}
