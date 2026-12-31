"use client";

import { useState } from "react";
import { rows } from "@/core/customers";
import { int, pct } from "@/core/format";
import Choice from "./Choice";
import DotField from "./DotField";

const left = rows.filter((r) => r.churned).length;
const sizes = [0, 1, 2].map((s) => rows.filter((r) => r.split === s).length);

const VIEWS = [
  {
    label: "Everyone",
    title: `${pct(left / rows.length)} of customers left`,
    body: `Every dot is one of ${int(rows.length)} customers. The ${int(left)} orange ones cancelled. That imbalance is why the models are judged on F1 and not accuracy alone.`,
    groups: ["Everyone"],
    groupOf: () => 0,
  },
  {
    label: "Train, validation, test",
    title: "Split 80/10/10",
    body: `The models learn from ${int(sizes[0])} customers. ${int(sizes[1])} more guide tuning, and the last ${int(sizes[2])} give the final score. The neural network's early stopping also watches those last customers.`,
    groups: ["Train", "Validation", "Test"],
    groupOf: (i: number) => rows[i].split,
  },
];
const OPTIONS = VIEWS.map((v, value) => ({ value, label: v.label }));

export default function Dataset() {
  const [active, setActive] = useState(0);
  const view = VIEWS[active];
  return (
    <div className="panel groups">
      <div className="explain">
        <Choice label="Show" value={active} options={OPTIONS} onChange={setActive} />
        <div aria-live="polite">
          <h2>{view.title}</h2>
          <p>{view.body}</p>
        </div>
      </div>
      <DotField rows={rows} groups={view.groups} groupOf={view.groupOf} />
    </div>
  );
}
