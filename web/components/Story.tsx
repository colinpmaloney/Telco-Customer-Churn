"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CONTRACTS, TENURE_BANDS, churnRate, isHotspot, rows, type Row } from "@/core/customers";
import { int, pct } from "@/core/format";
import DotField from "./DotField";

export interface Scene {
  title: string;
  body: string;
  groupOf: (r: Row) => number;
  groups: string[];
  showChurn: boolean;
}

function buildScenes(): Scene[] {
  const all = churnRate(rows);
  const byContract = CONTRACTS.map((_, i) => churnRate(rows.filter((r) => r.contract === i)));
  const firstMonths = churnRate(rows.filter((r) => r.band === 0));
  const lastYear = churnRate(rows.filter((r) => r.band === TENURE_BANDS.length - 1));
  const hot = churnRate(rows.filter(isHotspot));
  const everyone = () => 0;

  return [
    {
      title: "Every dot is a customer",
      body: `All ${int(all.n)} of them. Point at any dot to see who it is.`,
      groupOf: everyone, groups: ["Everyone"], showChurn: false,
    },
    {
      title: `${pct(all.rate)} of them left`,
      body: `The orange dots cancelled. That is ${int(all.churned)} people, more than one in four.`,
      groupOf: everyone, groups: ["Everyone"], showChurn: true,
    },
    {
      title: "Most had no contract to break",
      body: `Month-to-month customers left ${pct(byContract[0].rate)} of the time. On a two-year contract it was ${pct(byContract[2].rate)}.`,
      groupOf: (r) => r.contract, groups: [...CONTRACTS], showChurn: true,
    },
    {
      title: "The first six months are the hardest",
      body: `${pct(firstMonths.rate)} of the newest customers left. Among those past five years, only ${pct(lastYear.rate)} did.`,
      groupOf: (r) => r.band, groups: TENURE_BANDS.map((b) => b.label), showChurn: true,
    },
    {
      title: "Put it together and one group stands out",
      body: `New customers on month-to-month fiber are ${pct(hot.n / all.n)} of the base and ${pct(hot.churned / all.churned)} of everyone who left. ${pct(hot.rate)} of them are gone.`,
      groupOf: (r) => (isHotspot(r) ? 0 : 1),
      groups: ["New, monthly, fiber", "Everyone else"], showChurn: true,
    },
  ];
}

export default function Story() {
  const scenes = useMemo(buildScenes, []);
  const [active, setActive] = useState(0);
  const steps = useRef<(HTMLDivElement | null)[]>([]);

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const e of entries)
          if (e.isIntersecting) setActive(Number((e.target as HTMLElement).dataset.step));
      },
      // A thin band across the lower middle of the screen: one step is in it at a time.
      { rootMargin: "-65% 0px -34% 0px" },
    );
    for (const el of steps.current) if (el) observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return (
    <section className="story" aria-label="Who left, in five steps">
      <div className="stage">
        <DotField scene={scenes[active]} />
      </div>
      <div className="steps">
        {scenes.map((s, i) => (
          <div
            key={s.title}
            ref={(el) => { steps.current[i] = el; }}
            data-step={i}
            className={i === active ? "step on" : "step"}
          >
            <div className="card">
              <h2>{s.title}</h2>
              <p>{s.body}</p>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
