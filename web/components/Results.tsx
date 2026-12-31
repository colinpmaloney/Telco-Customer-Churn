"use client";

import { useMemo, useState } from "react";
import { testRows } from "@/core/customers";
import { int, pct } from "@/core/format";
import { BINS, CELLS, cellOf, confusion, histogram, models, type Model, type ModelId } from "@/core/results";
import Choice from "./Choice";
import DotField from "./DotField";
import { useSize } from "./useSize";

const OPTIONS = models.map((m) => ({ value: m.id, label: m.name }));
const HEIGHT = 260;
const PAD = { top: 26, right: 10, bottom: 42, left: 44 };

function Confidence({ model }: { model: Model }) {
  const [box, { width }] = useSize<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const bins = useMemo(() => histogram(model), [model]);

  const top = Math.ceil(Math.max(...bins.flatMap((b) => [b.left, b.stayed])) * 10) / 10;
  const plot = width - PAD.left - PAD.right;
  const x = (p: number) => PAD.left + p * plot;
  const y = (v: number) => PAD.top + (1 - v / top) * (HEIGHT - PAD.top - PAD.bottom);
  const slot = plot / BINS;
  const bar = Math.max((slot - 4) / 2, 1);
  const ticks = Array.from({ length: Math.round(top * 10) + 1 }, (_, i) => i / 10);
  const range = (i: number) => `${(i / BINS).toFixed(2)} to ${((i + 1) / BINS).toFixed(2)}`;

  return (
    <div>
      <h3>How confident was it?</h3>
      <p className="note">Share of each group at each predicted probability</p>
      <div className="chart" ref={box} style={{ height: HEIGHT }} onPointerLeave={() => setHover(null)}>
        {width > 0 && (
          <svg width={width} height={HEIGHT} role="img" aria-label={`Predicted probabilities for customers who left and stayed. The threshold is ${model.threshold}.`}>
            {ticks.map((v) => (
              <g key={v}>
                <line x1={PAD.left} x2={width - PAD.right} y1={y(v)} y2={y(v)} className={v === 0 ? "axis" : "grid"} />
                <text x={PAD.left - 8} y={y(v) + 4} textAnchor="end">{pct(v)}</text>
              </g>
            ))}
            {bins.map((b, i) => (
              <g key={i} onPointerEnter={() => setHover(i)} onPointerDown={() => setHover(i)}>
                <rect x={x(i / BINS)} y={PAD.top} width={slot} height={HEIGHT - PAD.top - PAD.bottom} fill="transparent" />
                <rect x={x(i / BINS) + 1} y={y(b.stayed)} width={bar} height={y(0) - y(b.stayed)} fill="var(--stayed)" />
                <rect x={x(i / BINS) + 3 + bar} y={y(b.left)} width={bar} height={y(0) - y(b.left)} fill="var(--churn)" />
              </g>
            ))}
            <line x1={x(model.threshold)} x2={x(model.threshold)} y1={PAD.top - 4} y2={y(0)} className="marker" />
            <text x={x(model.threshold)} y={14} textAnchor="middle">Threshold {model.threshold.toFixed(2)}</text>
            {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (
              <text key={t} x={x(t)} y={HEIGHT - PAD.bottom + 18} textAnchor={t === 1 ? "end" : "middle"}>{t.toFixed(1)}</text>
            ))}
            <text x={x(0.5)} y={HEIGHT - 5} textAnchor="middle">Predicted probability of leaving</text>
          </svg>
        )}
        {hover !== null && (
          <div className="tip" data-below style={{ left: Math.min(Math.max(x((hover + 0.5) / BINS), 95), width - 95), top: PAD.top }}>
            <strong>{range(hover)}</strong>
            <span>{pct(bins[hover].left, 1)} of those who left</span>
            <span>{pct(bins[hover].stayed, 1)} of those who stayed</span>
          </div>
        )}
      </div>
      <details>
        <summary>See the numbers as a table</summary>
        <table className="data">
          <thead><tr><th scope="col">Probability</th><th scope="col">Left</th><th scope="col">Stayed</th></tr></thead>
          <tbody>
            {bins.map((b, i) => <tr key={i}><th scope="row">{range(i)}</th><td>{pct(b.left, 1)}</td><td>{pct(b.stayed, 1)}</td></tr>)}
          </tbody>
        </table>
      </details>
    </div>
  );
}

export default function Results() {
  const [id, setId] = useState<ModelId>("xgb");
  const model = models.find((m) => m.id === id)!;
  const [caught, missed, falseAlarms, cleared] = confusion(model);
  const groupOf = useMemo(() => (i: number) => cellOf(model, i), [model]);

  return (
    <div className="panel">
      <div className="groups">
        <div className="explain">
          <Choice label="Model" value={id} options={OPTIONS} onChange={setId} />
          <div aria-live="polite">
            <h2>Caught {caught} of the {caught + missed} who left</h2>
            <p>
              {model.name} also flagged {falseAlarms} of the {int(falseAlarms + cleared)} who stayed.
              F1 score: {model.metrics["F1-Score"]}.
            </p>
            {id === "nn" && (
              <p className="note">
                Early stopping for this model watched the same test customers it is scored on. Its
                results also change a little from run to run. This is the median run of 11 by F1 score.
              </p>
            )}
          </div>
        </div>
        <DotField rows={testRows} groups={CELLS} groupOf={groupOf} />
      </div>
      <Confidence model={model} />
    </div>
  );
}
