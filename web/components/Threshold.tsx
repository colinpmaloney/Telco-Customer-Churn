"use client";

import { useMemo, useState, type PointerEvent } from "react";
import { THRESHOLDS, best, curve, models, type ModelId, type Outcome } from "@/core/evaluation";
import { int, pct, usd } from "@/core/format";
import Choice from "./Choice";
import { useSize } from "./useSize";

const HEIGHT = 280;
const PAD = { top: 26, right: 14, bottom: 42, left: 76 };
const MODEL_OPTIONS = models.map((m) => ({ value: m.id, label: m.name }));
const indexOf = (t: number) => Math.round(t * 100) - 1;

function ticks(lo: number, hi: number): number[] {
  const rough = (hi - lo) / 4;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= rough)!;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) out.push(v);
  return out;
}

function Split({ title, parts }: { title: string; parts: { label: string; n: number; color: string }[] }) {
  return (
    <div className="split">
      <h3>{title}</h3>
      <div className="bar" aria-hidden="true">
        {parts.map((p) => p.n > 0 && <i key={p.label} style={{ flexGrow: p.n, background: p.color }} />)}
      </div>
      <ul>
        {parts.map((p) => (
          <li key={p.label}><i style={{ background: p.color }} /><b>{int(p.n)}</b> {p.label}</li>
        ))}
      </ul>
    </div>
  );
}

export default function Threshold() {
  const [modelId, setModel] = useState<ModelId>("xgb");
  const [cost, setCost] = useState(50);
  const [save, setSave] = useState(30);
  const [threshold, setThreshold] = useState(0.5);
  const [hover, setHover] = useState<number | null>(null);
  const [box, { width }] = useSize<HTMLDivElement>();

  const outcomes = useMemo(() => {
    const model = models.find((m) => m.id === modelId)!;
    return curve(model.probs, { cost, saveRate: save / 100 });
  }, [modelId, cost, save]);
  const now = outcomes[indexOf(threshold)];
  const top = best(outcomes);

  const nets = outcomes.map((o) => o.net);
  const lo = Math.min(0, ...nets), hi = Math.max(1000, ...nets) * 1.05;
  const x = (t: number) => PAD.left + ((t - 0.01) / 0.94) * (width - PAD.left - PAD.right);
  const y = (v: number) => PAD.top + (1 - (v - lo) / (hi - lo)) * (HEIGHT - PAD.top - PAD.bottom);
  const path = outcomes.map((o, i) => `${i ? "L" : "M"}${x(o.threshold).toFixed(1)},${y(o.net).toFixed(1)}`).join("");

  const at = (e: PointerEvent): number => {
    const px = e.clientX - e.currentTarget.getBoundingClientRect().left;
    const t = 0.01 + ((px - PAD.left) / (width - PAD.left - PAD.right)) * 0.94;
    return THRESHOLDS[Math.min(Math.max(indexOf(t), 0), THRESHOLDS.length - 1)];
  };
  const peek: Outcome | null = hover === null ? null : outcomes[indexOf(hover)];

  return (
    <div className="panel">
      <div className="filters">
        <Choice label="Model" value={modelId} options={MODEL_OPTIONS} onChange={setModel} />
        <label className="slider">
          <span>Cost of each offer <b>{usd(cost)}</b></span>
          <input type="range" min={0} max={300} step={10} value={cost} onChange={(e) => setCost(Number(e.target.value))} />
        </label>
        <label className="slider">
          <span>Leavers who accept and stay <b>{save}%</b></span>
          <input type="range" min={5} max={80} step={5} value={save} onChange={(e) => setSave(Number(e.target.value))} />
        </label>
      </div>

      <div className="money">
        <p className="risk">
          <strong>{usd(now.net)}</strong> {now.net < 0 ? "lost" : "earned"} by calling everyone at {pct(now.threshold)} risk or higher
        </p>
        <button type="button" className="primary" onClick={() => setThreshold(top.threshold)} disabled={top.net <= 0 || threshold === top.threshold}>
          {top.net <= 0
            ? "No cutoff pays at this price"
            : threshold === top.threshold
              ? "This is the best cutoff"
              : `Jump to the best cutoff, ${pct(top.threshold)}`}
        </button>
      </div>

      <div
        className="chart" ref={box} style={{ height: HEIGHT }}
        onPointerMove={(e) => { setHover(at(e)); if (e.buttons) setThreshold(at(e)); }}
        onPointerDown={(e) => setThreshold(at(e))}
        onPointerLeave={() => setHover(null)}
      >
        {width > 0 && (
          <svg width={width} height={HEIGHT} role="img" aria-label={`Net value by cutoff. The best is ${usd(top.net)} at ${pct(top.threshold)}.`}>
            {ticks(lo, hi).map((v) => (
              <g key={v}>
                <line x1={PAD.left} x2={width - PAD.right} y1={y(v)} y2={y(v)} className={v === 0 ? "axis" : "grid"} />
                <text x={PAD.left - 8} y={y(v) + 4} textAnchor="end">{usd(v)}</text>
              </g>
            ))}
            {[0.1, 0.3, 0.5, 0.7, 0.9].map((t) => (
              <text key={t} x={x(t)} y={HEIGHT - PAD.bottom + 18} textAnchor="middle">{pct(t)}</text>
            ))}
            <text x={(PAD.left + width - PAD.right) / 2} y={HEIGHT - 5} textAnchor="middle">Risk cutoff for making a call</text>
            <path d={path} className="line" />
            {peek && <line x1={x(peek.threshold)} x2={x(peek.threshold)} y1={PAD.top} y2={HEIGHT - PAD.bottom} className="axis" />}
            <line x1={x(threshold)} x2={x(threshold)} y1={PAD.top} y2={HEIGHT - PAD.bottom} className="marker" />
            <circle cx={x(top.threshold)} cy={y(top.net)} r={5} className="top" />
            <circle cx={x(threshold)} cy={y(now.net)} r={7} className="here" />
          </svg>
        )}
        {peek && (
          <div className="tip" data-below style={{ left: Math.min(Math.max(x(peek.threshold), 95), width - 95), top: PAD.top }}>
            <strong>{usd(peek.net)}</strong>
            <span>Cutoff {pct(peek.threshold)}</span>
            <span>{int(peek.caught + peek.falseAlarms)} calls, {int(peek.caught)} to real leavers</span>
          </div>
        )}
      </div>
      <label className="slider wide">
        <span>Cutoff <b>{pct(threshold)}</b></span>
        <input type="range" min={0.01} max={0.95} step={0.01} value={threshold} onChange={(e) => setThreshold(THRESHOLDS[indexOf(Number(e.target.value))])} />
      </label>

      <div className="splits">
        <Split
          title={`The ${now.caught + now.missed} who left`}
          parts={[
            { label: "get a call in time", n: now.caught, color: "var(--churn)" },
            { label: "are missed", n: now.missed, color: "var(--churn-soft)" },
          ]}
        />
        <Split
          title={`The ${now.falseAlarms + now.leftAlone} who stayed`}
          parts={[
            { label: "get an offer they didn't need", n: now.falseAlarms, color: "var(--ink-2)" },
            { label: "are left in peace", n: now.leftAlone, color: "var(--stayed)" },
          ]}
        />
      </div>

      <details>
        <summary>See the numbers as a table</summary>
        <div className="scroll">
          <table className="data">
            <thead><tr><th scope="col">Cutoff</th><th scope="col">Net value</th><th scope="col">Caught</th><th scope="col">Missed</th><th scope="col">False alarms</th><th scope="col">Precision</th><th scope="col">Recall</th></tr></thead>
            <tbody>
              {outcomes.filter((_, i) => i % 10 === 9 || outcomes[i] === top).map((o) => (
                <tr key={o.threshold} data-best={o === top || undefined}>
                  <th scope="row">{pct(o.threshold)}{o === top && " (best)"}</th><td>{usd(o.net)}</td><td>{o.caught}</td><td>{o.missed}</td><td>{o.falseAlarms}</td><td>{pct(o.precision)}</td><td>{pct(o.recall)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <p className="note">
        Net value is a year of bills from each customer saved, minus the cost of every offer. The
        offer cost and acceptance rate are assumptions for you to set. They are not in the dataset.
      </p>
    </div>
  );
}
