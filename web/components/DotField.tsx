"use client";

import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { CONTRACTS, INTERNETS, type Row } from "@/core/customers";
import { int } from "@/core/format";
import { layout } from "@/core/layout";
import { useSize } from "./useSize";

const DURATION = 700;
const ease = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);

interface Props {
  rows: Row[];
  groups: readonly string[];
  /** Must keep its identity between renders, or the dots start moving again. */
  groupOf: (index: number) => number;
}

/** One dot per customer. Changing groupOf moves each dot to its new group. */
export default function DotField({ rows, groups, groupOf }: Props) {
  const [box, { width, height }] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  /** Where the dots are right now, so an interrupted move continues smoothly. */
  const current = useRef<{ points: Float32Array; size: number } | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [scheme, setScheme] = useState(0);

  const target = useMemo(
    () => (width && height
      ? layout(rows, groupOf, groups.length, width, height)
      : null),
    [rows, groups, groupOf, width, height],
  );
  const counts = useMemo(() => {
    const n = groups.map(() => 0);
    rows.forEach((_, i) => n[groupOf(i)]++);
    return n;
  }, [rows, groups, groupOf]);

  useEffect(() => {
    const query = matchMedia("(prefers-color-scheme: dark)");
    const repaint = () => setScheme((n) => n + 1);
    query.addEventListener("change", repaint);
    return () => query.removeEventListener("change", repaint);
  }, []);

  useEffect(() => {
    const el = canvas.current;
    const ctx = el?.getContext("2d");
    if (!el || !ctx || !target) return;

    const ratio = Math.min(devicePixelRatio, 2);
    el.width = width * ratio;
    el.height = height * ratio;
    ctx.scale(ratio, ratio);
    const css = getComputedStyle(el);
    const stayed = css.getPropertyValue("--stayed");
    const churn = css.getPropertyValue("--churn");

    const from = current.current ?? { points: target.points, size: target.spacing };
    const start = from.points.slice();

    const draw = (t: number) => {
      const points = new Float32Array(start.length);
      for (let i = 0; i < points.length; i++)
        points[i] = start[i] + (target.points[i] - start[i]) * t;
      const now = {
        points,
        size: from.size + (target.spacing - from.size) * t,
      };
      current.current = now;
      const r = Math.max(now.size * 0.78, 0.7);

      ctx.clearRect(0, 0, width, height);
      const paint = (color: string, churned: boolean) => {
        ctx.fillStyle = color;
        ctx.beginPath();
        for (let i = 0; i < rows.length; i++) {
          if (rows[i].churned !== churned) continue;
          const x = points[i * 2], y = points[i * 2 + 1];
          ctx.moveTo(x + r, y);
          ctx.arc(x, y, r, 0, Math.PI * 2);
        }
        ctx.fill();
      };
      paint(stayed, false);
      paint(churn, true);
    };

    if (!current.current || matchMedia("(prefers-reduced-motion: reduce)").matches) {
      draw(1);
      return;
    }
    let frame = 0;
    const began = performance.now();
    const tick = (now: number) => {
      const t = Math.min(Math.max((now - began) / DURATION, 0), 1);
      draw(ease(t));
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [rows, target, width, height, scheme]);

  const find = (e: PointerEvent) => {
    if (!target) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left, py = e.clientY - rect.top;
    let nearest: number | null = null, reach = 14 ** 2;
    for (let i = 0; i < rows.length; i++) {
      const d = (target.points[i * 2] - px) ** 2 + (target.points[i * 2 + 1] - py) ** 2;
      if (d < reach) [nearest, reach] = [i, d];
    }
    setHover(nearest);
  };

  const summary = groups.map((g, i) => `${g}: ${int(counts[i])} customers`).join(". ");
  const person = hover === null ? null : rows[hover];

  return (
    <figure className="dots">
      <div className="field" ref={box} onPointerMove={find} onPointerDown={find} onPointerLeave={() => setHover(null)}>
        <canvas ref={canvas} role="img" aria-label={summary} />
        {target && groups.length > 1 && target.discs.map((d, i) => (
          <div key={groups[i]} className="disc-label" style={{ left: d.x, top: d.y + d.r + 6 }}>
            <strong>{int(counts[i])}</strong>
            <span>{groups[i]}</span>
          </div>
        ))}
        {target && person && hover !== null && (
          <>
            <span className="ring" style={{ left: target.points[hover * 2], top: target.points[hover * 2 + 1] }} />
            <div
              className="tip"
              style={{
                left: Math.min(Math.max(target.points[hover * 2], 95), width - 95),
                top: target.points[hover * 2 + 1],
              }}
              data-below={target.points[hover * 2 + 1] < 110 || undefined}
            >
              <strong>{person.churned ? "Left" : "Stayed"} after {person.tenure} mo</strong>
              <span>{CONTRACTS[person.contract]}, {INTERNETS[person.internet]}</span>
              <span>${person.monthly.toFixed(2)} a month</span>
            </div>
          </>
        )}
      </div>
      <figcaption className="legend">
        <span><i style={{ background: "var(--churn)" }} />Left</span>
        <span><i style={{ background: "var(--stayed)" }} />Stayed</span>
      </figcaption>
    </figure>
  );
}
