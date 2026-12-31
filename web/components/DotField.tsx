"use client";

import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { CONTRACTS, INTERNETS, churnRate, rows } from "@/core/customers";
import { int, pct } from "@/core/format";
import { layout } from "@/core/layout";
import type { Scene } from "./Story";
import { useSize } from "./useSize";

const DURATION = 1100;
const ease = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);

export default function DotField({ scene }: { scene: Scene }) {
  const [box, { width, height }] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  /** Where the dots are right now, so an interrupted move continues smoothly. */
  const current = useRef<{ points: Float32Array; tint: number; size: number } | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [scheme, setScheme] = useState(0);

  const target = useMemo(
    () => (width && height
      ? layout(rows, scene.groupOf, scene.groups.length, width, height, scene.showChurn)
      : null),
    [scene, width, height],
  );
  const rates = useMemo(
    () => scene.groups.map((_, g) => churnRate(rows.filter((r) => scene.groupOf(r) === g))),
    [scene],
  );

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

    const from = current.current ?? { points: target.points, tint: 0, size: target.spacing };
    const start = from.points.slice();
    const tint = scene.showChurn ? 1 : 0;

    const draw = (t: number) => {
      const points = new Float32Array(start.length);
      for (let i = 0; i < points.length; i++)
        points[i] = start[i] + (target.points[i] - start[i]) * t;
      const now = {
        points,
        tint: from.tint + (tint - from.tint) * t,
        size: from.size + (target.spacing - from.size) * t,
      };
      current.current = now;
      const r = Math.max(now.size * 0.78, 0.7);

      ctx.clearRect(0, 0, width, height);
      const paint = (color: string, alpha: number, wanted: (i: number) => boolean) => {
        ctx.globalAlpha = alpha;
        ctx.fillStyle = color;
        ctx.beginPath();
        for (let i = 0; i < rows.length; i++) {
          if (!wanted(i)) continue;
          const x = points[i * 2], y = points[i * 2 + 1];
          ctx.moveTo(x + r, y);
          ctx.arc(x, y, r, 0, Math.PI * 2);
        }
        ctx.fill();
      };
      paint(stayed, 1, (i) => !rows[i].churned || now.tint < 1);
      if (now.tint > 0) paint(churn, now.tint, (i) => rows[i].churned);
      ctx.globalAlpha = 1;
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
  }, [target, width, height, scene, scheme]);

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

  const summary = scene.groups
    .map((g, i) => `${g}: ${int(rates[i].n)} customers${scene.showChurn ? `, ${pct(rates[i].rate)} left` : ""}`)
    .join(". ");
  const person = hover === null ? null : rows[hover];

  return (
    <figure className="dots">
      <div className="field" ref={box} onPointerMove={find} onPointerDown={find} onPointerLeave={() => setHover(null)}>
        <canvas ref={canvas} role="img" aria-label={summary} />
        {target && scene.groups.length > 1 && target.discs.map((d, i) => (
          <div key={scene.groups[i]} className="disc-label" style={{ left: d.x, top: d.y + d.r + 6 }}>
            <strong>{pct(rates[i].rate)}</strong>
            <span>{scene.groups[i]}</span>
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
      <figcaption className="legend" data-hidden={!scene.showChurn || undefined}>
        <span><i style={{ background: "var(--churn)" }} />Left</span>
        <span><i style={{ background: "var(--stayed)" }} />Stayed</span>
      </figcaption>
    </figure>
  );
}
