"use client";
// Gráficos en SVG. Sólo dibujan lo que manda la API: no calculan métricas.
import { useMemo, useState } from "react";
import type { Json } from "./api";

const SERIES_COLORS = ["var(--ink)", "var(--sound)", "var(--lexicon)", "#7a5cc2", "#c2477a", "var(--muted)"];

function niceTicks(min: number, max: number, n = 4): number[] {
  if (!isFinite(min) || !isFinite(max)) return [];
  if (min === max) return [min];
  const step = (max - min) / n;
  return Array.from({ length: n + 1 }, (_, i) => min + i * step);
}

function fmt(v: number): string {
  if (Math.abs(v) >= 100) return v.toFixed(0);
  if (Math.abs(v) >= 1) return v.toFixed(2);
  return v.toPrecision(2);
}

export function LineChart({
  rows,
  keys,
  title,
  chance,
}: {
  rows: Json[];
  keys: string[];
  title: string;
  chance?: number | null;
}) {
  const W = 520;
  const H = 220;
  const P = { l: 46, r: 12, t: 12, b: 28 };
  const pts = keys.map((k) => rows.map((r, i) => ({ x: r.epoch ?? i, y: r[k] })).filter((p) => typeof p.y === "number"));
  const all = pts.flat();
  if (!all.length) return <p className="text-sm text-muted">Sin datos de {title.toLowerCase()} en el historial.</p>;
  const xs = all.map((p) => p.x);
  const ys = all.map((p) => p.y).concat(chance != null ? [chance] : []);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs, Math.min(...xs) + 1)];
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  if (y0 === y1) [y0, y1] = [y0 - 1, y1 + 1];
  const sx = (x: number) => P.l + ((x - x0) / (x1 - x0)) * (W - P.l - P.r);
  const sy = (y: number) => H - P.b - ((y - y0) / (y1 - y0)) * (H - P.t - P.b);
  return (
    <figure className="min-w-0">
      <figcaption className="mb-1 text-sm font-semibold">{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={title}>
        {niceTicks(y0, y1).map((t) => (
          <g key={t}>
            <line x1={P.l} x2={W - P.r} y1={sy(t)} y2={sy(t)} stroke="var(--line)" />
            <text x={P.l - 6} y={sy(t) + 4} fontSize="10" textAnchor="end" fill="var(--muted)">
              {fmt(t)}
            </text>
          </g>
        ))}
        <text x={(W + P.l) / 2} y={H - 4} fontSize="10" textAnchor="middle" fill="var(--muted)">
          época
        </text>
        {chance != null ? (
          <g>
            <line x1={P.l} x2={W - P.r} y1={sy(chance)} y2={sy(chance)} stroke="var(--muted)" strokeDasharray="4 3" />
            <text x={W - P.r} y={sy(chance) - 4} fontSize="10" textAnchor="end" fill="var(--muted)">
              azar
            </text>
          </g>
        ) : null}
        {pts.map((ser, i) => (
          <polyline
            key={keys[i]}
            fill="none"
            stroke={SERIES_COLORS[i % SERIES_COLORS.length]}
            strokeWidth={2}
            points={ser.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ")}
          />
        ))}
      </svg>
      <div className="mt-1 flex flex-wrap gap-3 text-xs">
        {keys.map((k, i) =>
          pts[i].length ? (
            <span key={k} className="flex items-center gap-1">
              <span className="inline-block h-0.5 w-4" style={{ background: SERIES_COLORS[i % SERIES_COLORS.length] }} />
              {k}
            </span>
          ) : null,
        )}
      </div>
    </figure>
  );
}

export function HistoryCharts({ rows, chancePct }: { rows: Json[]; chancePct?: number | null }) {
  const keys = useMemo(() => Array.from(new Set(rows.flatMap((r) => Object.keys(r)))), [rows]);
  const loss = keys.filter((k) => k.includes("loss"));
  const acc = keys.filter((k) => /acc|top1/.test(k) && !k.includes("loss"));
  if (!rows.length) return <p className="text-sm text-muted">El historial está vacío.</p>;
  return (
    <div className="grid gap-6 md:grid-cols-2">
      <LineChart rows={rows} keys={loss} title="Pérdida" />
      <LineChart rows={rows} keys={acc} title="Exactitud" chance={chancePct ?? null} />
    </div>
  );
}

export function Heatmap({ names, matrix }: { names: string[]; matrix: number[][] }) {
  const n = names.length;
  const cell = Math.max(10, Math.min(28, Math.floor(460 / Math.max(n, 1))));
  const pad = 40;
  const size = pad + n * cell;
  const rowSums = matrix.map((r) => r.reduce((a, b) => a + b, 0) || 1);
  const [hover, setHover] = useState<string | null>(null);
  return (
    <div className="min-w-0">
      <div className="overflow-x-auto">
        <svg width={size + 4} height={size + 4} role="img" aria-label="Matriz de confusión" className="ipa">
          {names.map((nm, i) => (
            <g key={nm + i}>
              <text x={pad - 4} y={pad + i * cell + cell * 0.7} fontSize={Math.min(11, cell * 0.6)} textAnchor="end" fill="var(--fg)">
                {nm}
              </text>
              <text x={pad + i * cell + cell / 2} y={pad - 6} fontSize={Math.min(11, cell * 0.6)} textAnchor="middle" fill="var(--fg)">
                {nm}
              </text>
            </g>
          ))}
          {matrix.map((row, i) =>
            row.map((v, j) => {
              const f = v / rowSums[i];
              return (
                <rect
                  key={`${i}-${j}`}
                  x={pad + j * cell}
                  y={pad + i * cell}
                  width={cell - 1}
                  height={cell - 1}
                  fill={i === j ? "var(--lexicon)" : "var(--sound)"}
                  fillOpacity={v ? 0.12 + 0.88 * f : 0.04}
                  onMouseEnter={() => setHover(`real ${names[i]} → predicho ${names[j]}: ${v} (${(f * 100).toFixed(0)} % de la fila)`)}
                  onMouseLeave={() => setHover(null)}
                />
              );
            }),
          )}
        </svg>
      </div>
      <p className="mt-1 min-h-5 text-xs text-muted">{hover ?? "Filas: clase real · columnas: predicha. Pasá el mouse por una celda."}</p>
    </div>
  );
}

export function Scatter({ points, colorOf }: { points: Json[]; colorOf?: (label: string) => string }) {
  const W = 420;
  const H = 320;
  const P = 16;
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const sx = (x: number) => P + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * P);
  const sy = (y: number) => H - P - ((y - y0) / (y1 - y0 || 1)) * (H - 2 * P);
  const labels = Array.from(new Set(points.map((p) => p.label)));
  const color = colorOf ?? ((l: string) => SERIES_COLORS[labels.indexOf(l) % SERIES_COLORS.length]);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-lg" role="img" aria-label="Espacio latente (PCA)">
      <rect x={0} y={0} width={W} height={H} fill="none" stroke="var(--line)" />
      {points.map((p, i) => (
        <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={3.5} fill={color(p.label)} fillOpacity={0.75}>
          <title>{p.label}</title>
        </circle>
      ))}
    </svg>
  );
}

export function ProgressBar({ value, color = "var(--sound)" }: { value: number; color?: string }) {
  return (
    <div className="h-2 w-full overflow-hidden rounded-full" style={{ background: "var(--line)" }} role="progressbar" aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}>
      <div className="h-full rounded-full transition-all" style={{ width: `${Math.round(value * 100)}%`, background: color }} />
    </div>
  );
}
