"use client";
// Opacidad medida por idioma, de experiments/opacity/opacity.json vía
// /api/data/opacity. Si todavía no existe, se dice "pendiente" y se muestra
// cómo se va a medir (PLAN_IPA.md §4). Nada se calcula acá.
import { useState } from "react";
import { Loading, useAppData } from "./AppData";
import type { Json } from "./api";
import { DocTable, Inline, Source } from "./Doc";
import { fmt, Pending, StateBadge, useApi } from "./ui";

/** Punto con intervalo por idioma, en un eje común (bits). Tooltip por punto. */
export function CiChart({ rows, unit = "bits" }: { rows: { lang: string; v: Json }[]; unit?: string }) {
  const { langColor, langLabel } = useAppData();
  const [hover, setHover] = useState<string | null>(null);
  const vals = rows.filter((r) => r.v?.value != null);
  if (!vals.length) return null;
  const max = Math.max(...vals.map((r) => (r.v.ci ? r.v.ci[1] : r.v.value))) * 1.15 || 1;
  const W = 520;
  const L = 78;
  const R = 16;
  const rowH = 34;
  const H = vals.length * rowH + 44;
  const x = (v: number) => L + (v / max) * (W - L - R);
  const ticks = [0, max / 4, max / 2, (3 * max) / 4].map((t) => Number(t.toPrecision(2)));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full max-w-xl" role="img" aria-label={`Valor e intervalo de confianza por idioma (${unit})`}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={6} y2={H - 36} style={{ stroke: "var(--line)" }} />
          <text x={x(t)} y={H - 22} textAnchor="middle" style={{ fill: "var(--muted)", fontSize: 11 }}>
            {fmt(t, 2)}
          </text>
        </g>
      ))}
      <text x={W - R} y={H - 4} textAnchor="end" style={{ fill: "var(--muted)", fontSize: 11 }}>
        {unit} · punto = valor, barra = IC 95 %
      </text>
      {vals.map((r, i) => {
        const y = 12 + i * rowH + rowH / 2 - 6;
        const c = langColor(r.lang);
        const on = hover === r.lang;
        return (
          <g key={r.lang} onMouseEnter={() => setHover(r.lang)} onMouseLeave={() => setHover(null)}>
            <rect x={0} y={y - rowH / 2} width={W} height={rowH} style={{ fill: on ? "color-mix(in srgb, var(--fg) 5%, transparent)" : "transparent" }} />
            <text x={L - 10} y={y + 4} textAnchor="end" style={{ fill: "var(--fg)", fontSize: 12 }}>
              {langLabel(r.lang)}
            </text>
            {r.v.ci ? <line x1={x(r.v.ci[0])} x2={x(r.v.ci[1])} y1={y} y2={y} style={{ stroke: c, strokeWidth: 2, strokeLinecap: "round" }} /> : null}
            <circle cx={x(r.v.value)} cy={y} r={5} style={{ fill: c, stroke: "var(--surface)", strokeWidth: 2 }} />
            {on ? (
              <text x={x(r.v.value)} y={y - 10} textAnchor="middle" style={{ fill: "var(--fg)", fontSize: 11, fontWeight: 600 }}>
                {fmt(r.v.value, 3)}
                {r.v.ci ? ` [${fmt(r.v.ci[0], 3)}; ${fmt(r.v.ci[1], 3)}]` : ""} {unit}
              </text>
            ) : null}
          </g>
        );
      })}
    </svg>
  );
}

/** Versión corta para la portada. */
export function OpacityStrip() {
  const { data } = useApi("/api/data/opacity");
  if (!data) return <Loading />;
  const principal = data.definition?.items?.[0];
  if (!data.exists || !data.summary?.length)
    return (
      <div className="space-y-2 text-sm">
        <StateBadge keyName="planificado" />
        {principal ? (
          <p className="leading-relaxed">
            <Inline text={principal.text} />
          </p>
        ) : null}
        <p className="text-xs text-muted">
          Pendiente: <code>{data.path}</code>. Se registra antes de entrenar.
        </p>
      </div>
    );
  return (
    <div className="space-y-1">
      <p className="text-xs text-muted">H(fonema | letra) por tipo, IC 95 %</p>
      <CiChart rows={data.summary.map((s: Json) => ({ lang: s.lang, v: s.H_PG_type }))} />
      <p className="text-xs text-muted">Fuente: {data.path}</p>
    </div>
  );
}

const MEASURES: { key: string; label: string }[] = [
  { key: "H_PG_type", label: "H(P|G), por tipo" },
  { key: "H_PG_token", label: "H(P|G), por token" },
  { key: "H_PG_ctx1", label: "H(P|G, ±1)" },
  { key: "H_GP", label: "H(G|P), escritura" },
  { key: "bayes_ceiling", label: "Techo de Bayes de S0" },
];

function vc(v: Json) {
  if (!v || v.value == null) return "—";
  return `${fmt(v.value, 3)}${v.ci ? ` [${fmt(v.ci[0], 3)}; ${fmt(v.ci[1], 3)}]` : ""}`;
}

/** Panel completo: resumen por idioma, gráfico con IC y tabla por letra. */
export function OpacityPanel() {
  const { langLabel, langColor } = useAppData();
  const { data } = useApi("/api/data/opacity");
  const [lang, setLang] = useState("es");
  const letters = useApi(data?.exists && data?.summary?.length ? `/api/data/opacity/letters?lang=${lang}` : null);
  if (!data) return <Loading />;
  if (data.error) return <p className="text-sm" style={{ color: "#c0392b" }}>{data.error}</p>;
  if (!data.exists || !data.summary?.length) return <Pending what="La opacidad medida" path={data.path} />;
  const langs: string[] = data.summary.map((s: Json) => s.lang);
  const table = {
    header: ["Medida", ...langs.map((l) => langLabel(l))],
    rows: MEASURES.filter((m) => data.summary.some((s: Json) => s[m.key])).map((m) => [m.label, ...data.summary.map((s: Json) => vc(s[m.key]))]),
  };
  return (
    <div className="space-y-5">
      <CiChart rows={data.summary.map((s: Json) => ({ lang: s.lang, v: s.H_PG_type }))} />
      <DocTable table={table} />
      {data.summary.some((s: Json) => s.complexity) ? (
        <details className="text-sm">
          <summary className="cursor-pointer font-semibold">Complejidad (aparte de la impredictibilidad)</summary>
          <pre className="mt-2 overflow-x-auto text-xs">{JSON.stringify(Object.fromEntries(data.summary.map((s: Json) => [s.lang, s.complexity])), null, 1)}</pre>
        </details>
      ) : null}
      <div>
        <div className="mb-2 flex flex-wrap items-center gap-2">
          <p className="text-sm font-semibold">Por letra</p>
          <div role="radiogroup" aria-label="Idioma" className="flex gap-1">
            {langs.map((l) => (
              <button
                key={l}
                role="radio"
                aria-checked={lang === l}
                onClick={() => setLang(l)}
                className="rounded-full border px-3 py-0.5 text-sm"
                style={{ borderColor: langColor(l), background: lang === l ? langColor(l) : "transparent", color: lang === l ? "white" : langColor(l) }}
              >
                {langLabel(l)}
              </button>
            ))}
          </div>
        </div>
        {letters.data ? (
          <div className="max-h-96 overflow-auto">
            <DocTable
              mono
              table={{
                header: letters.data.columns,
                rows: letters.data.rows.map((r: Json) => letters.data.columns.map((c: string) => (typeof r[c] === "number" ? (Number.isInteger(r[c]) ? String(r[c]) : fmt(r[c], 3)) : typeof r[c] === "object" ? JSON.stringify(r[c]) : String(r[c] ?? "")))),
              }}
            />
          </div>
        ) : (
          <p className="text-sm text-muted">{letters.err ?? "Cargando…"}</p>
        )}
      </div>
      <Source src={{ path: data.path }} />
    </div>
  );
}
