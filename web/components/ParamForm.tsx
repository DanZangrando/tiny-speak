"use client";
// Formulario dibujado desde el esquema de /api/steps. No hay rangos ni textos
// escritos acá: todo sale de cada `param` (min, max, step, choices, help, source).
import type { Json, Param } from "./api";

const SECTION_LABEL: Record<string, string> = {
  entrenamiento: "Entrenamiento",
  arquitectura: "Arquitectura",
  "aumentación": "Aumentación",
  experimento: "Experimento",
};

function num(v: string): number | string {
  if (v.trim() === "") return "";
  const n = Number(v);
  return Number.isFinite(n) ? n : v;
}

function Field({
  p,
  value,
  onChange,
  warning,
  origin,
  accent,
}: {
  p: Param;
  value: Json;
  onChange: (v: Json) => void;
  warning?: string;
  origin?: string;
  accent: string;
}) {
  const id = `param-${p.key}`;
  const range = p.min != null && p.max != null ? `${p.min} – ${p.max}${p.unit ? ` ${p.unit}` : ""}` : null;
  let control: React.ReactNode;
  if (p.type === "derived") {
    control = <p className="text-sm text-muted">No se elige.</p>;
  } else if (p.type === "int" || p.type === "float") {
    const log = p.scale === "log";
    control = (
      <div className="flex items-center gap-2">
        {!log && p.min != null && p.max != null ? (
          <input
            type="range"
            aria-label={`${p.label} (deslizador)`}
            className="min-w-0 flex-1"
            min={p.min}
            max={p.max}
            step={p.step ?? (p.type === "int" ? 1 : "any")}
            value={typeof value === "number" ? value : Number(p.default)}
            onChange={(e) => onChange(Number(e.target.value))}
          />
        ) : null}
        <input
          id={id}
          type="number"
          className={log ? "w-36" : "w-24"}
          min={p.min ?? undefined}
          max={p.max ?? undefined}
          step={p.step ?? "any"}
          value={value ?? ""}
          onChange={(e) => onChange(num(e.target.value))}
        />
      </div>
    );
  } else if (p.type === "range") {
    const v: number[] = Array.isArray(value) ? value : (p.default as number[]);
    control = (
      <div className="flex flex-wrap items-center gap-2">
        <input id={id} type="number" aria-label={`${p.label}: mínimo`} className="w-24" min={p.min ?? undefined} max={p.max ?? undefined} step={p.step ?? "any"} value={v[0] ?? ""} onChange={(e) => onChange([num(e.target.value), v[1]])} />
        <span className="text-muted">a</span>
        <input type="number" aria-label={`${p.label}: máximo`} className="w-24" min={p.min ?? undefined} max={p.max ?? undefined} step={p.step ?? "any"} value={v[1] ?? ""} onChange={(e) => onChange([v[0], num(e.target.value)])} />
      </div>
    );
  } else if (p.type === "choice") {
    control = (
      <select id={id} value={value ?? ""} onChange={(e) => onChange(e.target.value)} className="max-w-full">
        {(p.choices ?? []).map((c) => (
          <option key={c} value={c}>
            {c}
          </option>
        ))}
      </select>
    );
  } else if (p.type === "multichoice") {
    const v: string[] = Array.isArray(value) ? value : [];
    control = (
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        {(p.choices ?? []).map((c) => (
          <label key={c} className="flex items-center gap-1.5 text-sm">
            <input type="checkbox" checked={v.includes(c)} onChange={(e) => onChange(e.target.checked ? [...v, c] : v.filter((x) => x !== c))} />
            {c}
          </label>
        ))}
      </div>
    );
  } else {
    control = <input id={id} value={value ?? ""} onChange={(e) => onChange(e.target.value)} />;
  }
  return (
    <div className="min-w-0 py-2" style={{ ["--accent" as string]: accent }}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-3">
        <label htmlFor={id} className="text-sm font-medium">
          {p.label} <code className="text-xs text-muted">{p.key}</code>
        </label>
        {range ? <span className="text-xs text-muted">{range}</span> : null}
      </div>
      <div className="mt-1">{control}</div>
      {p.help ? <p className="mt-1 text-xs leading-snug text-muted">{p.help}</p> : null}
      <p className="mt-0.5 text-[11px] text-muted">
        Fuente: {p.source}
        {origin ? ` · valor ${origin === "config" ? "guardado en master_dataset_config.json" : "por defecto"}` : ""}
      </p>
      {warning ? (
        <p className="mt-1 text-xs font-medium" style={{ color: "#c0392b" }}>
          {warning}
        </p>
      ) : null}
    </div>
  );
}

export function ParamForm({
  params,
  values,
  onChange,
  warnings = [],
  origin = {},
  accent = "var(--ink)",
}: {
  params: Param[];
  values: Record<string, Json>;
  onChange: (v: Record<string, Json>) => void;
  warnings?: Json[];
  origin?: Record<string, string>;
  accent?: string;
}) {
  const sections = Array.from(new Set(params.map((p) => p.section)));
  const warnOf = (k: string) =>
    warnings
      .filter((w) => String(w.key).split(",").includes(k))
      .map((w) => w.message)
      .join(" ");
  return (
    <div className="grid gap-4 md:grid-cols-2">
      {sections.map((s) => (
        <fieldset key={s} className="min-w-0">
          <legend className="mb-1 text-xs font-semibold tracking-wide text-muted uppercase">{SECTION_LABEL[s] ?? s}</legend>
          <div className="divide-y" style={{ borderColor: "var(--line)" }}>
            {params
              .filter((p) => p.section === s)
              .map((p) => (
                <Field
                  key={p.key}
                  p={p}
                  accent={accent}
                  value={values[p.key]}
                  origin={origin[p.key]}
                  warning={warnOf(p.key)}
                  onChange={(v) => onChange({ ...values, [p.key]: v })}
                />
              ))}
          </div>
        </fieldset>
      ))}
    </div>
  );
}
