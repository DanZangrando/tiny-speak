"use client";
import { useAppData } from "./AppData";
import type { Json } from "./api";

export function Pill({ color, children, title }: { color: string; children: React.ReactNode; title?: string }) {
  return (
    <span
      title={title}
      className="inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium whitespace-nowrap"
      style={{ borderColor: color, color }}
    >
      <span className="inline-block h-2 w-2 rounded-full" style={{ background: color }} />
      {children}
    </span>
  );
}

export function ControlBadge({ control }: { control: Json | null | undefined }) {
  if (!control) return <Pill color="var(--muted)">Sin control declarado</Pill>;
  return (
    <Pill color={control.color} title={control.help}>
      {control.label}
    </Pill>
  );
}

/** Compuerta de un juez (TinyEars): estado de judge_gate.json, con el motivo en el título. */
export function JudgeBadge({ gate, forced = false }: { gate: Json | null | undefined; forced?: boolean }) {
  const { meta } = useAppData();
  if (!gate) return null;
  const s = meta?.judge_states?.[gate.state];
  const f = forced ? meta?.judge_states?.forzado : null;
  const detail = gate.passed ? `${gate.metric} = ${gate.value} (umbral ${gate.threshold}, ${gate.split})` : gate.reason;
  return (
    <span className="inline-flex flex-wrap gap-1">
      <Pill color={s?.color ?? "var(--muted)"} title={[s?.help, detail].filter(Boolean).join(" ")}>
        {s?.label ?? gate.state}
      </Pill>
      {f ? (
        <Pill color={f.color} title={f.help}>
          {f.label}
        </Pill>
      ) : null}
    </span>
  );
}

export function RunStateBadge({ status }: { status: string }) {
  const { meta } = useAppData();
  const s = meta?.run_states?.[status];
  return <Pill color={s?.color ?? "var(--muted)"}>{s?.label ?? status}</Pill>;
}

export function DataStateBadge({ state }: { state: string }) {
  const { meta } = useAppData();
  const s = meta?.data_states?.[state];
  return <Pill color={s?.color ?? "var(--muted)"}>{s?.label ?? state}</Pill>;
}

export function LangPill({ code }: { code: string | null | undefined }) {
  const { langColor, langLabel } = useAppData();
  if (!code) return <span className="text-muted">todos</span>;
  return <Pill color={langColor(code)}>{langLabel(code)}</Pill>;
}

export function ControlBox({ control, title }: { control: Json | null | undefined; title?: string }) {
  if (!control) return null;
  return (
    <div className="card border-l-4 p-3 text-sm" style={{ borderLeftColor: control.color }}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-semibold">{title ?? "Estado de control"}</span>
        <ControlBadge control={control} />
      </div>
      {control.detail ? <p className="mt-1.5 leading-relaxed text-muted">{control.detail}</p> : null}
      <p className="mt-1 text-xs text-muted">Fuente: pipeline.yaml</p>
    </div>
  );
}

export function Notice({ tone = "info", children }: { tone?: "info" | "warn" | "error"; children: React.ReactNode }) {
  const color = tone === "error" ? "#c0392b" : tone === "warn" ? "#c98a12" : "var(--ink)";
  return (
    <div className="card border-l-4 p-3 text-sm leading-relaxed" style={{ borderLeftColor: color }}>
      {children}
    </div>
  );
}
