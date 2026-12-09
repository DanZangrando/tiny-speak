"use client";
// Piezas del modo «resultados» (sin API): la barra con la corrida publicada que se mira,
// el aviso de lo que no está en el paquete y los reemplazos de lo que necesita la API.
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { useAppData } from "./AppData";
import { Pill } from "./Badges";
import { MISSING_EVENT, packageBase, RESULTS_MODE } from "./mode";

/** Fecha ISO del manifiesto, legible («2026-12-08 10:50»). Sólo formato: no se calcula nada. */
export function when(iso: string | null | undefined): string {
  return iso ? iso.replace("T", " ").slice(0, 16) : "—";
}

/** Modo procesamiento: las cifras son de la exploración (runs/ y experiments/ del repo), no citables. */
export function ExplorationBar() {
  if (RESULTS_MODE) return null;
  return (
    <div className="border-t text-xs" style={{ borderColor: "var(--line)", background: "color-mix(in srgb, #b7791f 10%, var(--bg))" }}>
      <p className="mx-auto max-w-6xl px-4 py-1.5">
        <span className="font-semibold tracking-wide uppercase">Modo procesamiento · exploración</span> — las cifras de estas páginas salen de <code>runs/</code> y <code>experiments/</code> del repo. Las citables son las de la corrida del experimento:{" "}
        <Link className="underline" href="/resultados/experimento/">Resultados › Experimento</Link>.
      </p>
    </div>
  );
}

/** Barra visible en todas las páginas del modo resultados: modo, corrida, fechas, commit y si es citable. */
export function ResultsBar() {
  const { pkg, meta, selectRun } = useAppData();
  if (!RESULTS_MODE) return null;
  const kinds = meta?.experiment_kinds ?? {};
  const states = meta?.experiment_states ?? {};
  const r = pkg?.current;
  const kind = r ? kinds[r.kind] : null;
  const st = r ? states[r.status] : null;
  return (
    <div className="border-t text-xs" style={{ borderColor: "var(--line)", background: "color-mix(in srgb, var(--ink) 6%, var(--bg))" }}>
      <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-3 gap-y-1.5 px-4 py-1.5">
        <span className="font-semibold tracking-wide uppercase" style={{ color: "var(--ink)" }} title="Sin API: se leen los JSON publicados del experimento">
          Modo resultados
        </span>
        {r ? (
          <>
            <label className="flex items-center gap-1.5">
              <span className="sr-only">Corrida publicada</span>
              <select
                value={r.id}
                onChange={(e) => selectRun(e.target.value)}
                className="rounded border px-1.5 py-0.5 font-mono text-xs"
                aria-label="Corrida publicada"
              >
                {pkg!.runs.map((x) => (
                  <option key={x.id} value={x.id}>
                    {x.id}
                    {x.citable ? "" : " (prueba)"}
                  </option>
                ))}
              </select>
            </label>
            {kind ? (
              <Pill color={kind.color} title={kind.help}>
                {kind.label}
              </Pill>
            ) : null}
            {st ? (
              <Pill color={st.color} title={st.help}>
                {st.label}
              </Pill>
            ) : (
              <span>{r.status}</span>
            )}
            <span title="Inicio y fin de la corrida (manifest.json)">
              Corrida: {when(r.started)} → {r.finished ? when(r.finished) : "sin terminar"}
            </span>
            <span title="Cuándo se generó este paquete (scripts/publish_results.py)">Publicada: {when(r.published)}</span>
            <span title={r.commit ?? ""}>
              Commit <code>{r.commit ? r.commit.slice(0, 7) : "—"}</code>
              {r.dirty ? <span style={{ color: "#c0392b" }}> con cambios</span> : null}
            </span>
            <Link href="/resultados/experimento/" className="underline">
              manifiesto y etapas
            </Link>
          </>
        ) : null}
      </div>
    </div>
  );
}

/** Lista lo que pidió esta página y no está en el paquete (se ve con la API, en modo procesamiento). */
export function MissingNotice() {
  const path = usePathname();
  const { pkg } = useAppData();
  const [missing, setMissing] = useState<string[]>([]);
  useEffect(() => setMissing([]), [path]);
  useEffect(() => {
    if (!RESULTS_MODE) return;
    const on = (e: Event) => {
      const p = String((e as CustomEvent).detail ?? "");
      setMissing((m) => (m.includes(p) ? m : [...m, p]));
    };
    window.addEventListener(MISSING_EVENT, on);
    return () => window.removeEventListener(MISSING_EVENT, on);
  }, []);
  if (!RESULTS_MODE || !missing.length) return null;
  return (
    <div role="status" className="card mb-6 border-l-4 p-3 text-sm" style={{ borderLeftColor: "#c98a12" }}>
      <p className="font-semibold">Parte de esta página no está en el paquete de {pkg?.current.id ?? "la corrida"}.</p>
      <p className="mt-1 text-muted">
        El paquete guarda las tablas de resultados, el método y los datos resumidos. Lo que no se publicó (búsquedas, audio, imágenes de letras, otras páginas de una
        lista) se ve en modo procesamiento, con la API, en la PC donde se corrió.
      </p>
      <details className="mt-1">
        <summary className="cursor-pointer text-xs text-muted">Consultas sin datos ({missing.length})</summary>
        <ul className="mt-1 space-y-0.5 text-xs">
          {missing.map((m) => (
            <li key={m}>
              <code className="break-all">{m}</code>
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}

/** Reemplaza una parte que necesita la API (lanzar, parámetros, audio) en modo resultados. */
export function OnlyProcessing({ what, children }: { what: string; children: React.ReactNode }) {
  if (!RESULTS_MODE) return <>{children}</>;
  return (
    <p className="rounded border border-dashed p-3 text-sm text-muted" style={{ borderColor: "var(--line)" }}>
      {what}: sólo en modo procesamiento (con la API, en la PC del experimento). Acá se mira lo publicado.
    </p>
  );
}

/** Enlace a un archivo del paquete de la corrida elegida (figuras, paper). */
export function packageFileUrl(rel: string): string {
  return `${packageBase()}/${rel.split("/").map(encodeURIComponent).join("/")}`;
}
