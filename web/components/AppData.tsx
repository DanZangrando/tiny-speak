"use client";
// Carga inicial compartida (meta, pasos, estado). Si falla, el error se
// muestra una sola vez en el layout y no cada página en "Cargando…".
// En modo resultados primero se elige la corrida publicada (/paquete/index.json) y
// se lee su manifiesto; recién entonces se muestran las páginas (PackageGate).
import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { apiGet, type Json, type Step } from "./api";
import { packageBase, RESULTS_MODE, setCurrentPackage, STORAGE_KEY } from "./mode";

/** Una corrida publicada, tal como la lista el índice del paquete (scripts/publish_results.py). */
export type PublishedRun = {
  id: string;
  kind: string;
  citable: boolean;
  status: string;
  started: string | null;
  finished: string | null;
  published: string;
  commit: string | null;
  dirty: boolean | null;
  note: string;
  config: string | null;
};

export type PackageState = {
  runs: PublishedRun[];
  current: PublishedRun;
  manifest: Json | null;
};

type Ctx = {
  meta: Json | null;
  steps: Step[];
  status: Json | null;
  error: string | null;
  pkg: PackageState | null;
  selectRun: (id: string) => void;
  refreshStatus: () => void;
  stepById: (id: string) => Step | undefined;
  langColor: (code: string | null | undefined) => string;
  langLabel: (code: string | null | undefined) => string;
};

const AppCtx = createContext<Ctx | null>(null);

async function readJson(url: string): Promise<Json | null> {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) return null;
  return res.json();
}

/** Lee los índices del paquete y elige la corrida: ?corrida=, la última elegida o la de por defecto. */
async function loadPackage(): Promise<PackageState> {
  const [main, pruebas] = await Promise.all([readJson("/paquete/index.json"), readJson("/paquete/index-pruebas.json")]);
  const runs: PublishedRun[] = [...(main?.runs ?? []), ...(pruebas?.runs ?? [])];
  if (!runs.length) {
    throw new Error("No hay corridas publicadas en /paquete/ (falta index.json). Se publican con scripts/publish_results.py.");
  }
  const asked = new URLSearchParams(window.location.search).get("corrida");
  const saved = window.localStorage.getItem(STORAGE_KEY);
  const id = [asked, saved].find((x) => x && runs.some((r) => r.id === x)) ?? main?.default ?? pruebas?.default ?? runs[0].id;
  const current = runs.find((r) => r.id === id) ?? runs[0];
  setCurrentPackage(current.id);
  const manifest = await readJson(`${packageBase(current.id)}/manifest.json`);
  return { runs, current, manifest };
}

export function AppDataProvider({ children }: { children: React.ReactNode }) {
  const [meta, setMeta] = useState<Json | null>(null);
  const [steps, setSteps] = useState<Step[]>([]);
  const [status, setStatus] = useState<Json | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pkg, setPkg] = useState<PackageState | null>(null);

  const refreshStatus = useCallback(() => {
    if (RESULTS_MODE) return; // sin API: no hay GPU, cola ni worker que mirar
    apiGet("/api/status").then(setStatus).catch(() => undefined);
  }, []);

  useEffect(() => {
    if (RESULTS_MODE) {
      loadPackage()
        .then(async (p) => {
          const [m, s] = await Promise.all([apiGet("/api/meta"), apiGet<Step[]>("/api/steps")]);
          setMeta(m);
          setSteps(s);
          setPkg(p);
        })
        .catch((e) => setError(String(e?.message ?? e)));
      return;
    }
    Promise.all([apiGet("/api/meta"), apiGet<Step[]>("/api/steps"), apiGet("/api/status")])
      .then(([m, s, st]) => {
        setMeta(m);
        setSteps(s);
        setStatus(st);
      })
      .catch((e) => setError(String(e?.message ?? e)));
  }, []);

  const selectRun = useCallback((id: string) => {
    window.localStorage.setItem(STORAGE_KEY, id);
    // Recargar: todas las páginas vuelven a leer del paquete elegido (y se va ?corrida=)
    const url = new URL(window.location.href);
    url.searchParams.delete("corrida");
    window.location.assign(url.toString());
  }, []);

  const value: Ctx = {
    meta,
    steps,
    status,
    error,
    pkg,
    selectRun,
    refreshStatus,
    stepById: (id) => steps.find((s) => s.id === id),
    langColor: (code) => meta?.languages?.find((l: Json) => l.code === code)?.color ?? "var(--muted)",
    langLabel: (code) => meta?.languages?.find((l: Json) => l.code === code)?.label ?? code ?? "—",
  };
  return <AppCtx.Provider value={value}>{children}</AppCtx.Provider>;
}

export function useAppData(): Ctx {
  const c = useContext(AppCtx);
  if (!c) throw new Error("useAppData fuera de AppDataProvider");
  return c;
}

/** En modo resultados, las páginas esperan a que se elija la corrida publicada. */
export function PackageGate({ children }: { children: React.ReactNode }) {
  const { pkg, error } = useAppData();
  if (!RESULTS_MODE) return <>{children}</>;
  if (error) return null;
  if (!pkg) return <p className="text-sm text-muted">Leyendo el paquete de resultados…</p>;
  return <>{children}</>;
}

export function ApiErrorBanner() {
  const { error } = useAppData();
  if (!error) return null;
  if (RESULTS_MODE) {
    return (
      <div role="alert" className="card mb-6 border-l-4 p-4" style={{ borderLeftColor: "#c0392b" }}>
        <p className="font-semibold">No se pudo leer el paquete de resultados.</p>
        <p className="mt-1 text-sm text-muted">
          Modo resultados: la app lee los JSON publicados en <code>/paquete/</code>, sin la API. Detalle: {error}
        </p>
      </div>
    );
  }
  return (
    <div role="alert" className="card mb-6 border-l-4 p-4" style={{ borderLeftColor: "#c0392b" }}>
      <p className="font-semibold">La API no responde.</p>
      <p className="mt-1 text-sm text-muted">
        Levantala desde la raíz del proyecto con <code>.venv/bin/python -m api</code> (o{" "}
        <code>.venv/bin/uvicorn api.main:app</code> para desarrollo) y recargá la página. Detalle: {error}
      </p>
    </div>
  );
}

export function Loading({ what = "Cargando…" }: { what?: string }) {
  const { error } = useAppData();
  if (error) return null;
  return <p className="text-sm text-muted">{what}</p>;
}
