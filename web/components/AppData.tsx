"use client";
// Carga inicial compartida (meta, pasos, estado). Si falla, el error se
// muestra una sola vez en el layout y no cada página en "Cargando…".
import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { apiGet, type Json, type Step } from "./api";

type Ctx = {
  meta: Json | null;
  steps: Step[];
  status: Json | null;
  error: string | null;
  refreshStatus: () => void;
  stepById: (id: string) => Step | undefined;
  langColor: (code: string | null | undefined) => string;
  langLabel: (code: string | null | undefined) => string;
};

const AppCtx = createContext<Ctx | null>(null);

export function AppDataProvider({ children }: { children: React.ReactNode }) {
  const [meta, setMeta] = useState<Json | null>(null);
  const [steps, setSteps] = useState<Step[]>([]);
  const [status, setStatus] = useState<Json | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshStatus = useCallback(() => {
    apiGet("/api/status").then(setStatus).catch(() => undefined);
  }, []);

  useEffect(() => {
    Promise.all([apiGet("/api/meta"), apiGet<Step[]>("/api/steps"), apiGet("/api/status")])
      .then(([m, s, st]) => {
        setMeta(m);
        setSteps(s);
        setStatus(st);
      })
      .catch((e) => setError(String(e?.message ?? e)));
  }, []);

  const value: Ctx = {
    meta,
    steps,
    status,
    error,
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

export function ApiErrorBanner() {
  const { error } = useAppData();
  if (!error) return null;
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
