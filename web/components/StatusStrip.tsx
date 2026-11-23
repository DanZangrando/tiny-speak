"use client";
import Link from "next/link";
import { useEffect } from "react";
import { useAppData } from "./AppData";
import { Pill } from "./Badges";

// Barra de estado: GPU, cola y worker. Se refresca cada 5 s.
export function StatusStrip() {
  const { status, refreshStatus, error } = useAppData();
  useEffect(() => {
    const t = setInterval(refreshStatus, 5000);
    return () => clearInterval(t);
  }, [refreshStatus]);
  if (error || !status) return null;
  const gpu = status.gpu ?? {};
  return (
    <Link href="/entrenamiento/corridas/" className="hidden items-center gap-2 xl:flex" title="Ver corridas">
      <Pill color={gpu.busy ? "var(--sound)" : gpu.available ? "var(--lexicon)" : "var(--muted)"}>
        GPU {gpu.available === false ? "no disponible" : gpu.busy ? "ocupada" : "libre"}
      </Pill>
      {status.queue?.queued ? <Pill color="var(--muted)">{status.queue.queued} en cola</Pill> : null}
      {!status.worker_alive ? <Pill color="#c0392b">worker apagado</Pill> : null}
    </Link>
  );
}
