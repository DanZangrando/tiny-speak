"use client";
// Piezas de presentación comunes: encabezado de página, tarjeta, título de
// sección, estado con etiqueta y redirección de URLs viejas.
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { useAppData } from "./AppData";
import { ApiError, apiGet, type Json } from "./api";
import { Pill } from "./Badges";

export function PageHeader({ eyebrow, title, lead, color = "var(--muted)", children }: { eyebrow?: string; title: React.ReactNode; lead?: React.ReactNode; color?: string; children?: React.ReactNode }) {
  return (
    <header className="mb-8 space-y-2">
      {eyebrow ? (
        <p className="text-xs font-semibold tracking-wider uppercase" style={{ color }}>
          {eyebrow}
        </p>
      ) : null}
      <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">{title}</h1>
      {lead ? <div className="max-w-3xl leading-relaxed text-muted">{lead}</div> : null}
      {children}
    </header>
  );
}

export function SectionTitle({ n, title, children, id }: { n?: number | string; title: React.ReactNode; children?: React.ReactNode; id?: string }) {
  return (
    <div id={id} className="mb-3 flex scroll-mt-28 flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
      <h2 className="text-lg font-bold sm:text-xl">
        {n != null ? <span className="mr-2 text-muted tabular-nums">{n}</span> : null}
        {title}
      </h2>
      {children}
    </div>
  );
}

export function Card({ children, accent, className = "", dashed = false }: { children: React.ReactNode; accent?: string; className?: string; dashed?: boolean }) {
  return (
    <div className={`card p-4 sm:p-5 ${accent ? "border-l-4" : ""} ${dashed ? "border-dashed" : ""} ${className}`} style={accent ? { borderLeftColor: accent } : undefined}>
      {children}
    </div>
  );
}

/** Estado de una parte del proyecto (tabla de api/states.py → /api/meta). */
export function StateBadge({ state, keyName }: { state?: Json; keyName?: string }) {
  const { meta } = useAppData();
  const s = state ?? (keyName ? { key: keyName, ...(meta?.phase_states?.[keyName] ?? {}) } : null);
  if (!s) return null;
  return (
    <Pill color={s.color ?? "var(--muted)"} title={s.help}>
      {s.label ?? s.key}
    </Pill>
  );
}

export function Pending({ what, path }: { what: string; path?: string }) {
  return (
    <div className="card flex flex-wrap items-center gap-2 border-dashed p-4 text-sm">
      <StateBadge keyName="planificado" />
      <span>
        {what} todavía no existe{path ? (
          <>
            {" "}
            (<code>{path}</code>)
          </>
        ) : null}
        . Cuando se genere, aparece acá.
      </span>
    </div>
  );
}

export function useApi<T = Json>(url: string | null) {
  const [data, setData] = useState<T | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    if (!url) return;
    const ac = new AbortController();
    setData(null);
    setErr(null);
    apiGet<T>(url, ac.signal)
      .then(setData)
      .catch((e) => {
        if (e?.name !== "AbortError") setErr(e instanceof ApiError ? e.message : String(e));
      });
    return () => ac.abort();
  }, [url]);
  return { data, err };
}

/** Las URL viejas siguen andando: redirigen a la sección nueva conservando ?query y #ancla. */
export function Redirect({ to }: { to: string }) {
  const router = useRouter();
  useEffect(() => {
    router.replace(`${to}${window.location.search}${window.location.hash}`);
  }, [router, to]);
  return (
    <p className="text-sm text-muted">
      Esta página se movió a <Link className="underline" href={to}>{to}</Link>.
    </p>
  );
}

export function LinkCard({ href, title, children, color = "var(--line)", n }: { href: string; title: React.ReactNode; children?: React.ReactNode; color?: string; n?: number | string }) {
  return (
    <Link href={href} className="card group block h-full border-t-4 p-4 transition-shadow hover:shadow-md" style={{ borderTopColor: color }}>
      <p className="flex items-baseline gap-2 font-semibold">
        {n != null ? <span className="text-sm text-muted tabular-nums">{n}</span> : null}
        <span className="group-hover:underline">{title}</span>
      </p>
      {children ? <div className="mt-1.5 text-sm text-muted">{children}</div> : null}
    </Link>
  );
}

export function fmt(v: number | null | undefined, d = 2): string {
  return v == null || Number.isNaN(v) ? "—" : v.toLocaleString("es-AR", { minimumFractionDigits: d, maximumFractionDigits: d });
}
