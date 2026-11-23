"use client";
import { useEffect, useRef, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { apiGet, qs, type Json } from "@/components/api";
import { DataStateBadge, Notice } from "@/components/Badges";
import { StepHeader } from "@/components/StepPage";
import { DocBlocks, Inline } from "@/components/Doc";
import { Card, PageHeader, SectionTitle, StateBadge, useApi } from "@/components/ui";
import { RunsTable, StepRunner, useRuns } from "@/components/StepRunner";

/** La unidad visual (letra o grafema multiletra) es una decisión del plan: se lee de PLAN_IPA.md, no se escribe acá. */
function UnitDecision() {
  const { data } = useApi("/api/project/decisions");
  const d = data?.items?.find((x: Json) => x.id === "ipa-2");
  return (
    <div className="flex flex-wrap items-start gap-2 text-xs text-muted">
      <span>
        El código actual renderiza cada grafema del inventario (dígrafos incluidos) como un solo glifo: la segmentación viene dada.
      </span>
      {d ? (
        <span className="flex min-w-0 flex-wrap items-start gap-2">
          <StateBadge keyName={d.state} />
          <span className="min-w-0">
            {d.file}, decisión {d.n}: <Inline text={d.text} />
          </span>
        </span>
      ) : null}
    </div>
  );
}

function Explorer() {
  const { meta } = useAppData();
  const [lang, setLang] = useState("es");
  const [ds, setDs] = useState<Json | null>(null);
  const [g, setG] = useState("");
  const [samples, setSamples] = useState<Json[] | null>(null);
  const ctl = useRef<AbortController | null>(null);

  useEffect(() => {
    setDs(null);
    apiGet(`/api/datasets/visual${qs({ lang })}`)
      .then((d) => {
        setDs(d);
        setG(d.graphemes[0]?.grapheme ?? "");
      })
      .catch(() => undefined);
  }, [lang]);

  useEffect(() => {
    if (!g) return;
    ctl.current?.abort();
    const ac = new AbortController();
    ctl.current = ac;
    setSamples(null);
    apiGet(`/api/datasets/visual/samples${qs({ grapheme: g })}`, ac.signal)
      .then((d) => setSamples(d.samples))
      .catch(() => undefined);
  }, [g]);

  return (
    <section className="card space-y-3 p-4">
      <h3 className="font-semibold">Grafemas del inventario, por idioma</h3>
      <div role="radiogroup" aria-label="Idioma" className="flex flex-wrap gap-1 text-sm">
        {(meta?.languages ?? []).map((l: Json) => (
          <button
            key={l.code}
            role="radio"
            aria-checked={lang === l.code}
            onClick={() => setLang(l.code)}
            className="rounded-full border px-3 py-1"
            style={{ borderColor: l.color, background: lang === l.code ? l.color : "transparent", color: lang === l.code ? "white" : l.color }}
          >
            {l.label}
          </button>
        ))}
      </div>
      {!ds ? (
        <Loading />
      ) : (
        <>
          <p className="flex flex-wrap items-center gap-2 text-sm">
            {ds.summary.graphemes}/{ds.summary.graphemes_expected} grafemas del alfabeto listados · {ds.summary.files_on_disk}/{ds.summary.files_listed} imágenes en
            disco <DataStateBadge state={ds.summary.state} />
          </p>
          <UnitDecision />
          <div className="ipa flex flex-wrap gap-1">
            {ds.graphemes.map((x: Json) => (
              <button
                key={x.grapheme}
                type="button"
                onClick={() => setG(x.grapheme)}
                title={`${x.files_on_disk}/${x.files_listed} imágenes`}
                className="min-w-9 rounded border px-2 py-1 text-sm"
                style={{
                  borderColor: x.files_listed ? (x.files_on_disk ? "var(--lexicon)" : "#c0392b") : "var(--line)",
                  background: g === x.grapheme ? "color-mix(in srgb, var(--ink) 15%, transparent)" : undefined,
                  fontWeight: g === x.grapheme ? 700 : undefined,
                }}
              >
                {x.grapheme}
              </button>
            ))}
          </div>
          {!samples ? (
            <Loading />
          ) : samples.length === 0 ? (
            <p className="text-sm text-muted">Sin imágenes listadas para «{g}».</p>
          ) : (
            <ul className="grid grid-cols-3 gap-2 sm:grid-cols-5 lg:grid-cols-8">
              {samples.map((s) => (
                <li key={s.sample_id} className="rounded border p-1 text-center text-[11px]" style={{ borderColor: "var(--line)" }}>
                  {s.exists ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img alt={`${g} #${s.index}`} src={`/api/media/image${qs({ sample_id: s.sample_id })}`} className="mx-auto h-16 w-16" style={{ imageRendering: "pixelated" }} />
                  ) : (
                    <div className="mx-auto flex h-16 w-16 items-center justify-center rounded" style={{ background: "var(--bg)", color: "#c0392b" }}>
                      falta
                    </div>
                  )}
                  <p className="mt-0.5 text-muted">
                    {s.params?.font} · {Math.round(s.params?.rotation ?? 0)}°
                  </p>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </section>
  );
}

export default function LetrasPage() {
  const { stepById } = useAppData();
  const step = stepById("render_graphemes");
  const { runs, reload } = useRuns("render_graphemes");
  const plan = useApi("/api/docs/plan_datos/grafemas");
  if (!step) return <Loading />;
  return (
    <div className="space-y-12">
      <PageHeader eyebrow="Datos · 1" color="var(--ink)" title={plan.data?.title ?? "Letras"} lead="Las imágenes de letras que aprende a reconocer TinyEyes, el ojo del modelo." />
      <section>
        <SectionTitle title="Plan">
          <StateBadge keyName="planificado" />
        </SectionTitle>
        <Card accent="var(--ink)">{plan.data ? <DocBlocks blocks={plan.data.blocks} /> : <Loading />}</Card>
        <p className="mt-1 text-xs text-muted">Fuente: PLAN_DATOS.md § {plan.data?.title}</p>
      </section>
      <section className="space-y-4">
        <SectionTitle title="Lo que hay hoy en el código" />
        <StepHeader step={step} accent="var(--ink)" sub />
        <Explorer />
        <details className="card p-4">
          <summary className="cursor-pointer font-semibold">Generar las imágenes con el código actual</summary>
          <div className="mt-3 space-y-3">
            <Notice tone="warn">
              <strong>Borra data/visual/</strong> antes de empezar. No arranca mientras haya un entrenamiento corriendo. Sin semilla.
            </Notice>
            <StepRunner step={step} accent="var(--ink)" onLaunched={reload} />
            <h3 className="font-semibold">Generaciones</h3>
            {runs ? <RunsTable runs={runs} /> : <Loading />}
          </div>
        </details>
      </section>
    </div>
  );
}
