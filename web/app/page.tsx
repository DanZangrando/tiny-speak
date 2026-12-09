"use client";
// Portada: la pregunta, el proceso de lectura con sus jueces, la hipótesis y la corrida
// citable del experimento. Todo el contenido sale de la API (paper, pipeline.yaml,
// corridas/<ID>/manifest.json); acá sólo hay rótulos.
import Link from "next/link";
import { Loading, useAppData } from "@/components/AppData";
import type { Json } from "@/components/api";
import { DocBlocks, Inline, Source } from "@/components/Doc";
import { OpacityStrip } from "@/components/Opacity";
import { ProcessDiagram } from "@/components/ProcessDiagram";
import { RESULTS_MODE } from "@/components/mode";
import { Card, SectionTitle, useApi } from "@/components/ui";

/** La corrida citable: en modo resultados, la del paquete elegido; con la API, el último EXP citable. */
function Status() {
  const { pkg } = useAppData();
  const list = useApi(RESULTS_MODE ? null : "/api/experiments");
  const id: string | null = RESULTS_MODE
    ? pkg?.current?.id ?? null
    : (list.data?.rows ?? []).find((r: Json) => r.citable && r.status === "completa")?.id ?? null;
  const { data: r } = useApi(id ? `/api/experiments/${encodeURIComponent(id)}` : null);
  if (!RESULTS_MODE && list.data && !id) return <Card><p className="text-sm text-muted">Todavía no hay una corrida citable completa en corridas/.</p></Card>;
  if (!r) return <Loading />;
  const stages: Json[] = r.stages ?? [];
  const done = stages.filter((s) => s.status === "hecha").length;
  return (
    <Card accent="var(--lexicon)">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <p className="font-mono text-xl font-bold">{r.id}</p>
        <p className="text-sm">
          {r.status} · {done} de {stages.length} etapas · {r.started?.slice(0, 10)} · {Math.round((r.seconds ?? 0) / 60)} min · commit <code>{r.git?.commit?.slice(0, 7)}</code>
          {r.citable ? " · citable" : " · prueba (no citable)"}
        </p>
      </div>
      {r.note ? <p className="mt-1 text-sm text-muted">{r.note}</p> : null}
      <ol className="mt-3 flex flex-wrap gap-1.5 text-xs">
        {stages.map((s, i) => (
          <li key={s.id} className="rounded border px-2 py-0.5" title={s.label} style={{ borderColor: s.status === "hecha" ? "var(--lexicon)" : "var(--line)" }}>
            <span className="text-muted tabular-nums">{i + 1}</span> {s.id.replaceAll("_", " ")} {s.status === "hecha" ? "✓" : `(${s.status})`}
          </li>
        ))}
      </ol>
      <p className="mt-3 text-sm">
        El experimento corre de punta a punta con <code>scripts/run_experiment.py</code> y cada corrida queda en <code>corridas/&lt;ID&gt;/</code> con su paquete de resultados.{" "}
        <Link href="/resultados/" className="font-semibold underline">Resultados</Link> ·{" "}
        <Link href="/resultados/experimento/" className="underline">Detalle de la corrida</Link> ·{" "}
        <Link href="/tesis/" className="underline">El paper</Link>
      </p>
    </Card>
  );
}

export default function Home() {
  const { meta } = useAppData();
  const hyp = useApi("/api/project/hypothesis");
  const proc = useApi("/api/project/process");
  const h = hyp.data;
  return (
    <div className="space-y-12">
      <header className="space-y-3">
        <p className="text-xs font-semibold tracking-wider text-muted uppercase">Pasantía de grado · español, francés e inglés</p>
        <h1 className="max-w-4xl text-3xl leading-tight font-bold tracking-tight sm:text-4xl">{meta?.title ?? "TinySpeak"}</h1>
        {meta?.question ? (
          <p className="max-w-3xl text-lg leading-relaxed">
            <Inline text={meta.question} />
          </p>
        ) : (
          <Loading />
        )}
        <p className="text-xs text-muted">Fuente: pipeline.yaml (question)</p>
      </header>

      <section>
        <SectionTitle n={1} title="Cómo lee el modelo">
          <Link href="/metodo/" className="text-sm underline">
            Paso a paso en Método
          </Link>
        </SectionTitle>
        <Card>{proc.data ? <ProcessDiagram data={proc.data} /> : <Loading />}</Card>
        {proc.data?.steps?.length ? (
          <ol className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {proc.data.steps.map((s: Json) => (
              <li key={s.n} className="text-sm">
                <p className="font-semibold">
                  <span className="mr-1 text-muted tabular-nums">{s.n}</span>
                  {s.label}
                </p>
              </li>
            ))}
          </ol>
        ) : null}
      </section>

      <section>
        <SectionTitle n={2} title="La hipótesis" />
        {!h ? (
          <Loading />
        ) : (
          <div className="space-y-4">
            {h.paper ? (
              <Card accent="var(--lexicon)">
                <p className="mb-2 font-semibold">{h.paper.title}</p>
                <DocBlocks blocks={h.paper.blocks} />
                <Source src={h.paper.source} />
              </Card>
            ) : null}
            <div className="grid gap-4 md:grid-cols-2">
              <Card>
                <p className="mb-1 text-sm font-semibold">Opacidad medida</p>
                <OpacityStrip />
              </Card>
              {h.paper?.predictions ? (
                <Card>
                  <p className="mb-1 text-sm font-semibold">{h.paper.predictions.title}</p>
                  <DocBlocks blocks={h.paper.predictions.blocks} compact />
                  <Source src={h.paper.predictions.source} />
                </Card>
              ) : null}
            </div>
          </div>
        )}
      </section>

      <section>
        <SectionTitle n={3} title="Dónde está el proyecto">
          <Link href="/plan/" className="text-sm underline">
            Plan original (histórico)
          </Link>
        </SectionTitle>
        <Status />
      </section>
    </div>
  );
}
