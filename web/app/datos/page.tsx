"use client";
import Link from "next/link";
// Datos: de dónde salen las letras, el audio y el vocabulario (PLAN_DATOS.md),
// y qué hay hoy en disco.
import { Loading, useAppData } from "@/components/AppData";
import type { Json } from "@/components/api";
import { DataStateBadge, LangPill } from "@/components/Badges";
import { DocBlocks, Inline } from "@/components/Doc";
import { Card, LinkCard, PageHeader, SectionTitle, StateBadge, useApi } from "@/components/ui";

function OnDisk() {
  const { status } = useAppData();
  if (!status) return <Loading />;
  return (
    <div className="space-y-3">
      <div className="grid gap-3 sm:grid-cols-3">
        {status.languages.map((l: Json) => (
          <Card key={l.language}>
            <LangPill code={l.language} />
            <dl className="mt-3 space-y-2 text-sm">
              {l.audio.map((a: Json) => (
                <div key={a.kind} className="flex items-center justify-between gap-2">
                  <dt title={a.path}>{a.label}</dt>
                  <dd>
                    <DataStateBadge state={a.state} />
                  </dd>
                </div>
              ))}
              <div className="flex items-center justify-between gap-2">
                <dt>Letras (imágenes)</dt>
                <dd className="flex items-center gap-2">
                  <span className="text-xs text-muted tabular-nums">
                    {l.letters.images} de {l.letters.n_letters} letras
                  </span>
                  <DataStateBadge state={l.letters.state} />
                </dd>
              </div>
              <div className="flex items-center justify-between gap-2">
                <dt title={l.rules.path}>Reglas por letra</dt>
                <dd>
                  <DataStateBadge state={l.rules.state} />
                </dd>
              </div>
            </dl>
          </Card>
        ))}
      </div>
      {status.missing?.length ? (
        <ul className="list-disc pl-5 text-sm text-muted">
          {status.missing.map((m: Json) => (
            <li key={m.what}>
              Falta {m.what}: <code>{m.path}</code>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

export default function DatosPage() {
  const { data } = useApi("/api/data/plan");
  if (!data) return <Loading />;
  const dec = data.decisiones;
  return (
    <div className="space-y-12">
      <PageHeader eyebrow="Datos" color="var(--sound)" title="Letras, audio y vocabulario"
        lead={
          <p>
            Los datos de entrada del experimento: 1200 palabras por idioma con su IPA y su alineación letra → fonemas, el audio con que se entrenan los jueces (Piper y MSWC) y las imágenes de letras sueltas que ve TinyEyes. La descripción vigente está en el paper, §4 (<Link className="underline" href="/tesis/">Tesis</Link>).
          </p>
        }
      />

      <section className="grid gap-4 md:grid-cols-3">
        <LinkCard href="/datos/letras/" title="Letras" color="var(--ink)" n={1}>
          Imágenes de letras sueltas para TinyEyes: 12 diseños de fuente, 2 reservados para test.
        </LinkCard>
        <LinkCard href="/datos/reglas/" title="Reglas por letra" color="var(--lexicon)" n={2}>
          El sonido de cada letra por regla y, por palabra, la lectura por regla contra la real.
        </LinkCard>
        <LinkCard href="/datos/audio/" title="Audio" color="var(--sound)" n={3}>
          Palabras y fonemas para los jueces: Piper y MSWC, por idioma, tipo y voz o rol.
        </LinkCard>
        <LinkCard href="/datos/vocabulario/" title="Vocabulario y opacidad" color="var(--lexicon)" n={4}>
          Vocabulario equiparado por idioma y H(fonema | letra) medida.
        </LinkCard>
        <LinkCard href="/datos/diccionario/" title="Diccionario y voces" color="var(--sound)">
          Cada palabra con su IPA, su alineación y su audio en todas las voces y variaciones.
        </LinkCard>
        <LinkCard href="/datos/fonemas/" title="Fonemas" color="var(--sound)">
          El inventario de cada idioma: cómo se escribe cada fonema, cuántos ejemplos tiene y sus cortes.
        </LinkCard>
      </section>

      <section>
        <SectionTitle title="Qué hay hoy en disco" />
        <p className="mb-3 max-w-3xl text-sm text-muted">Índices de audio, letras y reglas que escriben los scripts del repo (data/audios, data/visual/letters, data/lexicon). La app no los genera.</p>
        <OnDisk />
      </section>

      <details className="card p-4">
        <summary className="cursor-pointer font-semibold">Plan de datos original (PLAN_DATOS.md, registro histórico)</summary>
        <p className="mt-2 text-sm text-muted">
          Lo que se planeó antes de construir los datos. Algunas opciones no se usaron (Google Fonts y letras manuscritas: se usan 12 diseños de fuentes del sistema, sólo minúsculas; las pseudopalabras no entran en el modelo) y las decisiones marcadas como pendientes ya están resueltas.
        </p>
        <div className="mt-6 space-y-10">
      {data.resumen ? (
        <section>
          <SectionTitle title={data.resumen.title} />
          <Card>
            <DocBlocks blocks={data.resumen.blocks} />
          </Card>
          <p className="mt-1 text-xs text-muted">Fuente: PLAN_DATOS.md § {data.resumen.title}</p>
        </section>
      ) : null}

      {dec ? (
        <section>
          <SectionTitle title={dec.title} />
          <Card>
            <ol className="space-y-3">
              {dec.blocks
                .filter((b: Json) => b.type === "list")
                .flatMap((b: Json) => b.items)
                .map((it: Json) => {
                  const pending = it.text.replace(/~~.*?~~/g, "").includes("¿");
                  return (
                    <li key={it.n} className="flex gap-3 text-sm">
                      <span className="w-5 shrink-0 text-right font-mono text-xs text-muted">{it.n}</span>
                      <div className="min-w-0 space-y-1">
                        <StateBadge keyName={pending ? "decision" : "hecho"} />
                        <p className="leading-relaxed">
                          <Inline text={it.text} />
                        </p>
                      </div>
                    </li>
                  );
                })}
            </ol>
          </Card>
          <p className="mt-1 text-xs text-muted">Fuente: PLAN_DATOS.md § {dec.title}</p>
        </section>
      ) : null}

      {data.transcripcion ? (
        <details className="card p-4">
          <summary className="cursor-pointer font-semibold">{data.transcripcion.title}</summary>
          <div className="mt-3">
            <DocBlocks blocks={data.transcripcion.blocks} compact />
          </div>
        </details>
      ) : null}
      {data.pseudopalabras ? (
        <details className="card p-4">
          <summary className="cursor-pointer font-semibold">{data.pseudopalabras.title}</summary>
          <div className="mt-3">
            <DocBlocks blocks={data.pseudopalabras.blocks} compact />
          </div>
        </details>
      ) : null}
        </div>
      </details>
    </div>
  );
}
