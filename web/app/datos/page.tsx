"use client";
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
    <div className="grid gap-3 sm:grid-cols-3">
      {status.languages.map((l: Json) => (
        <Card key={l.language}>
          <LangPill code={l.language} />
          <dl className="mt-3 space-y-2 text-sm">
            {[
              ["Palabras (gTTS)", l.words],
              ["Unidades (gTTS)", l.units],
              ["Grafemas (imagen)", l.visual],
            ].map(([label, s]) => (
              <div key={label as string} className="flex items-center justify-between gap-2">
                <dt>{label as string}</dt>
                <dd className="flex items-center gap-2">
                  <span className="text-xs text-muted tabular-nums">
                    {(s as Json).files_on_disk}/{(s as Json).files_listed}
                  </span>
                  <DataStateBadge state={(s as Json).state} />
                </dd>
              </div>
            ))}
          </dl>
        </Card>
      ))}
    </div>
  );
}

export default function DatosPage() {
  const { data } = useApi("/api/data/plan");
  if (!data) return <Loading />;
  const dec = data.decisiones;
  return (
    <div className="space-y-12">
      <PageHeader eyebrow="Datos" color="var(--sound)" title="Letras, audio y vocabulario" lead={<DocBlocks blocks={data.intro} />} />

      <section className="grid gap-4 md:grid-cols-3">
        <LinkCard href="/datos/letras/" title="Letras" color="var(--ink)" n={1}>
          Imágenes para TinyEyes: fuentes partidas por familia, manuscrito sólo en test.
        </LinkCard>
        <LinkCard href="/datos/audio/" title="Audio" color="var(--sound)" n={2}>
          Palabras y fonemas para los jueces: Piper multivoz, piloto y validación.
        </LinkCard>
        <LinkCard href="/datos/vocabulario/" title="Vocabulario y opacidad" color="var(--lexicon)" n={3}>
          Vocabulario equiparado por idioma y H(fonema | letra) medida.
        </LinkCard>
        <LinkCard href="/datos/diccionario/" title="Diccionario y voces" color="var(--sound)">
          Cada palabra con su IPA, su alineación y su audio en todas las voces y variaciones.
        </LinkCard>
        <LinkCard href="/datos/fonemas/" title="Fonemas" color="var(--sound)">
          El inventario de cada idioma: cómo se escribe cada fonema, cuántos ejemplos tiene y sus cortes.
        </LinkCard>
      </section>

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

      <section>
        <SectionTitle title="Qué hay hoy en disco (datos del código actual)" />
        <p className="mb-3 max-w-3xl text-sm text-muted">Audio gTTS e imágenes con fuentes del sistema, listados en data/master_dataset_config.json. Es lo que usa el código hoy; el plan los reemplaza.</p>
        <OnDisk />
      </section>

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
  );
}
