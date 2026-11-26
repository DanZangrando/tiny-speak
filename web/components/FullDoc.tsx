"use client";
// Un documento entero del proyecto (TESIS.md, FONEMAS.md) con índice. El texto
// sale de /api/docs/<doc>: la app no lo escribe.
import { Loading } from "./AppData";
import type { Json } from "./api";
import { DocBlocks } from "./Doc";
import { Card, SectionTitle, useApi } from "./ui";

export function useDoc(doc: string) {
  return useApi(`/api/docs/${doc}`);
}

export function DocToc({ data }: { data: Json }) {
  return (
    <nav aria-label="Índice" className="text-sm">
      <ol className="space-y-1">
        {data.sections.map((s: Json) => (
          <li key={s.key}>
            <a href={`#${s.key}`} className="text-muted hover:text-fg hover:underline">
              {s.title}
            </a>
          </li>
        ))}
      </ol>
    </nav>
  );
}

export function DocSection({ s, after }: { s: Json; after?: React.ReactNode }) {
  return (
    <section>
      <SectionTitle id={s.key} title={s.title} />
      <Card>
        <div className="max-w-3xl space-y-6">
          <DocBlocks blocks={s.blocks} />
          {s.children.map((c: Json) => (
            <div key={c.title} className="space-y-3">
              <h3 className="font-semibold">{c.title}</h3>
              <DocBlocks blocks={c.blocks} />
            </div>
          ))}
          {after}
        </div>
      </Card>
    </section>
  );
}

/** Todas las secciones; `insert[key]` agrega algo interactivo debajo de esa sección. */
export function FullDoc({ doc, insert = {} }: { doc: string; insert?: Record<string, React.ReactNode> }) {
  const { data, err } = useDoc(doc);
  if (err) return <p className="text-sm text-muted">{err}</p>;
  if (!data) return <Loading />;
  return (
    <div className="space-y-10">
      {data.sections.map((s: Json) => (
        <div key={s.key} className="space-y-4">
          <DocSection s={s} />
          {insert[s.key] ?? null}
        </div>
      ))}
      <p className="text-xs text-muted">Fuente: {data.file}</p>
    </div>
  );
}
