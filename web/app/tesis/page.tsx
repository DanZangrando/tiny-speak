"use client";
// El planteo de tesis: doble ruta frente a conexionismo y dónde entra TinySpeak.
// Contenido de TESIS.md; la app no lo escribe.
import Link from "next/link";
import { DocBlocks } from "@/components/Doc";
import { DocToc, FullDoc, useDoc } from "@/components/FullDoc";
import { Card, PageHeader } from "@/components/ui";

export default function TesisPage() {
  const { data } = useDoc("tesis");
  return (
    <div className="space-y-10">
      <PageHeader eyebrow="Tesis" color="var(--ink)" title={data?.title ?? "Marco de tesis"} lead={data ? <DocBlocks blocks={data.intro} /> : null}>
        {data ? (
          <div className="mt-4 grid gap-4 md:grid-cols-[minmax(0,22rem)_minmax(0,1fr)]">
            <Card>
              <DocToc data={data} />
            </Card>
            <Card accent="var(--sound)">
              <p className="text-sm leading-relaxed">
                Para escuchar lo que el modelo recibe: el <Link className="underline" href="/datos/diccionario/">diccionario con todas las voces</Link> y los <Link className="underline" href="/datos/fonemas/">fonemas de cada idioma</Link>. La opacidad medida está en <Link className="underline" href="/datos/vocabulario/">Vocabulario y opacidad</Link>.
              </p>
            </Card>
          </div>
        ) : null}
      </PageHeader>
      <FullDoc doc="tesis" />
    </div>
  );
}
