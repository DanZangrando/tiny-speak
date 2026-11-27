"use client";
// Vocabulario equiparado por idioma y opacidad medida. Lee lo que generan
// las fases F1d y F1e (data/lexicon/<lang>/vocab.tsv, experiments/opacity/opacity.json);
// si todavía no está, dice "pendiente".
import Link from "next/link";
import { useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { qs, type Json } from "@/components/api";
import { DocList, DocTable, Source } from "@/components/Doc";
import { OpacityPanel } from "@/components/Opacity";
import { Card, fmt, PageHeader, Pending, SectionTitle, StateBadge, useApi } from "@/components/ui";

const VARS: Record<string, string> = { n_letters: "Letras", n_phonemes: "Fonemas", zipf: "Frecuencia (Zipf)" };

function Vocab() {
  const { langLabel, langColor } = useAppData();
  const { data } = useApi("/api/data/lexicon");
  const [lang, setLang] = useState("es");
  const [split, setSplit] = useState("");
  const present = data ? Object.entries(data.langs).filter(([, v]: [string, Json]) => v.exists).map(([k]) => k) : [];
  const words = useApi(present.includes(lang) ? `/api/data/lexicon/vocab${qs({ lang, split, limit: 400 })}` : null);
  if (!data) return <Loading />;
  if (!present.length) return <Pending what="El vocabulario equiparado" path="data/lexicon/<lang>/vocab.tsv" />;
  const langs = Object.keys(data.langs);
  const splits = Array.from(new Set(present.flatMap((l) => Object.keys(data.langs[l].splits))));
  const summary = {
    header: ["", ...langs.map((l) => langLabel(l)), "SMD máx. entre idiomas"],
    rows: [
      ["Palabras", ...langs.map((l) => (data.langs[l].exists ? String(data.langs[l].n) : "pendiente")), ""],
      ...splits.map((s) => [`  ${s}`, ...langs.map((l) => (data.langs[l].exists ? String(data.langs[l].splits[s] ?? 0) : "")), ""]),
      ...Object.entries(VARS).map(([k, label]) => [
        `${label}, media (sd)`,
        ...langs.map((l) => {
          const st = data.langs[l].stats?.[k];
          return st?.mean != null ? `${fmt(st.mean, 2)} (${fmt(st.sd, 2)})` : "—";
        }),
        data.max_smd[k] ? `${fmt(data.max_smd[k].smd, 3)} (${data.max_smd[k].pair.join("–")})` : "—",
      ]),
    ],
  };
  return (
    <div className="space-y-5">
      <DocTable table={summary} />
      <p className="text-xs text-muted">Se equipara en fonemas y Zipf (SMD &lt; 0,1 entre idiomas); el número de letras queda como covariable, porque igualarlo sacaría los dígrafos del francés y del inglés (FONEMAS.md § 4). SMD calculado en la API.</p>
      <div className="flex flex-wrap items-center gap-2">
        <div role="radiogroup" aria-label="Idioma" className="flex flex-wrap gap-1 text-sm">
          {present.map((l) => (
            <button
              key={l}
              role="radio"
              aria-checked={lang === l}
              onClick={() => setLang(l)}
              className="rounded-full border px-3 py-0.5"
              style={{ borderColor: langColor(l), background: lang === l ? langColor(l) : "transparent", color: lang === l ? "white" : langColor(l) }}
            >
              {langLabel(l)}
            </button>
          ))}
        </div>
        <select value={split} onChange={(e) => setSplit(e.target.value)} aria-label="Partición" className="text-sm">
          <option value="">todas las particiones</option>
          {splits.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </div>
      {words.data ? (
        <>
          <div className="max-h-[28rem] overflow-auto">
            <DocTable mono table={{ header: data.columns, rows: words.data.rows.map((r: Json) => data.columns.map((c: string) => r[c] ?? "")) }} />
          </div>
          <p className="text-xs text-muted">
            {words.data.rows.length} de {words.data.total} · {words.data.path}
          </p>
        </>
      ) : (
        <p className="text-sm text-muted">{words.err ?? "Cargando…"}</p>
      )}
    </div>
  );
}

export default function VocabularioPage() {
  const { data } = useApi("/api/data/opacity");
  return (
    <div className="space-y-12">
      <PageHeader eyebrow="Datos · 3" color="var(--lexicon)" title="Vocabulario y opacidad" lead="El vocabulario equiparado de cada idioma y la opacidad de su ortografía, medida antes de entrenar." />

      <section>
        <SectionTitle n={1} title="Opacidad medida">
          {data ? <StateBadge keyName={data.exists ? "hecho" : "planificado"} /> : null}
        </SectionTitle>
        <Card>
          <OpacityPanel />
        </Card>
        {data?.definition ? (
          <details className="mt-3 card p-4">
            <summary className="cursor-pointer font-semibold">Cómo se mide</summary>
            <div className="mt-3">
              <DocList list={{ ordered: false, items: data.definition.items }} compact />
              <Source src={data.definition.source} />
            </div>
          </details>
        ) : null}
        {data?.preregistro ? (
          <p className="mt-3 flex flex-wrap items-center gap-2 text-sm">
            Pre-registro: <StateBadge keyName={data.preregistro.exists ? "hecho" : "planificado"} /> <code>{data.preregistro.path}</code>
          </p>
        ) : null}
      </section>

      <section>
        <SectionTitle n={2} title="Vocabulario equiparado" />
        <Card>
          <Vocab />
        </Card>
      </section>

      <section>
        <Link href="/entrenamiento/particion/" className="card block p-4 hover:shadow-md">
          <p className="font-semibold">Diccionario y partición del código actual →</p>
          <p className="mt-1 text-sm text-muted">Las traducciones que usa hoy el código (rama de comparación).</p>
        </Link>
      </section>
    </div>
  );
}
