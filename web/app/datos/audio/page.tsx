"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { qs, type Json } from "@/components/api";
import { AudioBrowser } from "@/components/AudioBrowser";
import { RESULTS_MODE } from "@/components/mode";
import { mediaUrl, samplesIndex } from "@/components/samples";
import { LangPill, Notice } from "@/components/Badges";
import { StepHeader } from "@/components/StepPage";
import { DocBlocks, DocTable, Inline } from "@/components/Doc";
import { Card, Pending, SectionTitle, StateBadge, useApi } from "@/components/ui";

function PilotPlayer({ words }: { words: Json[] }) {
  const { meta } = useAppData();
  const [lang, setLang] = useState("es");
  // En el visor sólo están los audios de algunas palabras del piloto (scripts/publish_samples.py)
  const [avail, setAvail] = useState<string[] | null>(null);
  useEffect(() => {
    samplesIndex().then((i) => setAvail(i?.piloto ?? null));
  }, []);
  const list = words.filter((w) => w.lang === lang && (!avail || avail.includes(`${w.lang}:${w.word}`)));
  const [word, setWord] = useState<string>("");
  const cur = list.find((w) => w.word === word) ?? list[0];
  return (
    <div className="space-y-3">
      <div role="radiogroup" aria-label="Idioma" className="flex flex-wrap gap-1 text-sm">
        {(meta?.languages ?? []).map((l: Json) => (
          <button
            key={l.code}
            role="radio"
            aria-checked={lang === l.code}
            onClick={() => {
              setLang(l.code);
              setWord("");
            }}
            className="rounded-full border px-3 py-1"
            style={{ borderColor: l.color, background: lang === l.code ? l.color : "transparent", color: lang === l.code ? "white" : l.color }}
          >
            {l.label}
          </button>
        ))}
      </div>
      <div className="ipa flex flex-wrap gap-1">
        {list.map((w) => (
          <button
            key={w.word}
            type="button"
            onClick={() => setWord(w.word)}
            className="rounded border px-2 py-0.5 text-sm"
            style={{ borderColor: "var(--line)", background: cur?.word === w.word ? "color-mix(in srgb, var(--sound) 18%, transparent)" : undefined, fontWeight: cur?.word === w.word ? 700 : undefined }}
          >
            {w.label ?? w.word}
          </button>
        ))}
      </div>
      {cur ? (
        <div className="rounded-md border p-3" style={{ borderColor: "var(--line)" }}>
          <p className="ipa text-lg font-semibold">
            {cur.label ?? cur.word} {cur.phonemes ? <span className="font-normal text-muted">/{cur.phonemes.join(" ")}/</span> : null}
          </p>
          <p className="mb-2 text-xs text-muted">Fonemas según los eventos de espeak-ng (referencia de límites exactos).</p>
          <ul className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {cur.files.map((f: Json) => (
              <li key={f.name} className="min-w-0 text-sm">
                <p className="truncate text-xs text-muted" title={f.voice}>
                  {f.voice}
                </p>
                <audio controls preload="none" src={mediaUrl(`/api/data/pilot/file${qs({ name: f.name })}`, ".wav")} className="w-full" />
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

function CsvTable({ csv }: { csv: Json }) {
  if (!csv) return null;
  return (
    <div>
      <DocTable table={{ header: csv.labels, rows: csv.rows }} />
      <p className="mt-1 text-xs text-muted">
        {RESULTS_MODE ? (
          <code>{csv.path}</code>
        ) : (
          <a className="underline" href={`/api/data/pilot/file${qs({ name: csv.path.split("/").pop() })}`}>
            {csv.path}
          </a>
        )}
      </p>
    </div>
  );
}

function Pilot() {
  const { data } = useApi("/api/data/pilot");
  if (!data) return <Loading />;
  if (!data.exists) return <Pending what="El piloto de Piper" path="experiments/pilot_piper/" />;
  const doc = data.doc;
  const blocks: Json[] = doc?.blocks ?? [];
  const intro = blocks.filter((b) => b.type === "paragraph").slice(0, 1);
  const rest = blocks.filter((b) => !intro.includes(b));
  return (
    <div className="space-y-6">
      <Card accent="var(--sound)">
        <DocBlocks blocks={intro} />
      </Card>
      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <p className="mb-2 font-semibold">Escuchar</p>
          <PilotPlayer words={data.words} />
        </Card>
        <Card>
          <p className="mb-2 font-semibold">Espectrogramas con los límites de fonema</p>
          {data.spectrograms ? (
            <a href={mediaUrl(`/api/data/pilot/file${qs({ name: "spectrograms.png" })}`, ".png")} target="_blank" rel="noreferrer">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={mediaUrl(`/api/data/pilot/file${qs({ name: "spectrograms.png" })}`, ".png")} alt="Espectrogramas del piloto: espeak-ng y dos voces de Piper por idioma, con los límites de cada fonema" className="w-full rounded border" style={{ borderColor: "var(--line)" }} loading="lazy" />
            </a>
          ) : (
            <p className="text-sm text-muted">Falta spectrograms.png</p>
          )}
          <p className="mt-1 text-xs text-muted">{data.dir}/spectrograms.png · tocá para ampliar</p>
        </Card>
      </div>
      <Card>
        <DocBlocks blocks={rest} />
      </Card>
      {doc?.children?.map((c: Json) => (
        <div key={c.title}>
          <h3 className="mb-2 text-lg font-bold">{c.title}</h3>
          <Card>
            <DocBlocks blocks={c.blocks} />
          </Card>
        </div>
      ))}
      <details className="card p-4">
        <summary className="cursor-pointer font-semibold">Tablas crudas del piloto (CSV)</summary>
        <div className="mt-3 space-y-5">
          <CsvTable csv={data.checks} />
          <CsvTable csv={data.boundaries} />
        </div>
      </details>
      <p className="text-xs text-muted">Fuente: PLAN_DATOS.md § {doc?.title} y {data.dir}/</p>
    </div>
  );
}

function Voices({ data }: { data: Json }) {
  const { langLabel } = useAppData();
  const reg = data.registry;
  const q = data.quality;
  const [onlyFail, setOnlyFail] = useState(false);
  return (
    <div className="space-y-6">
      {reg && !reg.error ? (
        <div className="space-y-3">
          <p className="font-semibold">Registro de voces</p>
          {reg.plan ? (
            <p className="text-sm text-muted">
              Plan: {reg.plan.voces_por_idioma} voces por idioma, {reg.plan.test} retenidas para test, {reg.plan.genero} ({reg.plan.fuente}).
            </p>
          ) : null}
          {reg.estado ? (
            <ul className="grid gap-2 md:grid-cols-3">
              {Object.entries(reg.estado).map(([l, txt]) => (
                <li key={l} className="rounded-md border p-3 text-sm leading-relaxed" style={{ borderColor: "var(--line)" }}>
                  <LangPill code={l} />
                  <p className="mt-1.5">{String(txt)}</p>
                </li>
              ))}
            </ul>
          ) : null}
          {reg.voices?.length ? (
            <DocTable
              table={{
                header: ["Voz", "Idioma", "Hablante", "Género (F0)", "Rol", "Activa", "Notas"],
                rows: reg.voices.map((v: Json) => [`\`${v.voice_id}\``, langLabel(v.lang), v.speaker_name ?? "—", v.gender ?? "—", v.role ?? "—", v.enabled ? "sí" : "no", v.notes ?? ""]),
              }}
            />
          ) : null}
          <p className="text-xs text-muted">Fuente: {data.registry_path}</p>
        </div>
      ) : (
        <Pending what="El registro de voces" path={data.registry_path} />
      )}
      {q && !q.error ? (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="font-semibold">Calidad de voces</p>
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={onlyFail} onChange={(e) => setOnlyFail(e.target.checked)} /> sólo las descartadas
            </label>
          </div>
          {q.meta?.resumen ? (
            <p className="text-sm text-muted">
              {q.meta.resumen.pasan} de {q.meta.resumen.medidas} voces medidas pasan los umbrales. {q.meta.genero}
            </p>
          ) : null}
          {q.meta?.nota_snr ? <Notice tone="warn">{q.meta.nota_snr}</Notice> : null}
          <div className="max-h-[28rem] overflow-auto">
            <DocTable
              table={{
                header: ["Voz", "Idioma", "Género (F0)", "Veredicto", "SNR (dB)", "Fonema mediano (ms)", "Motivos"],
                rows: q.voices
                  .filter((v: Json) => !onlyFail || !v.pass)
                  .map((v: Json) => [
                    `\`${v.voice_id}\``,
                    langLabel(v.lang),
                    v.gender ?? "—",
                    v.pass ? "pasa" : "**descartada**",
                    v.metrics?.snr_db != null ? String(v.metrics.snr_db) : "—",
                    v.metrics?.phone_median_ms != null ? String(v.metrics.phone_median_ms) : "—",
                    v.reasons.join("; "),
                  ]),
              }}
            />
          </div>
          {q.meta?.umbrales ? (
            <p className="text-xs text-muted">
              Umbrales: {Object.entries(q.meta.umbrales).map(([k, v]) => `${k} = ${v}`).join(" · ")}
            </p>
          ) : null}
          <p className="text-xs text-muted">
            Fuente: {data.quality_path}
            {q.meta?.script ? ` (${q.meta.script}, commit ${q.meta.commit ?? "—"}, ${q.meta.fecha ?? ""})` : ""}
          </p>
        </div>
      ) : (
        <Pending what="La calidad de voces" path={data.quality_path} />
      )}
    </div>
  );
}

function PiperData() {
  const { langLabel } = useAppData();
  const { data } = useApi("/api/data/voices");
  if (!data) return <Loading />;
  const any = data.index.some((e: Json) => e.exists);
  return (
    <div className="space-y-6">
      <Card>
        <Voices data={data} />
      </Card>
      <div>
        <p className="mb-2 font-semibold">Audio generado por idioma</p>
        {any ? (
          <DocTable
            table={{
              header: ["Idioma", "Tipo", "Filas", "Voces", "Archivo"],
              rows: data.index.map((e: Json) => [langLabel(e.lang), e.kind, e.exists ? String(e.rows) : "pendiente", (e.voices ?? []).join(", ") || "—", `\`${e.path}\``]),
            }}
          />
        ) : (
          <Pending what="El audio de Piper por idioma" path="data/audios/<lang>/<kind>/index.tsv" />
        )}
      </div>
    </div>
  );
}

export default function AudioPage() {
  const { stepById } = useAppData();
  const step = stepById("audio");
  const plan = useApi("/api/data/plan");
  if (!step) return <Loading />;
  const dec = plan.data?.audio_decision;
  return (
    <div className="space-y-12">
      <StepHeader step={step} accent="var(--sound)" />

      <section>
        <SectionTitle n={1} title="Escuchar por idioma, tipo y voz o rol" />
        <Card>
          <AudioBrowser />
        </Card>
        <p className="mt-2 text-sm text-muted">
          Palabra por palabra y fonema por fonema, con la alineación: <Link className="underline" href="/datos/diccionario/">Diccionario y voces</Link> y{" "}
          <Link className="underline" href="/datos/fonemas/">Fonemas</Link>.
        </p>
      </section>

      <section>
        <SectionTitle n={2} title="Voces de Piper y audio por idioma" />
        <PiperData />
      </section>

      <section id="piloto">
        <SectionTitle n={3} title="Piloto y validación de Piper">
          <StateBadge keyName="hecho" />
        </SectionTitle>
        {dec ? (
          <Card accent="var(--lexicon)" className="mb-4">
            <div className="mb-1 flex flex-wrap items-center gap-2">
              <StateBadge keyName="hecho" />
              <span className="text-xs text-muted">
                {dec.file}, decisión {dec.n}
              </span>
            </div>
            <p className="leading-relaxed">
              <Inline text={dec.text} />
            </p>
          </Card>
        ) : null}
        <Pilot />
      </section>
    </div>
  );
}
