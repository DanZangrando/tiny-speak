"use client";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { apiGet, qs, type Json } from "@/components/api";
import { DataStateBadge, LangPill, Notice } from "@/components/Badges";
import { StepHeader } from "@/components/StepPage";
import { DocBlocks, DocTable, Inline } from "@/components/Doc";
import { Card, PageHeader, Pending, SectionTitle, StateBadge, useApi } from "@/components/ui";
import { RunsTable, StepRunner, useRuns } from "@/components/StepRunner";

function Explorer() {
  const { meta } = useAppData();
  const [lang, setLang] = useState("es");
  const [kind, setKind] = useState<"words" | "units">("words");
  const [ds, setDs] = useState<Json | null>(null);
  const [unit, setUnit] = useState<string>("");
  const [samples, setSamples] = useState<Json[] | null>(null);
  const [view, setView] = useState<"mel" | "waveform">("mel");
  const ctl = useRef<AbortController | null>(null);

  useEffect(() => {
    setDs(null);
    apiGet(`/api/datasets/audio${qs({ lang, kind })}`)
      .then((d) => {
        setDs(d);
        setUnit(d.units[0]?.unit ?? "");
      })
      .catch(() => undefined);
  }, [lang, kind]);

  useEffect(() => {
    if (!unit) return;
    ctl.current?.abort(); // una petición vieja no pisa el panel
    const ac = new AbortController();
    ctl.current = ac;
    setSamples(null);
    apiGet(`/api/datasets/audio/samples${qs({ lang, kind, unit })}`, ac.signal)
      .then((d) => setSamples(d.samples))
      .catch(() => undefined);
  }, [lang, kind, unit]);

  return (
    <section className="space-y-3">
      <h3 className="font-semibold">Muestras gTTS en disco</h3>
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <div role="radiogroup" aria-label="Idioma" className="flex gap-1">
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
        <select value={kind} onChange={(e) => setKind(e.target.value as "words" | "units")} aria-label="Tipo">
          <option value="words">Palabras</option>
          <option value="units">Unidades del inventario</option>
        </select>
      </div>
      {!ds ? (
        <Loading />
      ) : (
        <>
          <p className="flex flex-wrap items-center gap-2 text-sm">
            {ds.summary.units} {kind === "words" ? "palabras" : "unidades"} · {ds.summary.files_on_disk}/{ds.summary.files_listed} archivos en disco
            <DataStateBadge state={ds.summary.state} />
          </p>
          {kind === "units" ? (
            <Notice tone="warn">
              Las &ldquo;unidades&rdquo; son grafemas leídos por gTTS, no fonemas IPA: probablemente suenan como el nombre de la letra (MIGRACION.md, problema 9).
            </Notice>
          ) : null}
          <div className="grid gap-4 md:grid-cols-[14rem_1fr]">
            <ul className="ipa max-h-80 overflow-y-auto rounded border text-sm" style={{ borderColor: "var(--line)" }}>
              {ds.units.map((u: Json) => (
                <li key={u.unit}>
                  <button
                    type="button"
                    onClick={() => setUnit(u.unit)}
                    className={`flex w-full justify-between px-2 py-1 text-left ${unit === u.unit ? "font-semibold" : ""}`}
                    style={unit === u.unit ? { background: "color-mix(in srgb, var(--sound) 15%, transparent)" } : undefined}
                  >
                    <span>{u.unit}</span>
                    <span className="text-xs text-muted">
                      {u.files_on_disk}/{u.files_listed}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
            <div className="min-w-0 space-y-2">
              <div className="flex items-center gap-2 text-sm">
                Vista:
                <select value={view} onChange={(e) => setView(e.target.value as "mel" | "waveform")}>
                  <option value="mel">Espectrograma mel</option>
                  <option value="waveform">Forma de onda</option>
                </select>
              </div>
              {!samples ? (
                <Loading />
              ) : (
                <ul className="space-y-2">
                  {samples.map((s) => (
                    <li key={s.sample_id} className="rounded border p-2 text-sm" style={{ borderColor: "var(--line)" }}>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="min-w-0">
                          #{s.index} · {s.tipo} · {s.duracion_ms} ms · tono {Number(s.pitch_factor).toFixed(2)} · vel. {Number(s.speed_factor).toFixed(2)} · vol.{" "}
                          {Number(s.volume_factor).toFixed(2)}
                        </span>
                        <code className="text-[11px] break-all text-muted">{s.sample_id}</code>
                      </div>
                      {s.exists ? (
                        <div className="mt-2 space-y-1">
                          <audio controls preload="none" src={`/api/media/audio${qs({ sample_id: s.sample_id })}`} className="w-full" />
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img alt={`${view} de ${unit}`} loading="lazy" className="w-full max-w-xl" src={`/api/series/audio/preview${qs({ sample_id: s.sample_id, view })}`} />
                        </div>
                      ) : (
                        <p className="mt-1 text-xs break-all" style={{ color: "#c0392b" }}>
                          No está en disco ({s.file_path}): falta generar.
                        </p>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </>
      )}
    </section>
  );
}

function PilotPlayer({ words }: { words: Json[] }) {
  const { meta } = useAppData();
  const [lang, setLang] = useState("es");
  const list = words.filter((w) => w.lang === lang);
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
                <audio controls preload="none" src={`/api/data/pilot/file${qs({ name: f.name })}`} className="w-full" />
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
        <a className="underline" href={`/api/data/pilot/file${qs({ name: csv.path.split("/").pop() })}`}>
          {csv.path}
        </a>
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
            <a href={`/api/data/pilot/file${qs({ name: "spectrograms.png" })}`} target="_blank" rel="noreferrer">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={`/api/data/pilot/file${qs({ name: "spectrograms.png" })}`} alt="Espectrogramas del piloto: espeak-ng y dos voces de Piper por idioma, con los límites de cada fonema" className="w-full rounded border" style={{ borderColor: "var(--line)" }} loading="lazy" />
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
  const step = stepById("generate_audio");
  const { runs, reload } = useRuns("generate_audio");
  const plan = useApi("/api/data/plan");
  if (!step) return <Loading />;
  const dec = plan.data?.audio_decision;
  return (
    <div className="space-y-12">
      <PageHeader eyebrow="Datos · 2" color="var(--sound)" title="Audio" lead="Las palabras y los fonemas hablados con que se entrenan los dos jueces (TinyEars) antes de juzgar la lectura.">
        {dec ? (
          <Card accent="var(--lexicon)">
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
      </PageHeader>

      <section>
        <SectionTitle n={1} title={plan.data?.audio?.title ?? "Fuente de audio"} />
        <Card>{plan.data?.audio ? <DocBlocks blocks={plan.data.audio.blocks} /> : <Loading />}</Card>
        <p className="mt-1 text-xs text-muted">Fuente: PLAN_DATOS.md § {plan.data?.audio?.title}</p>
      </section>

      <section id="piloto">
        <SectionTitle n={2} title="Piloto y validación de Piper">
          <StateBadge keyName="hecho" />
        </SectionTitle>
        <Pilot />
      </section>

      <section>
        <SectionTitle n={3} title="Voces de Piper y audio del experimento (F2)" />
        <Card accent="var(--sound)" className="mb-4">
          <p className="text-sm">
            Para escuchar el audio del experimento palabra por palabra, voz por voz y fonema por fonema: <Link className="underline" href="/datos/diccionario/">Diccionario y voces</Link> y <Link className="underline" href="/datos/fonemas/">Fonemas</Link>.
          </p>
        </Card>
        <PiperData />
      </section>

      <section className="space-y-4">
        <SectionTitle n={4} title="Lo que hay hoy en el código: gTTS (a reemplazar)" />
        <StepHeader step={step} accent="var(--sound)" sub />
        <details className="card p-4">
          <summary className="cursor-pointer font-semibold">Explorar y generar el audio gTTS</summary>
          <div className="mt-3 space-y-4">
            <Explorer />
            <Notice tone="warn">
              Usa la red (gTTS) y tarda. No arranca si <code>data/audios/</code> tiene el audio de Piper (lo borraría), ni mientras haya un entrenamiento corriendo.
            </Notice>
            <StepRunner step={step} accent="var(--sound)" onLaunched={reload} />
            <h3 className="font-semibold">Generaciones</h3>
            {runs ? <RunsTable runs={runs} /> : <Loading />}
          </div>
        </details>
      </section>
    </div>
  );
}
