"use client";
import { useEffect, useRef, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { apiGet, qs, type Json } from "@/components/api";
import { DataStateBadge, Notice } from "@/components/Badges";
import { StepHeader } from "@/components/StepPage";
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
    <section className="card space-y-3 p-4">
      <h2 className="text-lg font-semibold">Explorar muestras</h2>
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
              Las &ldquo;unidades&rdquo; son grafemas leídos por gTTS: probablemente suenan como el nombre de la letra, no como el fonema (problema 9). Hay que
              escucharlas.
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

export default function AudioPage() {
  const { stepById } = useAppData();
  const step = stepById("generate_audio");
  const { runs, reload } = useRuns("generate_audio");
  if (!step) return <Loading />;
  return (
    <div className="space-y-5">
      <StepHeader step={step} accent="var(--sound)" />
      <Explorer />
      <section className="card space-y-3 p-4">
        <h2 className="text-lg font-semibold">Generar el audio</h2>
        <Notice tone="warn">
          Usa la red (gTTS), tarda y <strong>borra data/audios/</strong> antes de empezar. No arranca mientras haya un entrenamiento corriendo. El diccionario
          sale de Experimento.
        </Notice>
        <StepRunner step={step} accent="var(--sound)" onLaunched={reload} />
      </section>
      <section className="card p-4">
        <h2 className="mb-3 text-lg font-semibold">Generaciones</h2>
        {runs ? <RunsTable runs={runs} /> : <Loading />}
      </section>
    </div>
  );
}
