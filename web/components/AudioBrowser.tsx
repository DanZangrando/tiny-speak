"use client";
// Escuchar el audio del experimento por idioma, tipo (Piper o MSWC, palabras o fonemas)
// y voz o rol (train/val/test). Los cortes de fonema de MSWC los recorta la API con
// start_ms/end_ms del índice, como el entrenamiento. Nada se calcula acá.
// En modo resultados (sin API) se escucha la primera vista de cada tipo, que está en las muestras
// de datos (scripts/publish_samples.py); los filtros y los espectrogramas necesitan la API.
import { useEffect, useRef, useState } from "react";
import { useAppData } from "./AppData";
import { apiGet, qs, type Json } from "./api";
import { RESULTS_MODE } from "./mode";
import { LIMITS, mediaUrl } from "./samples";
import { Notice } from "./Badges";

const ROLES = ["", "train", "val", "test"];

/** Audio de Piper y MSWC por idioma y voz. */
export function AudioBrowser() {
  const { meta } = useAppData();
  const [lang, setLang] = useState("es");
  const [kind, setKind] = useState("mswc_words");
  const [role, setRole] = useState("");
  const [voice, setVoice] = useState("");
  const [unit, setUnit] = useState("");
  const [sum, setSum] = useState<Json | null>(null);
  const [list, setList] = useState<Json | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const ctl = useRef<AbortController | null>(null);

  useEffect(() => {
    setSum(null);
    setVoice("");
    setUnit("");
    setOpen(null);
    const ac = new AbortController();
    apiGet(`/api/audio/summary${qs({ lang, kind })}`, ac.signal)
      .then(setSum)
      .catch(() => undefined);
    return () => ac.abort();
  }, [lang, kind]);

  useEffect(() => {
    if (!sum?.exists) return;
    ctl.current?.abort(); // una lista vieja no pisa la nueva
    const ac = new AbortController();
    ctl.current = ac;
    setList(null);
    apiGet(`/api/audio/browse${qs({ lang, kind, role: role || undefined, voice: voice || undefined, unit: unit || undefined, per_unit: 1, limit: LIMITS.browse })}`, ac.signal)
      .then(setList)
      .catch(() => undefined);
  }, [sum, lang, kind, role, voice, unit]);

  const kinds: Json[] = meta?.audio_kinds ?? [];
  return (
    <div className="space-y-4">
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
        <label className="flex items-center gap-1.5">
          Tipo
          <select value={kind} onChange={(e) => setKind(e.target.value)}>
            {kinds.map((k) => (
              <option key={k.kind} value={k.kind}>
                {k.label}
              </option>
            ))}
          </select>
        </label>
        {RESULTS_MODE ? null : (
        <label className="flex items-center gap-1.5">
          Rol
          <select value={role} onChange={(e) => setRole(e.target.value)}>
            {ROLES.map((r) => (
              <option key={r} value={r}>
                {r || "todos"}
              </option>
            ))}
          </select>
        </label>
        )}
        {!RESULTS_MODE && sum?.voices?.length ? (
          <label className="flex items-center gap-1.5">
            Voz
            <select value={voice} onChange={(e) => setVoice(e.target.value)} className="max-w-[14rem]">
              <option value="">todas</option>
              {sum.voices.map((v: Json) => (
                <option key={v.voice_id} value={v.voice_id}>
                  {v.voice_id} ({Object.keys(v.roles).join("/")})
                </option>
              ))}
            </select>
          </label>
        ) : null}
        {!RESULTS_MODE && sum?.units?.length ? (
          <label className="flex items-center gap-1.5">
            {kind.includes("phonemes") ? "Fonema" : "Palabra"}
            <select value={unit} onChange={(e) => setUnit(e.target.value)} className="ipa max-w-[12rem]">
              <option value="">una de cada</option>
              {sum.units.map((u: Json) => (
                <option key={u.unit_id} value={u.unit_id}>
                  {u.label} ({u.n})
                </option>
              ))}
            </select>
          </label>
        ) : null}
      </div>

      {!sum ? (
        <p className="text-sm text-muted">Leyendo el índice…</p>
      ) : !sum.exists ? (
        <Notice tone="warn">
          No existe <code>{sum.path}</code>.
        </Notice>
      ) : (
        <>
          <p className="text-xs text-muted">
            {sum.rows.toLocaleString("es-AR")} muestras · por rol:{" "}
            {Object.entries(sum.roles)
              .map(([r, n]) => `${r} ${(n as number).toLocaleString("es-AR")}`)
              .join(" · ")}
            {Object.keys(sum.speakers ?? {}).length
              ? ` · hablantes de MSWC: ${Object.entries(sum.speakers)
                  .map(([r, n]) => `${r} ${n}`)
                  .join(" · ")}`
              : ""}{" "}
            · Fuente: <code>{sum.path}</code>
          </p>
          {RESULTS_MODE ? (
            <Notice>En el visor se escucha la primera vista de cada tipo: una muestra de {LIMITS.browse} unidades distintas, tal como están en data/audios. Filtrar por rol, voz o unidad y ver espectrogramas necesita la API (en la PC del experimento).</Notice>
          ) : null}
          {sum.sliced ? (
            <Notice>Los cortes de fonema de MSWC son tramos del clip de la palabra: se recortan con start_ms/end_ms del índice, ±20 ms de margen y mínimo 60 ms, igual que al entrenar.</Notice>
          ) : null}
          {!list ? (
            <p className="text-sm text-muted">Cargando muestras…</p>
          ) : !list.samples.length ? (
            <p className="text-sm text-muted">Sin muestras con estos filtros.</p>
          ) : (
            <ul className="grid gap-2 md:grid-cols-2">
              {list.samples.map((s: Json) => {
                const src = qs({ lang, kind, sample_id: s.sample_id });
                return (
                  <li key={s.sample_id} className="min-w-0 rounded border p-2 text-sm" style={{ borderColor: "var(--line)" }}>
                    <div className="flex flex-wrap items-baseline justify-between gap-2">
                      <span className="ipa text-base font-semibold">{s.label}</span>
                      <span className="text-xs text-muted">
                        {s.voice_role} · {s.voice_id?.startsWith("mswc:") ? `hablante ${s.speaker ?? s.voice_id.slice(5)}` : s.voice_id} · {Math.round(s.dur_ms ?? 0)} ms
                        {s.start_ms != null && kind === "mswc_phonemes" ? ` · ${s.start_ms}–${s.end_ms} ms del clip` : ""}
                      </span>
                    </div>
                    <audio controls preload="none" src={mediaUrl(`/api/audio/sample${src}`, ".wav")} className="mt-1 w-full" />
                    {RESULTS_MODE ? null : (
                    <button type="button" className="mt-1 text-xs underline" onClick={() => setOpen(open === s.sample_id ? null : s.sample_id)}>
                      {open === s.sample_id ? "Ocultar espectrograma" : "Ver espectrograma"}
                    </button>
                    )}
                    {open === s.sample_id ? (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img alt={`Espectrograma mel de ${s.label}`} className="mt-1 w-full" src={`/api/audio/sample/preview${src}`} />
                    ) : null}
                    <p className="mt-0.5 truncate text-[11px] text-muted" title={s.sample_id}>
                      {s.sample_id}
                    </p>
                  </li>
                );
              })}
            </ul>
          )}
        </>
      )}
    </div>
  );
}
