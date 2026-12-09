"use client";
// Escuchar el audio de Piper (F2): un solo reproductor para toda la página, botones
// compactos por voz y variación, y el espectrograma con los cortes de fonema encima.
import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { useAppData } from "./AppData";
import { qs, type Json } from "./api";
import { mediaUrl } from "./samples";

export type Sample = {
  sample_id: string;
  voice_id: string;
  voice_role: string;
  label: string;
  dur_ms: number;
  file: string;
  kind: string;
  lang: string;
  params: Json;
  word?: string;
  word_id?: string;
  source_sample?: string | null;
};

// En modo resultados, los archivos de las muestras de datos (components/samples.ts)
export const audioUrl = (s: { lang: string; kind: string; file: string }) => mediaUrl(`/api/audio/piper${qs({ lang: s.lang, kind: s.kind, file: s.file })}`, ".wav");
export const previewUrl = (s: { lang: string; kind: string; file: string }, marks = false, view: "mel" | "waveform" = "mel") =>
  mediaUrl(`/api/audio/piper/preview${qs({ lang: s.lang, kind: s.kind, file: s.file, view, marks: marks ? "true" : undefined })}`, ".png");

type Player = { playing: string | null; play: (s: Sample) => void; playAll: (list: Sample[]) => void; stop: () => void };
const PlayerCtx = createContext<Player | null>(null);

/** Un reproductor compartido: tocar otra muestra corta la anterior. */
export function PlayerProvider({ children }: { children: React.ReactNode }) {
  const audio = useRef<HTMLAudioElement | null>(null);
  const queue = useRef<Sample[]>([]);
  const [playing, setPlaying] = useState<string | null>(null);

  const start = useCallback((s: Sample) => {
    if (!audio.current) audio.current = new Audio();
    const a = audio.current;
    a.onended = () => {
      const next = queue.current.shift();
      if (next) start(next);
      else setPlaying(null);
    };
    a.src = audioUrl(s);
    setPlaying(s.sample_id);
    a.play().catch(() => setPlaying(null));
  }, []);

  const stop = useCallback(() => {
    queue.current = [];
    audio.current?.pause();
    setPlaying(null);
  }, []);
  const play = useCallback((s: Sample) => {
    queue.current = [];
    start(s);
  }, [start]);
  const playAll = useCallback((list: Sample[]) => {
    if (!list.length) return;
    queue.current = list.slice(1);
    start(list[0]);
  }, [start]);

  useEffect(() => () => audio.current?.pause(), []);
  return <PlayerCtx.Provider value={{ playing, play, playAll, stop }}>{children}</PlayerCtx.Provider>;
}

export function usePlayer(): Player {
  const p = useContext(PlayerCtx);
  if (!p) throw new Error("usePlayer fuera de PlayerProvider");
  return p;
}

function paramsTitle(s: Sample): string {
  const p = s.params ?? {};
  const parts = [
    p.length_scale != null ? `velocidad (length_scale) ${p.length_scale}` : null,
    p.noise_scale != null ? `noise_scale ${p.noise_scale}` : null,
    p.noise_w_scale != null ? `noise_w ${p.noise_w_scale}` : null,
    `${Math.round(s.dur_ms)} ms`,
    p.stress_source ? `acento: ${p.stress_source}` : null,
  ];
  return parts.filter(Boolean).join(" · ");
}

/** Botón de reproducción con rótulo corto; los parámetros de síntesis van en el título. */
export function PlayButton({ sample, label, selected = false, onSelect }: { sample: Sample; label: React.ReactNode; selected?: boolean; onSelect?: () => void }) {
  const { playing, play, stop } = usePlayer();
  const on = playing === sample.sample_id;
  return (
    <button
      type="button"
      title={paramsTitle(sample)}
      aria-label={`Escuchar ${sample.label} (${sample.voice_id})`}
      aria-pressed={on}
      onClick={() => {
        onSelect?.();
        if (on) stop();
        else play(sample);
      }}
      className="inline-flex min-w-11 items-center justify-center gap-1 rounded-md border px-2 py-1 text-xs tabular-nums transition-colors"
      style={{
        borderColor: on || selected ? "var(--sound)" : "var(--line)",
        background: on ? "var(--sound)" : selected ? "color-mix(in srgb, var(--sound) 12%, transparent)" : "transparent",
        color: on ? "white" : "inherit",
      }}
    >
      <span aria-hidden>{on ? "■" : "▶"}</span>
      {label}
    </button>
  );
}

export type VoiceInfo = { voice_id: string; speaker_name?: string; gender?: string; role?: string; f0_median_hz?: number };

export function VoiceLabel({ v, compact = false }: { v: VoiceInfo | undefined; compact?: boolean }) {
  if (!v) return null;
  return (
    <span className="inline-flex flex-wrap items-baseline gap-x-1.5">
      <span className="font-medium">{v.speaker_name ?? v.voice_id}</span>
      <span className="text-xs text-muted">
        {v.gender ?? "?"}
        {compact ? "" : ` · ${v.voice_id}`}
      </span>
      {v.role === "test" ? (
        <span className="rounded px-1 text-[10px] font-semibold uppercase" style={{ background: "color-mix(in srgb, var(--ink) 14%, transparent)", color: "var(--ink)" }} title="Voz de test: el juez nunca la escucha al entrenar">
          test
        </span>
      ) : null}
    </span>
  );
}

/** Selector de idioma con los colores del proyecto. */
export function LangTabs({ value, onChange }: { value: string; onChange: (l: string) => void }) {
  const { meta } = useAppData();
  return (
    <div role="radiogroup" aria-label="Idioma" className="flex flex-wrap gap-1 text-sm">
      {(meta?.languages ?? []).map((l: Json) => (
        <button
          key={l.code}
          role="radio"
          aria-checked={value === l.code}
          onClick={() => onChange(l.code)}
          className="rounded-full border px-3 py-1"
          style={{ borderColor: l.color, background: value === l.code ? l.color : "transparent", color: value === l.code ? "white" : l.color }}
        >
          {l.label}
        </button>
      ))}
    </div>
  );
}

/** La alineación letra → fonemas de una palabra, como columnas. `highlight`: índice de letra. */
export function Alignment({ alignment, highlight }: { alignment: string[][]; highlight?: number }) {
  if (!alignment?.length) return null;
  return (
    <div className="inline-flex flex-wrap gap-0.5" aria-label="Alineación letra a fonemas">
      {alignment.map(([letter, chunk], i) => {
        const mute = chunk === "ε";
        const hi = i === highlight;
        return (
          <span
            key={i}
            className="flex min-w-6 flex-col items-center rounded px-1 py-0.5 text-center"
            style={{ background: hi ? "color-mix(in srgb, var(--sound) 22%, transparent)" : "color-mix(in srgb, var(--fg) 4%, transparent)" }}
          >
            <span className="font-semibold">{letter}</span>
            <span className={`ipa text-sm ${mute ? "text-muted" : ""}`} title={mute ? "letra muda" : undefined}>
              {mute ? "∅" : chunk.replaceAll("+", " ")}
            </span>
          </span>
        );
      })}
    </div>
  );
}
