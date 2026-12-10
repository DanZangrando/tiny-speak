"use client";
// Reglas por letra (t_rules): el sonido que cada letra tiene por regla y, por palabra,
// la serie por regla que recibe TinyReader contra la pronunciación real. Todo sale de
// data/lexicon/<lang>/letter_rules.json (scripts/build_letter_rules.py).
import { useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { qs, type Json } from "@/components/api";
import { DocTable } from "@/components/Doc";
import { num, pct } from "@/components/Reports";
import { StepHeader } from "@/components/StepPage";
import { Card, Pending, SectionTitle, useApi } from "@/components/ui";

const SPLITS = ["train", "val", "test"];

function rule(phs: string[] | undefined): string {
  return phs?.length ? phs.join(" ") : "∅";
}

export default function ReglasPage() {
  const { stepById, meta } = useAppData();
  const step = stepById("rules");
  const [lang, setLang] = useState("es");
  const [split, setSplit] = useState("test");
  const [q, setQ] = useState("");
  const [onlyRepair, setOnlyRepair] = useState(false);
  const [page, setPage] = useState(0);
  const size = 50;
  const { data } = useApi(`/api/rules/${lang}${qs({ split, q: q || undefined, only_repair: onlyRepair ? "true" : undefined, limit: size, offset: page * size })}`);
  if (!step) return <Loading />;
  return (
    <div className="space-y-10">
      <StepHeader step={step} accent="var(--lexicon)" />
      <div role="radiogroup" aria-label="Idioma" className="flex flex-wrap gap-1 text-sm">
        {(meta?.languages ?? []).map((l: Json) => (
          <button
            key={l.code}
            role="radio"
            aria-checked={lang === l.code}
            onClick={() => {
              setLang(l.code);
              setPage(0);
            }}
            className="rounded-full border px-3 py-1"
            style={{ borderColor: l.color, background: lang === l.code ? l.color : "transparent", color: lang === l.code ? "white" : l.color }}
          >
            {l.label}
          </button>
        ))}
      </div>
      <Card accent="var(--lexicon)">
        <p className="font-semibold">Qué es una regla por letra</p>
        <div className="mt-2 grid gap-4 text-sm md:grid-cols-3">
          <p>
            <strong>1 · Alinear.</strong> Cada palabra del vocabulario se transcribe a fonemas con espeak-ng y un algoritmo EM decide qué letra produce qué
            sonido. Cada letra da 0 fonemas (∅: muda), 1 o 2. Por ejemplo, «chico» queda c → tʃ, h → ∅, i → i, c → k, o → o.
          </p>
          <p>
            <strong>2 · Contar.</strong> En las 800 palabras de entrenamiento se cuenta cuántas veces suena cada letra de cada manera (columna «Lo que hace en
            train»). El sonido más frecuente es su <em>regla</em>, y <em>p</em> es la fracción de veces que suena así: p = 1 es una letra que suena siempre igual;
            en inglés la «a» tiene p = 0,27 porque suena /ə/, /æ/, /eɪ/ y otros.
          </p>
          <p>
            <strong>3 · Leer por regla.</strong> Un lector que no conoce la palabra la lee reemplazando cada letra por su regla. Es lo que TinyEyes aprende a
            imaginar y lo que TinyReader recibe. La <em>distancia de reparación</em> cuenta cuántos fonemas hay que cambiar, agregar o sacar para llegar de esa
            lectura a la palabra real: 0 es una palabra que sale exacta.
          </p>
        </div>
        <p className="mt-3 text-xs text-muted">
          Con ejemplos, imágenes de cada letra y las palabras que el modelo leyó: <a className="underline" href="/recorrido/#reglas">Recorrido › Reglas por letra</a>.
        </p>
      </Card>
      {!data ? (
        <Loading />
      ) : !data.exists ? (
        <Pending what="Las reglas por letra" path={data.path} />
      ) : (
        <>
          <section>
            <SectionTitle n={1} title="Resumen por partición" />
            <Card>
              <DocTable
                table={{
                  header: ["Partición", "Palabras", "Exactas por regla", "Distancia de reparación media", "Normalizada", "Techo de recuperabilidad", "Colisiones"],
                  rows: SPLITS.filter((s) => data.summary[s]).map((s) => {
                    const x = data.summary[s];
                    return [s, String(x.n_words), `${num(x.pct_exact_by_rule, 1)} %`, num(x.mean_repair_distance, 2), num(x.mean_repair_normalized, 3), pct(x.recoverability_ceiling), String(x.n_colliding ?? "—")];
                  }),
                }}
              />
              <p className="mt-2 text-xs text-muted">
                Distancia de reparación: ediciones entre la lectura por regla y la pronunciación real (paper §6.1). Techo: fracción de palabras cuya lectura por regla
                no coincide con la de otra palabra. {data.meta.script}, commit <code>{String(data.meta.commit ?? "—").slice(0, 10)}</code>
                {data.meta.dirty ? " (con cambios)" : ""}, {data.meta.created}. Fuente: {data.path}
              </p>
            </Card>
          </section>

          <section>
            <SectionTitle n={2} title="La regla de cada letra" />
            <Card>
              <div className="max-h-[28rem] overflow-auto">
                <DocTable
                  mono
                  table={{
                    header: ["Letra", "Por regla", "p", "p de silencio", "n (train)", "Lo que hace en train", "Origen"],
                    rows: data.letters.map((l: Json) => [
                      l.letter,
                      rule(l.phonemes),
                      num(l.p, 2),
                      num(l.p_silence, 2),
                      String(l.n),
                      Object.entries(l.counts ?? {})
                        .slice(0, 6)
                        .map(([k, v]) => `${k === "ε" ? "∅" : k} ${v}`)
                        .join(" · "),
                      l.source,
                    ]),
                  }}
                />
              </div>
              <p className="mt-2 text-xs text-muted">∅ = la letra calla por regla (se imagina silencio). Umbral de silencio: {data.meta.params?.eps_threshold}. Sin regla: {data.letters_without_rule.length ? data.letters_without_rule.join(", ") : "ninguna"}.</p>
            </Card>
          </section>

          <section>
            <SectionTitle n={3} title="Lectura por regla, palabra por palabra" />
            <div className="mb-3 flex flex-wrap items-center gap-3 text-sm">
              <select value={split} onChange={(e) => (setSplit(e.target.value), setPage(0))} aria-label="Partición">
                {SPLITS.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
              <input value={q} onChange={(e) => (setQ(e.target.value), setPage(0))} placeholder="buscar palabra" aria-label="Buscar palabra" className="w-40" />
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={onlyRepair} onChange={(e) => (setOnlyRepair(e.target.checked), setPage(0))} /> sólo las que necesitan reparación
              </label>
            </div>
            <Card>
              <DocTable
                mono
                table={{
                  header: ["Palabra", "Por regla (lo que recibe TinyReader)", "Real", "Distancia"],
                  rows: data.words.map((w: Json) => [w.word, `/${rule(w.rule_reading)}/`, `/${w.phonemes.join(" ")}/`, String(w.repair_distance)]),
                }}
              />
              <div className="mt-3 flex items-center justify-between text-sm">
                <span className="text-muted">
                  {data.total ? `${page * size + 1}–${Math.min((page + 1) * size, data.total)} de ${data.total}` : "Sin palabras"}
                </span>
                <span className="flex gap-2">
                  <button type="button" className="rounded border px-2 py-0.5" style={{ borderColor: "var(--line)" }} disabled={page === 0} onClick={() => setPage(page - 1)}>
                    ←
                  </button>
                  <button type="button" className="rounded border px-2 py-0.5" style={{ borderColor: "var(--line)" }} disabled={(page + 1) * size >= data.total} onClick={() => setPage(page + 1)}>
                    →
                  </button>
                </span>
              </div>
            </Card>
          </section>
        </>
      )}
    </div>
  );
}
