"use client";
// Espacios latentes (análisis complementario, paper §7.6): cómo organizan los jueces los fonemas y
// las palabras, y a qué palabras van los errores de TinyReader. Todo sale de
// /api/results/latent (scripts/analyze_latent.py → experiments/latent/). Sin cálculos acá.
import { Loading, useAppData } from "@/components/AppData";
import { type Json } from "@/components/api";
import { Card, fmt, PageHeader, Pending, SectionTitle, useApi } from "@/components/ui";
import { useMemo, useState } from "react";

const LANGS = ["es", "fr", "en"];
const BROAD_ORDER = [
  "oclusiva", "fricativa", "africada", "nasal", "lateral", "vibrante", "aproximante",
  "vocal alta", "vocal media-alta", "vocal media", "vocal media-baja", "vocal baja", "diptongo",
];
const PALETTE = [
  "#1f77b4", "#7fa8d6", "#ff7f0e", "#e8a65c", "#2ca02c", "#86c97a", "#d62728",
  "#f08a8a", "#9467bd", "#b9a3d6", "#8c564b", "#c49c94", "#e377c2", "#7f7f7f", "#17becf", "#bcbd22",
];
const FEATURES: Record<string, string> = {
  broad: "clase amplia",
  modo: "modo",
  lugar: "lugar",
  sonoridad: "sonoridad",
  altura: "altura",
  anterioridad: "anterioridad",
  redondeada: "redondeada",
  nasal: "nasal",
};

function colorScale(values: string[], keepOrder = false) {
  const uniq = Array.from(new Set(values));
  const ordered = keepOrder ? uniq : [...BROAD_ORDER.filter((v) => uniq.includes(v)), ...uniq.filter((v) => !BROAD_ORDER.includes(v)).sort()];
  const map = new Map(ordered.map((v, i) => [v, v === "-" ? "var(--line)" : PALETTE[i % PALETTE.length]]));
  return { color: (v: string) => map.get(v) ?? "var(--muted)", legend: ordered };
}

function Legend({ items, color }: { items: string[]; color: (v: string) => string }) {
  return (
    <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-xs">
      {items.map((k) => (
        <span key={k} className="inline-flex items-center gap-1">
          <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: color(k) }} />
          {k === "-" ? "no aplica" : k}
        </span>
      ))}
    </div>
  );
}

function useScale(xy: number[][], W: number, H: number, P = 18) {
  return useMemo(() => {
    const xs = xy.map((p) => p[0]);
    const ys = xy.map((p) => p[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    return {
      sx: (x: number) => P + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * P),
      sy: (y: number) => H - P - ((y - y0) / (y1 - y0 || 1)) * (H - 2 * P),
    };
  }, [xy, W, H, P]);
}

function PhonemeMap({ ph }: { ph: Json }) {
  const [feat, setFeat] = useState("broad");
  const [hover, setHover] = useState<number | null>(null);
  const W = 560;
  const H = 420;
  const xy: number[][] = ph.pca;
  const { sx, sy } = useScale(xy, W, H, 26);
  const values: string[] = ph.classes.map((c: string, i: number) => (feat === "broad" ? ph.broad[i] : ph.features[c][feat]));
  const { color, legend } = colorScale(values);
  const h = hover != null ? ph.classes[hover] : null;
  return (
    <div>
      <label className="mb-2 flex items-center gap-2 text-sm">
        Color por
        <select className="rounded border px-2 py-1" style={{ borderColor: "var(--line)", background: "var(--bg)" }} value={feat} onChange={(e) => setFeat(e.target.value)}>
          {Object.entries(FEATURES).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
      </label>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-2xl" role="img" aria-label="Fonemas en el espacio del juez (PCA)">
        <rect x={0} y={0} width={W} height={H} fill="none" stroke="var(--line)" />
        {xy.map(([x, y], i) => (
          <g key={ph.classes[i]} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} style={{ cursor: "default" }}>
            <circle cx={sx(x)} cy={sy(y)} r={hover === i ? 8 : 6} fill={color(values[i])} stroke="var(--fg)" strokeOpacity={hover === i ? 0.8 : 0} />
            <text x={sx(x) + 8} y={sy(y) - 6} fontSize={13} fill="var(--fg)" className="ipa">
              {ph.classes[i]}
            </text>
          </g>
        ))}
      </svg>
      <Legend items={legend} color={color} />
      <p className="mt-2 min-h-10 text-xs text-muted">
        {h ? (
          <>
            <b className="ipa text-sm" style={{ color: "var(--fg)" }}>/{h}/</b> ·{" "}
            {Object.entries(ph.features[h])
              .filter(([, v]) => v !== "-")
              .map(([k, v]) => `${k}: ${v}`)
              .join(" · ")}{" "}
            · vecino más cercano: <span className="ipa">/{ph.nearest[hover!]}/</span>
          </>
        ) : (
          `PCA: CP1 ${fmt(ph.pca_variance[0] * 100, 0)} %, CP2 ${fmt(ph.pca_variance[1] * 100, 0)} % de la varianza. Pasá el mouse por un fonema.`
        )}
      </p>
    </div>
  );
}

function WordMap({ words }: { words: Json[] }) {
  const [proj, setProj] = useState<"tsne" | "pca">("tsne");
  const [by, setBy] = useState<"onset_class" | "n_phonemes" | "split">("onset_class");
  const [q, setQ] = useState("");
  const [hover, setHover] = useState<number | null>(null);
  const W = 620;
  const H = 460;
  const xy: number[][] = useMemo(() => words.map((w) => w[proj]), [words, proj]);
  const { sx, sy } = useScale(xy, W, H, 12);
  const valOf = (w: Json) => (by === "n_phonemes" ? (w.n_phonemes >= 10 ? "10+" : String(w.n_phonemes)) : String(w[by]));
  const values = words.map(valOf);
  const { color, legend } =
    by === "n_phonemes" ? colorScale(Array.from(new Set(values)).sort((a, b) => parseInt(a) - parseInt(b)), true) : colorScale(values);
  const query = q.trim().toLowerCase();
  const hits = query ? words.map((w, i) => (w.word.toLowerCase().startsWith(query) ? i : -1)).filter((i) => i >= 0) : [];
  const h = hover != null ? words[hover] : hits.length === 1 ? words[hits[0]] : null;
  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center gap-3 text-sm">
        <label className="flex items-center gap-2">
          Proyección
          <select className="rounded border px-2 py-1" style={{ borderColor: "var(--line)", background: "var(--bg)" }} value={proj} onChange={(e) => setProj(e.target.value as "tsne" | "pca")}>
            <option value="tsne">t-SNE</option>
            <option value="pca">PCA</option>
          </select>
        </label>
        <label className="flex items-center gap-2">
          Color por
          <select className="rounded border px-2 py-1" style={{ borderColor: "var(--line)", background: "var(--bg)" }} value={by} onChange={(e) => setBy(e.target.value as typeof by)}>
            <option value="onset_class">primer fonema</option>
            <option value="n_phonemes">número de fonemas</option>
            <option value="split">partición</option>
          </select>
        </label>
        <input
          className="rounded border px-2 py-1"
          style={{ borderColor: "var(--line)", background: "var(--bg)" }}
          placeholder="Buscar palabra…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          aria-label="Buscar palabra"
        />
        {query ? <span className="text-xs text-muted">{hits.length} {hits.length === 1 ? "coincidencia" : "coincidencias"}</span> : null}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-3xl" role="img" aria-label="Palabras en el espacio del juez">
        <rect x={0} y={0} width={W} height={H} fill="none" stroke="var(--line)" />
        {xy.map(([x, y], i) => (
          <circle
            key={words[i].word_id}
            cx={sx(x)}
            cy={sy(y)}
            r={hover === i ? 5 : 2.6}
            fill={color(valOf(words[i]))}
            fillOpacity={query && !hits.includes(i) ? 0.12 : 0.85}
            onMouseEnter={() => setHover(i)}
            onMouseLeave={() => setHover(null)}
          />
        ))}
        {hits.slice(0, 30).map((i) => (
          <g key={`hit-${i}`}>
            <circle cx={sx(xy[i][0])} cy={sy(xy[i][1])} r={6} fill="none" stroke="var(--fg)" strokeWidth={1.5} />
            <text x={sx(xy[i][0]) + 8} y={sy(xy[i][1]) - 6} fontSize={12} fill="var(--fg)">
              {words[i].word}
            </text>
          </g>
        ))}
      </svg>
      <Legend items={legend} color={color} />
      <p className="mt-2 min-h-10 text-xs text-muted">
        {h ? (
          <>
            <b className="text-sm" style={{ color: "var(--fg)" }}>{h.word}</b> <span className="ipa">/{h.phonemes}/</span> · {h.n_phonemes} fonemas · partición {h.split} · Zipf {fmt(h.zipf, 2)}
          </>
        ) : proj === "tsne" ? (
          "t-SNE conserva vecindades, no distancias globales: sirve para mirar grupos, la medida es la de la tabla. Pasá el mouse por un punto."
        ) : (
          "PCA conserva las direcciones de mayor varianza; las dos primeras componentes explican poco en un espacio de 256 dimensiones."
        )}
      </p>
    </div>
  );
}

function pct(v: number | null | undefined, d = 0) {
  return v == null ? "—" : `${fmt(v * 100, d)} %`;
}

export default function EspaciosPage() {
  const { langLabel } = useAppData();
  const [lang, setLang] = useState("es");
  const sum = useApi("/api/results/latent");
  const det = useApi(sum.data?.available ? `/api/results/latent/${lang}` : null);
  if (!sum.data) return <Loading />;
  const s = sum.data;
  if (!s.available) return <Pending what="El análisis de espacios latentes" path={s.path} />;
  const d = det.data;
  return (
    <div className="space-y-12">
      <PageHeader
        eyebrow="Resultados · complementario"
        title="Espacios latentes"
        lead="Cómo organizan los jueces los fonemas y las palabras, y a qué palabras van los errores de TinyReader. Es exploratorio: el resultado principal es la comparación entre idiomas. Distancia euclídea, la misma geometría con la que se entrenan TinyEyes y TinyReader."
      />

      <section>
        <SectionTitle n={1} title="Resumen por idioma" />
        <Card>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-muted">
                  <th className="py-1 pr-3"></th>
                  {LANGS.map((l) => (
                    <th key={l} className="py-1 pr-3">{langLabel(l)}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="tabular-nums">
                <tr><td className="py-1 pr-3">Fonemas: distancia ~ rasgos fonéticos (ρ de Spearman)</td>{LANGS.map((l) => <td key={l}>{fmt(s.phonemes[l]?.rsa_features?.rho)}</td>)}</tr>
                <tr><td className="py-1 pr-3">Fonemas: silueta vocal/consonante (azar ≈ 0)</td>{LANGS.map((l) => <td key={l}>{fmt(s.phonemes[l]?.silhouette?.clase?.silhouette)}</td>)}</tr>
                <tr><td className="py-1 pr-3">Fonemas: silueta por sonoridad</td>{LANGS.map((l) => <td key={l}>{fmt(s.phonemes[l]?.silhouette?.sonoridad?.silhouette)}</td>)}</tr>
                <tr><td className="py-1 pr-3">Fonemas: silueta por modo</td>{LANGS.map((l) => <td key={l}>{fmt(s.phonemes[l]?.silhouette?.modo?.silhouette)}</td>)}</tr>
                <tr><td className="py-1 pr-3">Fonemas: silueta por lugar</td>{LANGS.map((l) => <td key={l}>{fmt(s.phonemes[l]?.silhouette?.lugar?.silhouette)}</td>)}</tr>
                <tr><td className="py-1 pr-3">Palabras: distancia ~ distancia de edición (ρ)</td>{LANGS.map((l) => <td key={l}>{fmt(s.words[l]?.rsa_edit?.rho)}</td>)}</tr>
                <tr><td className="py-1 pr-3">Palabras: ρ con el segundo juez</td>{LANGS.map((l) => <td key={l}>{fmt(s.words[l]?.rho_judge_seed1)}</td>)}</tr>
                <tr><td className="py-1 pr-3">Palabras: 5 vecinos con el mismo primer fonema (azar)</td>{LANGS.map((l) => <td key={l}>{pct(s.words[l]?.knn5?.primer_fonema?.observado)} ({pct(s.words[l]?.knn5?.primer_fonema?.azar)})</td>)}</tr>
                <tr><td className="py-1 pr-3">Palabras: 5 vecinos con el mismo último fonema (azar)</td>{LANGS.map((l) => <td key={l}>{pct(s.words[l]?.knn5?.ultimo_fonema?.observado)} ({pct(s.words[l]?.knn5?.ultimo_fonema?.azar)})</td>)}</tr>
                <tr><td className="py-1 pr-3">Errores de la lectura: distancia de edición a la correcta (palabra al azar)</td>{LANGS.map((l) => <td key={l}>{fmt(s.reader_errors[l]?.lectura?.edit_to_target_errors)} ({fmt(s.reader_errors[l]?.lectura?.edit_to_target_random_word)})</td>)}</tr>
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-xs text-muted">
            p por permutación ≤ 0,002 en todas las correlaciones y siluetas. Fuente: <code>{s.path}</code>.
          </p>
        </Card>
      </section>

      <div role="tablist" className="flex gap-1 border-b" style={{ borderColor: "var(--line)" }}>
        {LANGS.map((l) => (
          <button
            key={l}
            role="tab"
            aria-selected={lang === l}
            onClick={() => setLang(l)}
            className={`-mb-px border-b-2 px-3 py-2 text-sm ${lang === l ? "font-semibold" : "text-muted"}`}
            style={{ borderColor: lang === l ? "var(--fg)" : "transparent" }}
          >
            {langLabel(l)}
          </button>
        ))}
      </div>

      {!d ? (
        <Loading />
      ) : (
        <>
          <section>
            <SectionTitle n={2} title={`Fonemas en el espacio del juez · ${langLabel(lang)}`} />
            <Card>
              <PhonemeMap ph={d.phonemes} />
            </Card>
          </section>

          <section>
            <SectionTitle n={3} title={`Palabras en el espacio del juez · ${langLabel(lang)}`} />
            <Card>
              <WordMap words={d.words.words} />
            </Card>
          </section>

          <section>
            <SectionTitle n={4} title={`Errores de TinyReader · ${langLabel(lang)}`} />
            <div className="grid gap-4 lg:grid-cols-2">
              {(["lectura", "oraculo"] as const).map((c) => {
                const r = d.reader_errors[c];
                return (
                  <Card key={c}>
                    <p className="mb-1 font-semibold">{c === "lectura" ? "Lectura (TinyEyes)" : "Oráculo (fonemas reales)"}</p>
                    <p className="mb-2 text-xs text-muted">
                      {r.errors} errores en {r.series} series ({pct(r.error_rate, 1)}). Distancia de edición a la correcta: {fmt(r.edit_to_target_errors)} (palabra al azar {fmt(r.edit_to_target_random_word)}).
                      {r.chosen_closer_to_rule_reading != null ? ` Se parecen más a la lectura por regla que la correcta: ${pct(r.chosen_closer_to_rule_reading, 1)}.` : ""}
                    </p>
                    <table className="w-full text-sm">
                      <thead>
                        <tr className="text-left text-muted">
                          <th className="py-1 pr-2">Palabra</th>
                          <th className="py-1 pr-2">Eligió</th>
                          <th className="py-1 text-right">Veces</th>
                        </tr>
                      </thead>
                      <tbody>
                        {r.top_confusions.slice(0, 10).map((t: Json, i: number) => (
                          <tr key={i} className="border-t" style={{ borderColor: "var(--line)" }}>
                            <td className="py-1 pr-2">{t.target} <span className="ipa text-xs text-muted">/{t.target_ph}/</span></td>
                            <td className="py-1 pr-2">{t.chosen} <span className="ipa text-xs text-muted">/{t.chosen_ph}/</span></td>
                            <td className="py-1 text-right tabular-nums">{t.count}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </Card>
                );
              })}
            </div>
          </section>
        </>
      )}

      <section>
        <SectionTitle n={5} title="Entre idiomas: geometría de los fonemas compartidos" />
        <Card>
          <table className="text-sm">
            <thead>
              <tr className="text-left text-muted">
                <th className="py-1 pr-4">Par</th>
                <th className="py-1 pr-4">Fonemas compartidos</th>
                <th className="py-1">ρ de Spearman</th>
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {Object.entries(s.phonemes_cross_language as Record<string, Json>).map(([k, v]) => (
                <tr key={k}>
                  <td className="py-1 pr-4">{k.split("-").map((l) => langLabel(l)).join(" – ")}</td>
                  <td className="py-1 pr-4">{v.n}</td>
                  <td className="py-1">{fmt(v.rho)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-muted">
            Cada juez se entrenó por separado. Si la distancia entre dos fonemas es parecida en los dos idiomas, los jueces aprendieron una geometría fonética común.
          </p>
        </Card>
      </section>
    </div>
  );
}
