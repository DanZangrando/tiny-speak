"use client";
// Informes de test de los lanzadores (jueces, centroides, TinyEyes, TinyReader), tal
// como los entrega /api/reports. No se calcula nada acá: se dibujan las cifras del
// informe con su azar al lado y se dice de qué archivo salen.
import { useState } from "react";
import { useAppData } from "./AppData";
import { qs, type Json } from "./api";
import { JudgeBadge, LangPill, Notice, Pill } from "./Badges";
import { HistoryCharts } from "./charts";
import { DocTable } from "./Doc";
import { useApi } from "./ui";

export function pct(v: number | null | undefined, d = 1): string {
  return v == null || Number.isNaN(v) ? "—" : `${(v * 100).toLocaleString("es-AR", { minimumFractionDigits: d, maximumFractionDigits: d })} %`;
}

export function num(v: number | null | undefined, d = 3): string {
  return v == null || Number.isNaN(v) ? "—" : v.toLocaleString("es-AR", { minimumFractionDigits: d, maximumFractionDigits: d });
}

/** separation_ratio de centroids.json: un número (informes viejos) o {min, median, mean}; se muestra la mediana. */
export function separation(v: unknown): number | null {
  if (typeof v === "number") return v;
  if (v && typeof v === "object" && "median" in v) return Number((v as { median: number }).median);
  return null;
}

export function OriginPill({ origin }: { origin: string }) {
  const { meta } = useAppData();
  const o = meta?.report_origins?.[origin];
  return (
    <Pill color={o?.color ?? "var(--muted)"} title={o?.help}>
      {o?.label ?? origin}
    </Pill>
  );
}

/** Barras horizontales de exactitud por clase, con el azar marcado. */
export function AccuracyBars({ items, chance, mono = true }: { items: { label: string; value: number; n?: number }[]; chance?: number | null; mono?: boolean }) {
  return (
    <ul className={`grid gap-x-6 gap-y-1 text-xs sm:grid-cols-2 ${mono ? "ipa" : ""}`}>
      {items.map((it) => (
        <li key={it.label} className="flex items-center gap-2">
          <span className="w-12 shrink-0 truncate text-right font-semibold" title={it.label}>
            {it.label}
          </span>
          <span className="relative h-3 min-w-0 flex-1 rounded-sm" style={{ background: "color-mix(in srgb, var(--fg) 7%, transparent)" }}>
            <span className="absolute inset-y-0 left-0 rounded-sm" style={{ width: `${Math.max(0, Math.min(1, it.value)) * 100}%`, background: "var(--lexicon)" }} />
            {chance != null ? <span className="absolute inset-y-[-2px] w-px" style={{ left: `${chance * 100}%`, background: "var(--fg)" }} title="azar" /> : null}
          </span>
          <span className="w-20 shrink-0 text-right tabular-nums text-muted">
            {pct(it.value, 0)}
            {it.n != null ? ` · ${it.n}` : ""}
          </span>
        </li>
      ))}
    </ul>
  );
}

function Prov({ p, locations }: { p: Json; locations?: string[] }) {
  if (!p) return null;
  return (
    <p className="text-xs text-muted">
      Commit <code>{p.commit ? String(p.commit).slice(0, 10) : "—"}</code>
      {p.dirty ? (
        <span style={{ color: "#c98a12" }}> · con cambios sin commitear{p.diff_file ? ` (${p.diff_file})` : ""}</span>
      ) : p.dirty === false ? (
        " · árbol limpio"
      ) : null}
      {p.started ? ` · empezó ${p.started}` : ""}
      {p.created ? ` · informe ${p.created}` : ""}
      {p.gpu ? ` · ${p.gpu}` : ""}
      {locations?.length ? (
        <>
          {" "}
          · {locations.map((l) => <code key={l} className="mr-1">{l}/</code>)}
        </>
      ) : null}
    </p>
  );
}

function Selectable({ selected, onClick, children }: { selected: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <tr
      onClick={onClick}
      className="cursor-pointer border-t align-top hover:bg-[color-mix(in_srgb,var(--fg)_4%,transparent)]"
      style={{ borderColor: "var(--line)", background: selected ? "color-mix(in srgb, var(--ink) 8%, transparent)" : undefined }}
    >
      {children}
    </tr>
  );
}

function Th({ children }: { children?: React.ReactNode }) {
  return <th className="py-1 pr-3 font-medium whitespace-nowrap">{children}</th>;
}

// ---------------------------------------------------------------------------
// Jueces
// ---------------------------------------------------------------------------

export function JudgeTable({ rows, selected, onSelect, showCentroids = false }: { rows: Json[]; selected?: string | null; onSelect?: (id: string) => void; showCentroids?: boolean }) {
  if (!rows.length) return <p className="text-sm text-muted">Todavía no hay informes.</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[760px] text-sm">
        <thead className="text-left text-xs text-muted">
          <tr>
            <Th>Configuración</Th>
            <Th>Idioma</Th>
            <Th>Semilla</Th>
            <Th>Origen</Th>
            <Th>κ</Th>
            <Th>Exactitud</Th>
            <Th>Exact. balanceada</Th>
            <Th>Piper / MSWC</Th>
            <Th>Azar</Th>
            <Th>Compuerta</Th>
            {showCentroids ? <Th>Centroides</Th> : null}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <Selectable key={r.id} selected={selected === r.id} onClick={() => onSelect?.(r.id)}>
              <td className="py-1.5 pr-3">
                <code className="text-xs">{r.cfg}</code>
                <span className="block text-xs text-muted">{r.judge === "phonemes" ? "fonemas" : r.judge === "words" ? "palabras" : r.judge}</span>
              </td>
              <td className="pr-3">
                <LangPill code={r.language} />
              </td>
              <td className="pr-3 tabular-nums">{r.seed ?? "—"}</td>
              <td className="pr-3">
                <OriginPill origin={r.origin} />
              </td>
              <td className="pr-3 tabular-nums">{num(r.kappa)}</td>
              <td className="pr-3 tabular-nums">{pct(r.accuracy)}</td>
              <td className="pr-3 tabular-nums">{pct(r.balanced_accuracy)}</td>
              <td className="pr-3 text-xs tabular-nums">
                {r.per_source ? `${pct(r.per_source.piper?.accuracy, 0)} / ${pct(r.per_source.mswc?.accuracy, 0)}` : "—"}
              </td>
              <td className="pr-3 tabular-nums">{pct(r.chance)}</td>
              <td className="pr-3">
                <JudgeBadge gate={r.gate} />
              </td>
              {showCentroids ? (
                <td className="pr-3 text-xs">
                  {r.centroids ? (
                    <>
                      más cercano {pct(r.centroids.nearest_centroid_test_accuracy)}
                      <span className="block text-muted">separación (mediana) {num(separation(r.centroids.separation_ratio), 2)}</span>
                    </>
                  ) : (
                    <span className="text-muted">{r.has_checkpoint ? "sin calcular" : "sin checkpoint"}</span>
                  )}
                </td>
              ) : null}
            </Selectable>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function JudgeDetail({ id }: { id: string }) {
  const { data, err } = useApi(`/api/reports/judges/detail${qs({ id })}`);
  if (err) return <Notice tone="error">{err}</Notice>;
  if (!data) return <p className="text-sm text-muted">Cargando el informe…</p>;
  const s = data.summary;
  const rep = data.report;
  const perClass = Object.entries(rep.per_class ?? {}).map(([label, v]: [string, Json]) => ({ label, value: v.accuracy, n: v.n }));
  const perVoice = Object.entries(rep.per_voice ?? {}).map(([label, v]: [string, Json]) => [label, pct(v.accuracy), String(v.n)]);
  const big = perClass.length > 60;
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="font-semibold">
          {s.judge === "phonemes" ? "Juez de fonemas" : "Juez de palabras"} <code className="text-sm">{s.cfg}</code>
        </h3>
        <LangPill code={s.language} />
        <OriginPill origin={s.origin} />
        <JudgeBadge gate={s.gate} />
      </div>
      <Notice>{data.split_note}</Notice>
      {s.gate?.reason ? <p className="text-sm" style={{ color: "#c0392b" }}>{s.gate.reason}</p> : null}
      {s.gate?.threshold_source ? <p className="text-xs text-muted">Umbral: {s.gate.threshold_source}</p> : null}
      <div className="grid gap-3 sm:grid-cols-4">
        {[
          ["κ de Cohen", num(s.kappa)],
          ["Exactitud", pct(s.accuracy)],
          ["Exactitud balanceada", pct(s.balanced_accuracy)],
          ["Azar (1/clases)", pct(s.chance, 2)],
        ].map(([k, v]) => (
          <div key={k} className="rounded border p-2" style={{ borderColor: "var(--line)" }}>
            <p className="text-xs text-muted">{k}</p>
            <p className="text-lg font-semibold tabular-nums">{v}</p>
          </div>
        ))}
      </div>
      <p className="text-xs text-muted">
        {s.n?.toLocaleString("es-AR")} ejemplos de test · {s.n_classes ?? "—"} clases · voces de test: {(s.test_voices ?? []).join(", ") || "—"}
      </p>
      {rep.per_source ? (
        <DocTable
          table={{
            header: ["Fuente", "n", "κ", "Exactitud", "Exact. balanceada"],
            rows: Object.entries(rep.per_source).map(([k, v]: [string, Json]) => [k, String(v.n), num(v.kappa), pct(v.accuracy), pct(v.balanced_accuracy)]),
          }}
        />
      ) : null}
      <div>
        <h4 className="mb-2 text-sm font-semibold">Exactitud por clase (test){big ? " — las 60 peores" : ""}</h4>
        <AccuracyBars items={big ? [...perClass].sort((a, b) => a.value - b.value).slice(0, 60) : perClass} chance={s.chance} mono={s.judge === "phonemes"} />
        <p className="mt-1 text-xs text-muted">La línea vertical es el azar. El número de la derecha es la cantidad de ejemplos de test de la clase.</p>
      </div>
      {rep.top_confusions?.length ? (
        <div>
          <h4 className="mb-2 text-sm font-semibold">Confusiones más frecuentes</h4>
          <DocTable mono table={{ header: ["Real", "Predicha", "n"], rows: rep.top_confusions.slice(0, 15).map((c: Json) => [c.true, c.pred, String(c.n)]) }} />
          <p className="mt-1 text-xs text-muted">El informe guarda los pares más confundidos, no la matriz entera.</p>
        </div>
      ) : null}
      {perVoice.length ? (
        <div>
          <h4 className="mb-2 text-sm font-semibold">Por voz de test (MSWC: todos sus hablantes juntos)</h4>
          <DocTable table={{ header: ["Voz", "Exactitud", "n"], rows: perVoice }} />
        </div>
      ) : null}
      {data.centroids ? (
        <div>
          <h4 className="mb-2 text-sm font-semibold">Centroides (imágenes auditivas de referencia)</h4>
          <DocTable
            table={{
              header: ["Centroide bien clasificado", "Separación (mediana)", "Centroide más cercano en test", "Clasificador en test", "Mín. ejemplos por clase"],
              rows: [
                [
                  pct(data.centroids.centroid_self_accuracy),
                  num(separation(data.centroids.separation_ratio), 2),
                  pct(data.centroids.nearest_centroid_test_accuracy),
                  pct(data.centroids.classifier_test_accuracy),
                  String(data.centroids.min_examples_per_class ?? "—"),
                ],
              ],
            }}
          />
          <p className="mt-1 text-xs text-muted">Fuente: centroids.json (scripts/build_centroids.py)</p>
        </div>
      ) : null}
      <div>
        <h4 className="mb-2 text-sm font-semibold">Historial por época (train y validación)</h4>
        <HistoryCharts rows={data.history} />
      </div>
      <Prov p={s.provenance} locations={s.locations} />
      <p className="text-xs text-muted">Fuente: {data.path}</p>
    </div>
  );
}

// ---------------------------------------------------------------------------
// TinyEyes
// ---------------------------------------------------------------------------

export function EyesTable({ rows, selected, onSelect }: { rows: Json[]; selected?: string | null; onSelect?: (id: string) => void }) {
  if (!rows.length) return <p className="text-sm text-muted">Todavía no hay informes de TinyEyes.</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[620px] text-sm">
        <thead className="text-left text-xs text-muted">
          <tr>
            <Th>Configuración</Th>
            <Th>Idioma</Th>
            <Th>Semilla</Th>
            <Th>Origen</Th>
            <Th>Letras bien (test)</Th>
            <Th>Balanceada</Th>
            <Th>Peores letras</Th>
            <Th>Imágenes</Th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <Selectable key={r.id} selected={selected === r.id} onClick={() => onSelect?.(r.id)}>
              <td className="py-1.5 pr-3">
                <code className="text-xs">{r.cfg}</code>
              </td>
              <td className="pr-3">
                <LangPill code={r.language} />
              </td>
              <td className="pr-3 tabular-nums">{r.seed}</td>
              <td className="pr-3">
                <OriginPill origin={r.origin} />
              </td>
              <td className="pr-3 tabular-nums">{pct(r.letter_accuracy)}</td>
              <td className="pr-3 tabular-nums">{pct(r.balanced_letter_accuracy)}</td>
              <td className="ipa pr-3">{(r.worst_letters ?? []).slice(0, 5).join(" ")}</td>
              <td className="pr-3 tabular-nums">{r.n_images ?? "—"}</td>
            </Selectable>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function EyesDetail({ id }: { id: string }) {
  const { data, err } = useApi(`/api/reports/eyes/detail${qs({ id })}`);
  if (err) return <Notice tone="error">{err}</Notice>;
  if (!data) return <p className="text-sm text-muted">Cargando el informe…</p>;
  const rep = data.report;
  const s = data.summary;
  const per = Object.entries(rep.test?.per_letter ?? {}).map(([label, v]) => ({ label, value: v as number }));
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="font-semibold">
          TinyEyes <code className="text-sm">{s.cfg}</code>
        </h3>
        <LangPill code={s.language} />
        <OriginPill origin={s.origin} />
      </div>
      <Notice>{data.split_note} Una letra cuenta como bien si el juez congelado reconoce cada sonido imaginado y la cantidad.</Notice>
      <p className="text-sm">
        Test: {pct(s.letter_accuracy)} de {s.n_images} imágenes (fuentes nunca vistas) · validación {pct(s.val_letter_accuracy)} · juez de fonemas{" "}
        <code>{s.phoneme_judge ?? "—"}</code>
      </p>
      <div>
        <h4 className="mb-2 text-sm font-semibold">Por letra (test)</h4>
        <AccuracyBars items={per} />
      </div>
      {rep.rules ? (
        <details>
          <summary className="cursor-pointer text-sm font-semibold">Regla de cada letra usada como blanco</summary>
          <DocTable mono table={{ header: ["Letra", "Sonido por regla"], rows: Object.entries(rep.rules).map(([g, ph]) => [g, (ph as string[]).length ? `/${(ph as string[]).join(" ")}/` : "silencio"]) }} />
        </details>
      ) : null}
      <div>
        <h4 className="mb-2 text-sm font-semibold">Historial por época</h4>
        <HistoryCharts rows={data.history} />
      </div>
      <Prov p={s.provenance} locations={s.locations} />
      <p className="text-xs text-muted">Fuente: {data.path}</p>
    </div>
  );
}

// ---------------------------------------------------------------------------
// TinyReader
// ---------------------------------------------------------------------------

export function ReaderTable({ rows, selected, onSelect }: { rows: Json[]; selected?: string | null; onSelect?: (id: string) => void }) {
  if (!rows.length) return <p className="text-sm text-muted">Todavía no hay informes de TinyReader.</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[700px] text-sm">
        <thead className="text-left text-xs text-muted">
          <tr>
            <Th>Condición</Th>
            <Th>Idioma</Th>
            <Th>Semilla</Th>
            <Th>Origen</Th>
            <Th>Juez elige la palabra</Th>
            <Th>Centroide más cercano</Th>
            <Th>Azar</Th>
            <Th>Mejor época</Th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <Selectable key={r.id} selected={selected === r.id} onClick={() => onSelect?.(r.id)}>
              <td className="py-1.5 pr-3">
                <code className="text-xs">{r.cfg}</code>
                <span className="block text-xs text-muted">
                  input {r.input} · blanco {r.target}
                </span>
              </td>
              <td className="pr-3">
                <LangPill code={r.language} />
              </td>
              <td className="pr-3 tabular-nums">{r.seed}</td>
              <td className="pr-3">
                <OriginPill origin={r.origin} />
              </td>
              <td className="pr-3 tabular-nums">{pct(r.test.judge_acc)}</td>
              <td className="pr-3 tabular-nums">{pct(r.test.nearest_acc)}</td>
              <td className="pr-3 tabular-nums">{pct(r.test.chance)}</td>
              <td className="pr-3 tabular-nums">{r.best_epoch ?? "—"}</td>
            </Selectable>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ReaderDetail({ id }: { id: string }) {
  const { data, err } = useApi(`/api/reports/reader/detail${qs({ id })}`);
  const [onlyWrong, setOnlyWrong] = useState(false);
  if (err) return <Notice tone="error">{err}</Notice>;
  if (!data) return <p className="text-sm text-muted">Cargando el informe…</p>;
  const s = data.summary;
  const words: Json[] = data.report.test?.per_word ?? [];
  const metric = s.metric;
  const shown = onlyWrong ? words.filter((w) => (w[metric] ?? 1) < 1) : words;
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="font-semibold">
          TinyReader <code className="text-sm">{s.cfg}</code>
        </h3>
        <LangPill code={s.language} />
        <OriginPill origin={s.origin} />
      </div>
      <Notice>
        {data.split_note} Medida central: entre las {s.n_words_test} palabras de test, que TinyReader nunca leyó, el juez de palabras elige la correcta. Azar{" "}
        {pct(s.test.chance, 2)}.
      </Notice>
      <DocTable
        table={{
          header: ["", "Juez elige la palabra", "Centroide más cercano", "Azar", "MSE"],
          rows: [
            ["test", pct(s.test.judge_acc), pct(s.test.nearest_acc), pct(s.test.chance, 2), num(s.test.mse)],
            ["validación", pct(s.val.judge_acc), pct(s.val.nearest_acc), pct(s.val.chance, 2), num(s.val.mse)],
          ],
        }}
      />
      <p className="text-xs text-muted">
        input = {s.input} · blanco = {s.target} · entropía cruzada = {s.ce} · checkpoint elegido por {s.select} (época {s.best_epoch}) · jueces <code>{s.phoneme_judge}</code>,{" "}
        <code>{s.word_judge}</code>
        {s.eyes ? (
          <>
            {" "}
            · TinyEyes <code>{s.eyes}</code>
          </>
        ) : null}
      </p>
      <div>
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <h4 className="text-sm font-semibold">Por palabra (test)</h4>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={onlyWrong} onChange={(e) => setOnlyWrong(e.target.checked)} /> sólo las que no siempre acierta
          </label>
        </div>
        <div className="max-h-96 overflow-auto">
          <DocTable
            table={{
              header: ["Palabra", "Letras", "Fonemas", "Distancia de reparación", "Juez", "Más cercano"],
              rows: shown.map((w) => [w.word, String(w.n_letters), String(w.n_phonemes ?? "—"), String(w.repair_distance ?? "—"), pct(w.judge_acc, 0), pct(w.nearest_acc, 0)]),
            }}
          />
        </div>
        <p className="mt-1 text-xs text-muted">Cada palabra se lee varias veces (otra fuente por letra en cada lectura): el valor es la fracción de lecturas acertadas.</p>
      </div>
      <div>
        <h4 className="mb-2 text-sm font-semibold">Historial por época</h4>
        <HistoryCharts rows={data.history} chancePct={s.test.chance} />
      </div>
      <Prov p={s.provenance} locations={s.locations} />
      <p className="text-xs text-muted">Fuente: {data.path}</p>
    </div>
  );
}

/** Lista + detalle de los informes de un paso. */
export function ReportsBrowser({ step, judge, centroids = false }: { step: "judges" | "eyes" | "reader"; judge?: "phonemes" | "words"; centroids?: boolean }) {
  const { data, err } = useApi(`/api/reports/${step}${qs({ judge })}`);
  const [sel, setSel] = useState<string | null>(null);
  if (err) return <Notice tone="error">{err}</Notice>;
  if (!data) return <p className="text-sm text-muted">Cargando informes…</p>;
  const rows: Json[] = data.rows;
  const id = sel ?? rows.find((r) => r.origin !== "piloto")?.id ?? rows[0]?.id ?? null;
  return (
    <div className="space-y-4">
      <p className="text-xs text-muted">
        Se leen de {data.roots.map((r: string) => <code key={r} className="mr-1">{r}</code>)}. Tocá una fila para ver su informe.
      </p>
      {step === "judges" ? <JudgeTable rows={rows} selected={id} onSelect={setSel} showCentroids={centroids} /> : null}
      {step === "eyes" ? <EyesTable rows={rows} selected={id} onSelect={setSel} /> : null}
      {step === "reader" ? <ReaderTable rows={rows} selected={id} onSelect={setSel} /> : null}
      {id ? (
        <div className="rounded-md border p-3 sm:p-4" style={{ borderColor: "var(--line)" }}>
          {step === "judges" ? <JudgeDetail id={id} /> : step === "eyes" ? <EyesDetail id={id} /> : <ReaderDetail id={id} />}
        </div>
      ) : null}
    </div>
  );
}
