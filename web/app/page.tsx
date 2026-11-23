"use client";
// Inicio: la hipótesis (de pipeline.yaml y MIGRACION.md, vía la API), el estado
// de los datos y el contenido teórico que estaba en app.py (Streamlit).
import Link from "next/link";
import { useEffect, useState } from "react";
import { Loading, useAppData } from "@/components/AppData";
import { apiGet, type Json } from "@/components/api";
import { DataStateBadge, LangPill, Notice } from "@/components/Badges";
import { Md } from "@/components/Md";

function Hypothesis() {
  const { meta } = useAppData();
  const [mig, setMig] = useState<Json | null>(null);
  useEffect(() => {
    apiGet("/api/pipeline")
      .then((p) => setMig(p.migracion))
      .catch(() => undefined);
  }, []);
  if (!meta) return <Loading />;
  return (
    <section className="card space-y-3 border-l-4 p-5" style={{ borderLeftColor: "var(--lexicon)" }}>
      <h2 className="text-xl font-bold">La hipótesis</h2>
      <p className="leading-relaxed">{meta.question}</p>
      <p className="text-xs text-muted">Fuente: pipeline.yaml (question)</p>
      {mig?.hypothesis ? (
        <details>
          <summary className="cursor-pointer text-sm font-semibold">{mig.hypothesis.title}: consecuencias para el diseño</summary>
          <div className="mt-2 text-sm">
            <Md text={mig.hypothesis.text} />
          </div>
          <p className="text-xs text-muted">Fuente: MIGRACION.md</p>
        </details>
      ) : null}
      <Notice tone="warn">
        La opacidad de cada ortografía se va a <strong>medir</strong> desde los datos (entropía H(fonema | grafema) sobre el vocabulario transcripto en IPA,
        nodo <code>t_opacity</code>, planificado). Los índices escritos a mano del código viejo no se usan.
      </Notice>
    </section>
  );
}

function DataStatus() {
  const { status } = useAppData();
  if (!status) return <Loading />;
  return (
    <section className="space-y-3">
      <h2 className="text-xl font-bold">Qué hay en disco</h2>
      {status.missing.length ? (
        <Notice tone="error">
          <p className="font-semibold">Faltan los datos: no hay archivos .wav ni .jpg en disco, sólo el listado en data/master_dataset_config.json.</p>
          <ul className="mt-1 list-disc pl-5">
            {status.missing.map((m: Json) => (
              <li key={m.step}>
                {m.what}: generalo en{" "}
                <Link className="underline" href={`${m.route}/`}>
                  {m.route}
                </Link>
              </li>
            ))}
          </ul>
          <p className="mt-1">
            Tampoco hay checkpoints: quedan {status.legacy.meta_files} archivos .meta.json de Streamlit ({status.legacy.ckpt_on_disk} con su .ckpt). Hasta
            regenerar y entrenar no hay corridas para mostrar.
          </p>
        </Notice>
      ) : null}
      <div className="grid gap-3 sm:grid-cols-3">
        {status.languages.map((l: Json) => (
          <div key={l.language} className="card p-3 text-sm">
            <LangPill code={l.language} />
            <dl className="mt-2 space-y-1.5">
              {[
                ["Palabras (audio)", l.words, `${l.words.units} palabras`],
                ["Unidades (audio)", l.units, `${l.units.units} unidades`],
                ["Grafemas (imagen)", l.visual, `${l.visual.graphemes}/${l.visual.graphemes_expected} grafemas`],
              ].map(([label, s, desc]) => (
                <div key={label as string} className="flex flex-wrap items-center justify-between gap-1">
                  <dt>{label as string}</dt>
                  <dd className="flex items-center gap-2">
                    <span className="text-xs text-muted">
                      {desc as string} · {(s as Json).files_on_disk}/{(s as Json).files_listed} archivos
                    </span>
                    <DataStateBadge state={(s as Json).state} />
                  </dd>
                </div>
              ))}
            </dl>
          </div>
        ))}
      </div>
    </section>
  );
}

const PROCESS = [
  { href: "/datos/audio/", title: "Datos", color: "var(--muted)", text: "Audio sintético (gTTS) e imágenes de grafemas, con aumentación." },
  { href: "/via-auditiva/fonemas/", title: "Vía auditiva", color: "var(--sound)", text: "TinyEars aprende unidades y palabras habladas: el léxico auditivo." },
  { href: "/via-visual/grafemas/", title: "Vía visual", color: "var(--ink)", text: "TinyEyes reconoce la identidad de cada grafema." },
  { href: "/lectura/g2p/", title: "Lectura", color: "var(--lexicon)", text: "TinySpeller y TinyReader: del grafema a la imagen fonémica y a la palabra." },
];

export default function Home() {
  return (
    <div className="space-y-8">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Conciencia fonológica y adquisición de la lectura</h1>
        <p className="mt-2 max-w-3xl text-muted">
          Un modelo computacional de cómo se aprende a leer: integrar la vía auditiva y la visual y concatenar fonemas hasta llegar a la imagen auditiva de
          la palabra. Se compara español, francés e inglés.
        </p>
      </header>

      <Hypothesis />
      <DataStatus />

      <section className="space-y-3">
        <h2 className="text-xl font-bold">El proceso, de lo sensorial a lo léxico</h2>
        <ol className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {PROCESS.map((p, i) => (
            <li key={p.href}>
              <Link href={p.href} className="card block h-full border-t-4 p-3 hover:shadow" style={{ borderTopColor: p.color }}>
                <span className="text-xs text-muted">{i + 1}</span>
                <h3 className="font-semibold" style={{ color: p.color === "var(--muted)" ? undefined : p.color }}>
                  {p.title}
                </h3>
                <p className="mt-1 text-sm text-muted">{p.text}</p>
              </Link>
            </li>
          ))}
        </ol>
        <p className="text-sm">
          El método completo, con lo que recibe y entrega cada paso y su estado de control, está en{" "}
          <Link className="underline" href="/pipeline/">
            Pipeline
          </Link>
          .
        </p>
      </section>

      <section className="card space-y-2 p-5">
        <h2 className="text-xl font-bold">Fundamentos</h2>
        <div className="prose-ts text-[15px]">
          <p>
            TinySpeak es un experimento de neurociencia computacional: simula cómo se aprende a leer integrando la ruta <strong>auditiva</strong> y la{" "}
            <strong>visual</strong>.
          </p>
          <h3 className="mt-4 font-semibold">1. Conciencia fonológica y síntesis auditiva</h3>
          <p>
            La hipótesis de partida es que aprender a leer depende de la <strong>conciencia fonológica</strong>: identificar, manipular y concatenar sonidos
            (fonemas).
          </p>
          <ul>
            <li>
              <strong>El proceso:</strong> al leer, se concatenan los fonemas decodificados de lo visual para formar una <strong>imagen auditiva</strong> de la
              palabra.
            </li>
            <li>
              <strong>El reconocimiento:</strong> esa imagen auditiva se contrasta con el léxico mental. Si coincide con una palabra conocida, hay
              reconocimiento léxico.
            </li>
          </ul>
          <h3 className="mt-4 font-semibold">2. Transparencia ortográfica</h3>
          <p>Se compara en tres idiomas con distinta relación entre grafema y fonema:</p>
          <ul>
            <li>
              <strong>Español:</strong> ortografía transparente; la relación entre letras y sonidos es casi biunívoca.
            </li>
            <li>
              <strong>Francés:</strong> intermedia; reglas posicionales, varios grafemas para un mismo sonido y letras mudas.
            </li>
            <li>
              <strong>Inglés:</strong> opaca; un mismo grafema puede sonar de varias maneras (o de ninguna) según el contexto.
            </li>
          </ul>
          <h3 className="mt-4 font-semibold">3. Codificación predictiva</h3>
          <p>
            El modelo aprende minimizando el error entre el sonido &ldquo;imaginado&rdquo; a partir de lo visual y la percepción auditiva real. En el código
            actual, ese error es una MSE contra el centroide del banco léxico (pregunta abierta 7 de MIGRACION.md).
          </p>
        </div>
      </section>

      <section className="card space-y-3 p-5">
        <h2 className="text-xl font-bold">Los eslabones del modelo</h2>
        <div className="grid gap-4 md:grid-cols-2">
          <article className="border-l-4 pl-3" style={{ borderColor: "var(--sound)" }}>
            <h3 className="font-semibold">TinyEars · corteza auditiva</h3>
            <p className="mt-1 text-sm leading-relaxed">
              Procesa espectrogramas en escala mel, que imitan la resolución no lineal del oído. Convoluciones y un Transformer sobre el espectrograma dan el
              espacio latente auditivo de referencia, al que tiene que llegar el resto del sistema.
            </p>
          </article>
          <article className="border-l-4 pl-3" style={{ borderColor: "var(--ink)" }}>
            <h3 className="font-semibold">TinyEyes · vía visual ventral</h3>
            <p className="mt-1 text-sm leading-relaxed">
              Una red convolucional extrae rasgos de cada grafema (de bordes a formas). La aumentación con rotación, ruido y fuentes busca que reconozca la letra
              y no el píxel.
            </p>
          </article>
          <article className="border-l-4 pl-3" style={{ borderColor: "var(--lexicon)" }}>
            <h3 className="font-semibold">TinySpeller · ruta subléxica (G2P)</h3>
            <p className="mt-1 text-sm leading-relaxed">
              Recibe la representación visual de un grafema y genera su imagen fonémica en el espacio latente auditivo. Hoy el blanco es un fonema fijo por
              grafema; que dependa de la palabra es una decisión pendiente (MIGRACION.md, Hipótesis).
            </p>
          </article>
          <article className="border-l-4 pl-3" style={{ borderColor: "var(--lexicon)" }}>
            <h3 className="font-semibold">TinyReader · integración (P2W)</h3>
            <p className="mt-1 text-sm leading-relaxed">
              Resume la secuencia de imágenes fonémicas y la compara con la forma auditiva de las palabras escuchadas antes: acceso al léxico auditivo.
            </p>
          </article>
        </div>
        <p className="text-xs text-muted">Texto trasladado de app.py (Streamlit) y ajustado a lo que hace el código hoy.</p>
      </section>
    </div>
  );
}
