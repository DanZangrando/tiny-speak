// Navegación en el orden en que se entiende el proyecto: qué se pregunta, con qué
// teoría, cómo se responde, con qué datos, cómo se entrena, qué da y dónde está. Sólo rótulos:
// el contenido de cada sección sale de la API (documentos del proyecto).
export type NavItem = { href: string; label: string };
export type Section = { key: string; href: string; label: string; color: string; items: NavItem[] };

export const SECTIONS: Section[] = [
  { key: "recorrido", href: "/recorrido/", label: "Recorrido", color: "var(--sound)", items: [] },
  { key: "proyecto", href: "/", label: "Proyecto", color: "var(--fg)", items: [] },
  { key: "tesis", href: "/tesis/", label: "Tesis", color: "var(--ink)", items: [] },
  {
    key: "metodo",
    href: "/metodo/",
    label: "Método",
    color: "var(--lexicon)",
    items: [
      { href: "/metodo/", label: "Modelo y pasos" },
      { href: "/metodo/pipeline/", label: "Grafo del pipeline" },
    ],
  },
  {
    key: "datos",
    href: "/datos/",
    label: "Datos",
    color: "var(--sound)",
    items: [
      { href: "/datos/", label: "Resumen" },
      { href: "/datos/letras/", label: "Letras" },
      { href: "/datos/reglas/", label: "Reglas por letra" },
      { href: "/datos/audio/", label: "Audio" },
      { href: "/datos/diccionario/", label: "Diccionario y voces" },
      { href: "/datos/fonemas/", label: "Fonemas" },
      { href: "/datos/segmentacion/", label: "Segmentación en fonemas" },
      { href: "/datos/vocabulario/", label: "Vocabulario y opacidad" },
    ],
  },
  {
    key: "entrenamiento",
    href: "/entrenamiento/",
    label: "Entrenamiento",
    color: "var(--ink)",
    items: [
      { href: "/entrenamiento/", label: "Pasos" },
      { href: "/entrenamiento/juez-fonemas/", label: "1 · Juez de fonemas" },
      { href: "/entrenamiento/juez-palabras/", label: "1 · Juez de palabras" },
      { href: "/entrenamiento/compuerta/", label: "1 · Compuerta" },
      { href: "/entrenamiento/centroides/", label: "1 · Centroides" },
      { href: "/entrenamiento/ojo/", label: "2 · TinyEyes" },
      { href: "/entrenamiento/lector/", label: "3 · TinyReader" },
      { href: "/entrenamiento/corridas/", label: "Corridas de exploración" },
    ],
  },
  {
    key: "resultados",
    href: "/resultados/",
    label: "Resultados",
    color: "var(--fg)",
    items: [
      { href: "/resultados/", label: "Entre idiomas" },
      { href: "/resultados/modelos/", label: "Informes de test" },
      { href: "/resultados/espacios/", label: "Espacios latentes" },
      { href: "/resultados/experimento/", label: "Experimento (corridas)" },
    ],
  },
  { key: "plan", href: "/plan/", label: "Plan", color: "var(--fg)", items: [] },
];

export function norm(p: string) {
  return p.endsWith("/") ? p : `${p}/`;
}

export function sectionOf(path: string): Section {
  const p = norm(path);
  const hit = SECTIONS.filter((s) => s.href !== "/" && p.startsWith(s.href));
  return hit[0] ?? SECTIONS[0];
}

/** Color de la vía de un paso del esquema (group de /api/steps). */
export function groupColor(group: string): string {
  return { "via-auditiva": "var(--sound)", "via-visual": "var(--ink)", lectura: "var(--lexicon)" }[group] ?? "var(--muted)";
}
