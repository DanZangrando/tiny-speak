// Navegación: sigue el proceso de la conciencia fonológica, de lo sensorial a
// lo léxico. El color de cada grupo es el de su vía (tinyspeak-ui).
export type NavItem = { href: string; label: string };
export type NavGroup = { key: string; label: string; color: string; items: NavItem[] };

export const NAV: NavGroup[] = [
  { key: "experimento", label: "Experimento", color: "var(--muted)", items: [{ href: "/experimento/", label: "Diccionario y partición" }] },
  {
    key: "datos",
    label: "Datos",
    color: "var(--muted)",
    items: [
      { href: "/datos/audio/", label: "Audio" },
      { href: "/datos/visual/", label: "Imágenes" },
    ],
  },
  {
    key: "via-auditiva",
    label: "Vía auditiva",
    color: "var(--sound)",
    items: [
      { href: "/via-auditiva/fonemas/", label: "TinyEars · fonemas" },
      { href: "/via-auditiva/palabras/", label: "TinyEars · palabras" },
    ],
  },
  { key: "via-visual", label: "Vía visual", color: "var(--ink)", items: [{ href: "/via-visual/grafemas/", label: "TinyEyes · grafemas" }] },
  {
    key: "lectura",
    label: "Lectura",
    color: "var(--lexicon)",
    items: [
      { href: "/lectura/g2p/", label: "TinySpeller · G2P" },
      { href: "/lectura/p2w/", label: "TinyReader · P2W" },
      { href: "/lectura/recorrido/", label: "Recorrido de una palabra" },
    ],
  },
  {
    key: "resultados",
    label: "Resultados",
    color: "var(--fg)",
    items: [
      { href: "/resultados/modelos/", label: "Modelos" },
      { href: "/resultados/transparencia/", label: "Transparencia" },
    ],
  },
];

export const NAV_EXTRA: NavItem[] = [
  { href: "/pipeline/", label: "Pipeline" },
  { href: "/corridas/", label: "Corridas" },
];

export function groupColor(group: string): string {
  return NAV.find((g) => g.key === group)?.color ?? "var(--fg)";
}
