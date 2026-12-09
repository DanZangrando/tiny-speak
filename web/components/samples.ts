// Muestras de datos para el modo «resultados» (sin API): audios, espectrogramas, imágenes de letras
// y entradas del diccionario. Las genera scripts/publish_samples.py en public/muestras/ con las
// mismas claves que el paquete de una corrida (components/packageKey.ts):
//   /muestras/api/<clave>.json   respuestas JSON (las pide apiGet si no están en el paquete)
//   /muestras/medios/<clave>.wav o .png
// Las cantidades de acá tienen que ser las del script (allí se explican).
import { packageFile, packageKey } from "./packageKey";
import { RESULTS_MODE } from "./mode";

export const SAMPLES_BASE = "/muestras";

/** Cantidades que pide cada página: en modo resultados, las mismas que publicó el script. */
export const LIMITS = {
  browse: RESULTS_MODE ? 12 : 24,
  phonemePerVoice: RESULTS_MODE ? 2 : 6,
  lettersPerSplit: RESULTS_MODE ? 8 : 24,
};

function sampleFile(apiPath: string, ext: string): string {
  return packageFile(packageKey(apiPath)).replace(/\.json$/, ext);
}

/** URL de un JSON de las muestras. */
export function samplesJsonUrl(apiPath: string): string {
  return `${SAMPLES_BASE}/api/${encodeURIComponent(packageFile(packageKey(apiPath)))}`;
}

/** URL de un audio o imagen de la API; en modo resultados, el archivo de las muestras. */
export function mediaUrl(apiPath: string, ext: ".wav" | ".png"): string {
  return RESULTS_MODE ? `${SAMPLES_BASE}/medios/${encodeURIComponent(sampleFile(apiPath, ext))}` : apiPath;
}

/** Qué entradas del diccionario y qué palabras del piloto tienen audio en las muestras. */
export type SamplesIndex = {
  criterio: Record<string, unknown>;
  diccionario: Record<string, Record<string, string[]>>;
  piloto: string[];
};

let index: Promise<SamplesIndex | null> | null = null;

export function samplesIndex(): Promise<SamplesIndex | null> {
  if (!RESULTS_MODE) return Promise.resolve(null);
  index ??= fetch(`${SAMPLES_BASE}/indice.json`, { cache: "no-store" })
    .then((r) => (r.ok ? (r.json() as Promise<SamplesIndex>) : null))
    .catch(() => null);
  return index;
}
