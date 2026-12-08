// Dos modos de la misma app (se elige al compilar o al levantar next dev):
// - «procesamiento» (por defecto): con la API FastAPI, para correr, calibrar y revisar.
// - «resultados» (NEXT_PUBLIC_TINYSPEAK_MODE=resultados): sin API. Lee el paquete publicado
//   por scripts/publish_results.py en /paquete/<ID>/ (web/public/paquete o visor/paquete).
//   No hay POST, ni parámetros, ni corridas: sólo se mira lo publicado.
import { packageFile, packageKey } from "./packageKey";

export const RESULTS_MODE = process.env.NEXT_PUBLIC_TINYSPEAK_MODE === "resultados";

/** Corrida publicada que se está mirando (la fija AppDataProvider antes de mostrar las páginas). */
let currentPackage: string | null = null;

export function setCurrentPackage(id: string | null) {
  currentPackage = id;
}

export function getCurrentPackage(): string | null {
  return currentPackage;
}

/** Carpeta del paquete de la corrida elegida (o de otra). */
export function packageBase(id: string | null = currentPackage): string {
  return `/paquete/${encodeURIComponent(id ?? "")}`;
}

/** URL del JSON del paquete que guarda la respuesta de una consulta GET a la API. */
export function packageUrl(apiPath: string, id: string | null = currentPackage): string {
  return `${packageBase(id)}/api/${encodeURIComponent(packageFile(packageKey(apiPath)))}`;
}

/** El paper entero: de la API, o la copia del paquete (sus figuras son las de la corrida). */
export function paperHtmlUrl(): string {
  return RESULTS_MODE ? `${packageBase()}/paper/paper.html` : "/api/paper/html";
}

export const STORAGE_KEY = "tinyspeak.corrida";

/** Evento de window cuando una consulta no está en el paquete (detail: la ruta /api/… pedida). */
export const MISSING_EVENT = "tinyspeak:no-en-paquete";
