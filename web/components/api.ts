// Acceso a la API. Los tipos salen del OpenAPI de FastAPI (types/api.d.ts,
// generado con `npm run gen:types:file`), no se escriben a mano.
import type { components } from "@/types/api";
import { getCurrentPackage, MISSING_EVENT, packageUrl, RESULTS_MODE } from "./mode";
import { samplesJsonUrl } from "./samples";

export type Step = components["schemas"]["StepOut"];
export type Param = components["schemas"]["ParamOut"];
export type Control = components["schemas"]["ControlOut"];
export type Run = components["schemas"]["RunOut"];
export type ParamsOut = components["schemas"]["ParamsOut"];
export type RunCreate = components["schemas"]["RunCreate"];
export type RunCreated = components["schemas"]["RunCreated"];

/* eslint-disable @typescript-eslint/no-explicit-any */
export type Json = any;

export class ApiError extends Error {
  status: number;
  detail: Json;
  /** Modo resultados: la consulta no está en el paquete de la corrida. */
  notInPackage: boolean;
  constructor(status: number, detail: Json, notInPackage = false) {
    super(typeof detail === "string" ? detail : formatDetail(detail));
    this.status = status;
    this.detail = detail;
    this.notInPackage = notInPackage;
  }
}

export function formatDetail(detail: Json): string {
  if (Array.isArray(detail)) {
    return detail
      .map((d) => (d && typeof d === "object" ? `${d.key ?? (d.loc ?? []).join(".")}: ${d.message ?? d.msg}` : String(d)))
      .join(" · ");
  }
  if (detail && typeof detail === "object") return JSON.stringify(detail);
  return String(detail ?? "Error");
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail: Json = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail ?? body;
    } catch {
      /* sin cuerpo JSON */
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export function qs(params: Record<string, string | number | undefined | null>): string {
  const parts = Object.entries(params)
    .filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`);
  return parts.length ? `?${parts.join("&")}` : "";
}

/** GET a la API; en modo resultados, el JSON del paquete con la misma clave (nunca /api). */
export async function apiGet<T = Json>(path: string, signal?: AbortSignal): Promise<T> {
  if (RESULTS_MODE) {
    const id = getCurrentPackage();
    if (!id) throw new ApiError(404, "No hay una corrida publicada elegida.", true);
    let res = await fetch(packageUrl(path, id), { signal, cache: "no-store" });
    // Lo que no es de la corrida (audio, letras, diccionario) puede estar en las muestras de datos
    if (res.status === 404) res = await fetch(samplesJsonUrl(path), { signal, cache: "no-store" });
    if (res.status === 404) {
      // Aviso para la página (components/ResultsMode.tsx: MissingNotice): esto no se publicó
      window.dispatchEvent(new CustomEvent(MISSING_EVENT, { detail: path }));
      throw new ApiError(404, `Esto no está en el paquete de ${id}: se ve en modo procesamiento, con la API.`, true);
    }
    return handle<T>(res);
  }
  return handle<T>(await fetch(path, { signal, cache: "no-store" }));
}

export async function apiSend<T = Json>(method: "POST" | "PUT", path: string, body: unknown): Promise<T> {
  if (RESULTS_MODE) throw new ApiError(405, "Modo resultados: no hay API para lanzar ni cambiar nada.");
  return handle<T>(
    await fetch(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  );
}
