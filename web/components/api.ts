// Acceso a la API. Los tipos salen del OpenAPI de FastAPI (types/api.d.ts,
// generado con `npm run gen:types:file`), no se escriben a mano.
import type { components } from "@/types/api";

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
  constructor(status: number, detail: Json) {
    super(typeof detail === "string" ? detail : formatDetail(detail));
    this.status = status;
    this.detail = detail;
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

export async function apiGet<T = Json>(path: string, signal?: AbortSignal): Promise<T> {
  return handle<T>(await fetch(path, { signal, cache: "no-store" }));
}

export async function apiSend<T = Json>(method: "POST" | "PUT", path: string, body: unknown): Promise<T> {
  return handle<T>(
    await fetch(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  );
}
