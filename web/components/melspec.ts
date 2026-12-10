// Audio y espectrograma de mel en el navegador, con los mismos parámetros que el juez
// (models/tiny_ears.py: torchaudio MelSpectrogram, 16 kHz, n_fft 400, paso 160, 80 bandas,
// escala de mel HTK, ventana de Hann periódica, centrado con reflejo, log(x + 1e-9)).
// Lo usa la página de segmentación para dibujar cada muestra sin imágenes pregeneradas.

/** WAV PCM de 16 bits mono → muestras en [-1, 1] y su tasa. */
export function parseWav(buf: ArrayBuffer): { samples: Float32Array; sr: number } {
  const v = new DataView(buf);
  let p = 12;
  let sr = 16000;
  let bits = 16;
  let channels = 1;
  while (p + 8 <= v.byteLength) {
    const id = String.fromCharCode(v.getUint8(p), v.getUint8(p + 1), v.getUint8(p + 2), v.getUint8(p + 3));
    const size = v.getUint32(p + 4, true);
    if (id === "fmt ") {
      channels = v.getUint16(p + 10, true);
      sr = v.getUint32(p + 12, true);
      bits = v.getUint16(p + 22, true);
    } else if (id === "data") {
      if (bits !== 16) throw new Error(`WAV de ${bits} bits: se esperaba PCM de 16`);
      const n = Math.floor(size / 2 / channels);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = v.getInt16(p + 8 + i * 2 * channels, true) / 32768;
      return { samples: out, sr };
    }
    p += 8 + size + (size % 2);
  }
  throw new Error("WAV sin bloque de datos");
}

const hz2mel = (f: number) => 2595 * Math.log10(1 + f / 700);
const mel2hz = (m: number) => 700 * (10 ** (m / 2595) - 1);

let cache: { key: string; fb: Float32Array[]; win: Float32Array; cos: Float32Array; sin: Float32Array } | null = null;

function setup(sr: number, nFft: number, nMels: number) {
  const key = `${sr}/${nFft}/${nMels}`;
  if (cache?.key === key) return cache;
  const nBins = nFft / 2 + 1;
  const win = new Float32Array(nFft).map((_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nFft));
  const cos = new Float32Array(nFft * nBins);
  const sin = new Float32Array(nFft * nBins);
  for (let k = 0; k < nBins; k++)
    for (let n = 0; n < nFft; n++) {
      cos[k * nFft + n] = Math.cos((2 * Math.PI * k * n) / nFft);
      sin[k * nFft + n] = Math.sin((2 * Math.PI * k * n) / nFft);
    }
  const mMax = hz2mel(sr / 2);
  const pts = Array.from({ length: nMels + 2 }, (_, i) => mel2hz((mMax * i) / (nMels + 1)));
  const freqs = Array.from({ length: nBins }, (_, k) => (k * sr) / nFft);
  const fb = Array.from({ length: nMels }, (_, m) => {
    const f = new Float32Array(nBins);
    for (let k = 0; k < nBins; k++) {
      const up = (freqs[k] - pts[m]) / (pts[m + 1] - pts[m]);
      const down = (pts[m + 2] - freqs[k]) / (pts[m + 2] - pts[m + 1]);
      f[k] = Math.max(0, Math.min(up, down));
    }
    return f;
  });
  cache = { key, fb, win, cos, sin };
  return cache;
}

/** Log-mel (bandas × cuadros), como lo ve el juez. */
export function logMel(x: Float32Array, sr: number, nFft = 400, hop = 160, nMels = 80): Float32Array[] {
  const { fb, win, cos, sin } = setup(sr, nFft, nMels);
  const pad = nFft / 2;
  const at = (i: number) => {
    // relleno por reflejo, como center=True de torchaudio
    if (i < 0) i = -i;
    if (i >= x.length) i = 2 * (x.length - 1) - i;
    return x[Math.max(0, Math.min(x.length - 1, i))];
  };
  const nFrames = Math.floor(x.length / hop) + 1;
  const nBins = nFft / 2 + 1;
  const out = Array.from({ length: nMels }, () => new Float32Array(nFrames));
  const frame = new Float32Array(nFft);
  const pow = new Float32Array(nBins);
  for (let t = 0; t < nFrames; t++) {
    const start = t * hop - pad;
    for (let n = 0; n < nFft; n++) frame[n] = at(start + n) * win[n];
    for (let k = 0; k < nBins; k++) {
      let re = 0;
      let im = 0;
      const o = k * nFft;
      for (let n = 0; n < nFft; n++) {
        re += frame[n] * cos[o + n];
        im -= frame[n] * sin[o + n];
      }
      pow[k] = re * re + im * im;
    }
    for (let m = 0; m < nMels; m++) {
      let s = 0;
      const f = fb[m];
      for (let k = 0; k < nBins; k++) s += f[k] * pow[k];
      out[m][t] = Math.log(s + 1e-9);
    }
  }
  return out;
}

/** Escala de color de las figuras del paper (utils/figstyle.py: espectrogramas). */
const STOPS = ["#14112b", "#2b2470", "#4a5bc4", "#1f8a70", "#c9d86b", "#fff6dc"].map((h) => [
  parseInt(h.slice(1, 3), 16),
  parseInt(h.slice(3, 5), 16),
  parseInt(h.slice(5, 7), 16),
]);

function color(v: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, v)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(x));
  const f = x - i;
  const a = STOPS[i];
  const b = STOPS[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/** Dibuja el log-mel en un canvas (bajos abajo), normalizado entre los percentiles 2 y 99,5. */
export function drawMel(canvas: HTMLCanvasElement, M: Float32Array[]) {
  const nMels = M.length;
  const nT = M[0].length;
  canvas.width = nT;
  canvas.height = nMels;
  const all = Float32Array.from(M.flatMap((r) => Array.from(r))).sort();
  const lo = all[Math.floor(all.length * 0.02)];
  const hi = all[Math.floor(all.length * 0.995)];
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(nT, nMels);
  for (let m = 0; m < nMels; m++)
    for (let t = 0; t < nT; t++) {
      const [r, g, b] = color((M[m][t] - lo) / (hi - lo));
      const p = ((nMels - 1 - m) * nT + t) * 4;
      img.data[p] = r;
      img.data[p + 1] = g;
      img.data[p + 2] = b;
      img.data[p + 3] = 255;
    }
  ctx.putImageData(img, 0, 0);
}

let ctxAudio: AudioContext | null = null;
let current: AudioBufferSourceNode | null = null;
let generation = 0;

/** Número de la última reproducción iniciada: una secuencia (fonema por fonema) se corta si cambió. */
export const currentGeneration = () => generation;

/** Reproduce [desde, hasta] ms de una señal (detiene lo que estuviera sonando). `onTick` recibe la
 *  posición en ms mientras suena (para dibujar el cursor) y `null` al terminar. Devuelve, al
 *  terminar, el número de esta reproducción. */
export function playRange(x: Float32Array, sr: number, fromMs = 0, toMs?: number, onTick?: (ms: number | null) => void) {
  ctxAudio ??= new AudioContext();
  if (ctxAudio.state === "suspended") void ctxAudio.resume();
  current?.stop();
  const g = ++generation;
  const a = Math.max(0, Math.round((fromMs / 1000) * sr));
  const b = Math.min(x.length, Math.round(((toMs ?? (x.length / sr) * 1000) / 1000) * sr));
  const seg = x.slice(a, b);
  const buf = ctxAudio.createBuffer(1, Math.max(1, seg.length), sr);
  buf.copyToChannel(seg, 0);
  const src = ctxAudio.createBufferSource();
  src.buffer = buf;
  src.connect(ctxAudio.destination);
  const ctx = ctxAudio;
  const t0 = ctx.currentTime;
  src.start(t0);
  current = src;
  let raf = 0;
  if (onTick) {
    const startMs = (a / sr) * 1000;
    const endMs = (b / sr) * 1000;
    const step = () => {
      onTick(Math.min(endMs, startMs + (ctx.currentTime - t0) * 1000));
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
  }
  return new Promise<number>((ok) => (src.onended = () => {
    cancelAnimationFrame(raf);
    onTick?.(null);
    ok(g);
  }));
}

export const sleep = (ms: number) => new Promise<void>((ok) => setTimeout(ok, ms));

/** El tramo que recibe el juez para un fonema: núcleo ± 20 ms (training/piper_dataset.slice_cut).
 *  Si queda por debajo de 60 ms el juez lo completa con ceros, que no suenan: no hace falta acá. */
export function cutRange(startMs: number, endMs: number, totalMs: number, marginMs = 20): [number, number] {
  return [Math.max(0, startMs - marginMs), Math.min(totalMs, endMs + marginMs)];
}
