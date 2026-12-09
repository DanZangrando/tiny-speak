"""Publica las muestras de datos para el visor: audios, espectrogramas, imágenes de letras y entradas
del diccionario, para escucharlas y mirarlas en cualquier computadora sin data/ (sin los ~23 GB de
audio, sin GPU, sin la API).

No son resultados de una corrida: son una selección fija de los datos de entrada (los mismos para
todas las corridas). Por eso van aparte del paquete de cada corrida, en una sola carpeta:

  web/public/muestras/
    api/<clave>.json      respuesta JSON de /api/<clave> (misma clave que el paquete: api/package_key.py)
    medios/<clave>.wav    audio de /api/<clave>, el WAV original sin recodificar
    medios/<clave>.png    imagen de /api/<clave> (espectrograma, letra, figura del piloto)
    indice.json           qué entradas del diccionario y qué palabras del piloto tienen audio (lo lee la web)
    manifest.json         criterio, commit, huella de los índices de audio y de cada archivo

La web en modo «resultados» la lee de /muestras/ (next dev sirve public/; ver_resultados.py la sirve
desde acá mismo, sin copiarla al visor). Se regenera con:

  .venv/bin/python scripts/publish_samples.py

Qué se elige (la web pide exactamente estas consultas en modo resultados: web/components/samples.ts):
- Diccionario: la primera página de cada lista y sus primeras entradas (DICT_ENTRIES), con
  VARIATIONS variaciones de cada voz; los cortes de fonema y el espectrograma con cortes sólo de la
  muestra que la página abre primero. Las respuestas de /api/lexicon/<lang>/entry se recortan a esas
  muestras (el recorte queda anotado en la respuesta: "recorte_visor").
- Audio: el resumen y la primera vista (una muestra por unidad, BROWSE_LIMIT) de cada tipo.
- Fonemas: hasta PHONEME_PER_VOICE cortes por voz de cada fonema del inventario.
- Letras: hasta LETTERS_PER_SPLIT imágenes de cada letra en train, val y test.
- Piloto de Piper: la figura de espectrogramas y los audios de PILOT_WORDS palabras por idioma.

No importa torch ni hace falta la API levantada (usa TestClient).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Las mismas cantidades que pide la web en modo resultados (web/components/samples.ts)
DICT_PAGE = 50                                   # web/app/datos/diccionario: PAGE
DICT_ENTRIES = {"words": 10, "pseudowords": 5, "pool": 3}
VARIATIONS = 2                                   # variaciones por voz en cada entrada
BROWSE_LIMIT = 12                                # components/AudioBrowser.tsx (per_unit 1)
PHONEME_PER_VOICE = 2
LETTERS_PER_SPLIT = 8
LETTER_SPLITS = ("train", "val", "test")
PILOT_WORDS = 2
MAX_NAME = 240                                   # bytes de un nombre de archivo (macOS y Linux: 255)

OUT = ROOT / "web" / "public" / "muestras"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def qs(**params) -> str:
    p = {k: v for k, v in params.items() if v is not None and v != ""}
    return ("?" + urlencode(p)) if p else ""


class Collector:
    """Hace las consultas GET con TestClient y guarda cada respuesta con su clave del paquete."""

    def __init__(self, out: Path):
        from fastapi.testclient import TestClient

        from api.main import app

        self.client = TestClient(app)
        self.out = out
        (out / "api").mkdir(parents=True)
        (out / "medios").mkdir(parents=True)
        self.done: dict[str, str] = {}
        self.missing: list[dict] = []

    def _name(self, key: str, ext: str) -> str:
        from api.package_key import package_file

        name = package_file(key)[: -len(".json")] + ext
        if len(name.encode()) > MAX_NAME:
            raise SystemExit(f"Nombre de archivo demasiado largo para {key}")
        return name

    def _get(self, path: str):
        from api.package_key import package_key

        key = package_key(path)
        return key, self.client.get("/api/" + key)

    def json(self, path: str, trim=None):
        """Respuesta JSON; `trim(data)` la recorta antes de guardarla (y es lo que se devuelve)."""
        key, r = self._get(path)
        if r.status_code != 200 or "json" not in r.headers.get("content-type", ""):
            self.missing.append({"key": key, "status": r.status_code})
            return None
        data = trim(r.json()) if trim else r.json()
        name = "api/" + self._name(key, ".json")
        (self.out / name).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
        self.done[key] = name
        return data

    def media(self, path: str) -> None:
        key, r = self._get(path)
        if key in self.done:
            return
        ctype = r.headers.get("content-type", "")
        ext = ".wav" if "audio" in ctype else ".png" if "image/png" in ctype else None
        if r.status_code != 200 or not ext:
            self.missing.append({"key": key, "status": r.status_code})
            return
        name = "medios/" + self._name(key, ext)
        (self.out / name).write_bytes(r.content)
        self.done[key] = name


def piper(c: Collector, s: dict, preview: bool = False, marks: bool = False) -> None:
    c.media(f"/api/audio/piper{qs(lang=s['lang'], kind=s['kind'], file=s['file'])}")
    if preview:
        c.media(f"/api/audio/piper/preview{qs(lang=s['lang'], kind=s['kind'], file=s['file'], view='mel', marks='true' if marks else None)}")


def trim_entry(e: dict) -> dict:
    """VARIATIONS muestras por voz; los cortes, sólo de la muestra que la página abre primero
    (el mismo orden que web/app/datos/diccionario: rol de la voz y después voice_id)."""
    roles = {v["voice_id"]: v.get("role") or "" for v in e.get("voices", [])}
    groups = sorted(e.get("samples", []), key=lambda g: (roles.get(g["voice_id"], ""), g["voice_id"]))
    total = sum(len(g.get("samples", [])) for g in groups)
    groups = [{**g, "samples": g.get("samples", [])[:VARIATIONS]} for g in groups]
    first = next((g["samples"][0] for g in groups if g["samples"]), None)
    src = first["file"].removesuffix(".wav") if first else None
    cuts = {src: e["cuts"][src]} if src and src in (e.get("cuts") or {}) else {}
    kept = sum(len(g["samples"]) for g in groups)
    return {**e, "samples": groups, "cuts": cuts,
            "recorte_visor": {"muestras": kept, "de": total, "variaciones_por_voz": VARIATIONS,
                              "cortes": "sólo de la primera muestra"}}


def dictionary(c: Collector, lang: str) -> dict:
    picked = {}
    for kind, n in DICT_ENTRIES.items():
        page = c.json(f"/api/lexicon/{lang}{qs(kind=kind, limit=DICT_PAGE, offset=0)}") or {}
        ids = [r["id"] for r in page.get("rows", [])[:n]]
        for uid in ids:
            e = c.json(f"/api/lexicon/{lang}/entry/{uid}{qs(kind=kind)}", trim=trim_entry) or {}
            for gi, g in enumerate(e.get("samples", [])):
                for i, s in enumerate(g["samples"]):
                    first = gi == 0 and i == 0
                    own = [x for x in e["cuts"].get(s["file"].removesuffix(".wav"), []) if x.get("label") != "sil"]
                    piper(c, s, preview=first, marks=bool(own))
            for lst in e.get("cuts", {}).values():
                for cut in lst:
                    if cut.get("label") != "sil":
                        piper(c, cut)
        picked[kind] = ids
    return picked


def audio(c: Collector, lang: str, kinds: list[str]) -> None:
    for kind in kinds:
        summ = c.json(f"/api/audio/summary{qs(lang=lang, kind=kind)}") or {}
        if not summ.get("exists"):
            continue
        b = c.json(f"/api/audio/browse{qs(lang=lang, kind=kind, per_unit=1, limit=BROWSE_LIMIT)}") or {}
        for s in b.get("samples", []):
            c.media(f"/api/audio/sample{qs(lang=lang, kind=kind, sample_id=s['sample_id'])}")


def phonemes(c: Collector, lang: str) -> None:
    inv = c.json(f"/api/phonemes/{lang}") or {}
    for ph in inv.get("phonemes", []):
        d = c.json(f"/api/phonemes/{lang}/samples{qs(label=ph['ipa'], per_voice=PHONEME_PER_VOICE)}") or {}
        for g in d.get("by_voice", []):
            for s in g.get("samples", []):
                piper(c, s)


def letters(c: Collector, lang: str) -> None:
    info = c.json(f"/api/letters{qs(lang=lang)}") or {}
    for row in info.get("letters", []):
        for split in LETTER_SPLITS:
            d = c.json(f"/api/letters/samples{qs(lang=lang, letter=row['letter'], split=split, limit=LETTERS_PER_SPLIT)}") or {}
            for x in d.get("samples", []):
                c.media(f"/api/letters/image{qs(file=x['file'])}")


def pilot(c: Collector) -> list[str]:
    """La figura y los audios de las primeras PILOT_WORDS palabras de cada idioma."""
    d = c.json("/api/data/pilot") or {}
    seen: dict[str, int] = {}
    words = []
    for w in d.get("words", []):
        seen[w["lang"]] = seen.get(w["lang"], 0) + 1
        if seen[w["lang"]] > PILOT_WORDS:
            continue
        words.append(f"{w['lang']}:{w['word']}")
        for f in w.get("files", []):
            c.media(f"/api/data/pilot/file{qs(name=f['name'])}")
    if d.get("spectrograms"):
        c.media(f"/api/data/pilot/file{qs(name='spectrograms.png')}")
    return words


def audio_index_hashes() -> dict:
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / "data" / "audios").glob("*/*/index.tsv"))}


def publish(out: Path) -> dict:
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    c = Collector(tmp)
    meta = c.json("/api/meta") or {}
    langs = [l["code"] for l in meta.get("languages", [])]
    kinds = [k["kind"] for k in meta.get("audio_kinds", [])]
    picked = {}
    for lang in langs:
        picked[lang] = dictionary(c, lang)
        audio(c, lang, kinds)
        phonemes(c, lang)
        letters(c, lang)
        print(f"  {lang}: listo", flush=True)
    pilot_words = pilot(c)
    criterio = {"dict_page": DICT_PAGE, "dict_entries": DICT_ENTRIES, "variations": VARIATIONS,
                "browse_limit": BROWSE_LIMIT, "phoneme_per_voice": PHONEME_PER_VOICE,
                "letters_per_split": LETTERS_PER_SPLIT, "pilot_words": PILOT_WORDS}
    indice = {"criterio": criterio, "diccionario": picked, "piloto": pilot_words}
    (tmp / "indice.json").write_text(json.dumps(indice, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    files = {str(p.relative_to(tmp)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
             for p in sorted(tmp.rglob("*")) if p.is_file()}
    manifest = {
        "que_es": "Muestras de los datos de entrada para escuchar y mirar en el visor; no son resultados de una corrida.",
        "fecha": datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": git_commit(),
        "criterio": criterio,
        "indices_de_audio": audio_index_hashes(),
        "faltan": c.missing,
        "resumen": {"archivos": len(files), "bytes": sum(f["bytes"] for f in files.values()),
                    "audios": sum(1 for k in files if k.endswith(".wav")),
                    "imagenes": sum(1 for k in files if k.endswith(".png"))},
        "archivos": files,
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return manifest


def main() -> None:
    if len(sys.argv) > 1:
        raise SystemExit(__doc__)
    m = publish(OUT)
    r = m["resumen"]
    print(f"Muestras: {r['audios']} audios, {r['imagenes']} imágenes, {r['archivos']} archivos, "
          f"{r['bytes'] / 1e6:.1f} MB en {OUT.relative_to(ROOT)}; faltan {len(m['faltan'])} consultas")
    for x in m["faltan"][:10]:
        print(f"  falta {x['key']} ({x['status']})")


if __name__ == "__main__":
    main()
