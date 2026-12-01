"""Baja el audio de MSWC de un idioma y guarda sólo los clips de las palabras del vocabulario.

MSWC (Multilingual Spoken Words Corpus, MLCommons, CC BY 4.0): palabras sueltas recortadas de
Common Voice, con un id de hablante anónimo. El audio viene en archivos de 60 000 clips en orden
alfabético (https://huggingface.co/datasets/MLCommons/ml_spoken_words, data/opus/<lang>/<split>/audio/),
y las palabras del vocabulario caen en todos: se baja cada archivo, se sacan nuestros clips y se
borra el archivo, así en disco nunca hay más de uno.

Cada clip: opus de 48 kHz y 1 s exacto, con relleno de silencio digital. Se guarda como wav de
16 kHz mono, recortado al tramo con señal más 20 ms de margen, en
data/audios/<lang>/mswc_words/<word_id>/mswc_<id>.wav, con index.tsv de utils/audio_store:
  voice_id    mswc:<16 primeros caracteres del hash del hablante>
  voice_role  train | val | test por hablante (hash con semilla): ningún hablante está en dos
  split       la partición del vocabulario de la palabra (train/val/test de F1)
  params      género declarado, partición original de MSWC, archivo de origen

Uso: .venv/bin/python scripts/fetch_mswc.py --lang es [--test-frac 0.15 --val-frac 0.10] [--keep-archives]
Requiere los metadatos en data/reference/mswc/<lang>/{train,dev,test}.csv (bajados aparte).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tarfile
import time
import unicodedata
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.audio_store import AudioStore, clear, new_run_id  # noqa: E402
from utils.provenance import git_info  # noqa: E402

HF = "https://huggingface.co/datasets/MLCommons/ml_spoken_words"
SR = 16000
MARGIN_S = 0.02
SILENCE = 1e-4  # amplitud bajo la cual una muestra es relleno digital


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s.strip().lower())


def speaker_role(speaker: str, seed: int, test_frac: float, val_frac: float) -> str:
    """Rol fijo por hablante, de un hash con semilla: el mismo hablante nunca cae en dos roles."""
    u = int(hashlib.sha256(f"{seed}|{speaker}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if u < test_frac else "val" if u < test_frac + val_frac else "train"


def trim(audio: np.ndarray, sr: int) -> np.ndarray:
    """Recorta el relleno de silencio digital del principio y del final, con 20 ms de margen."""
    idx = np.flatnonzero(np.abs(audio) > SILENCE)
    if idx.size == 0:
        return audio[:0]
    m = int(MARGIN_S * sr)
    return audio[max(0, idx[0] - m): idx[-1] + m + 1]


def archives(lang: str) -> list[tuple[str, str, int]]:
    """[(split, ruta en el repo, bytes)] de los archivos de audio del idioma, de la API de Hugging Face."""
    url = f"https://huggingface.co/api/datasets/MLCommons/ml_spoken_words/tree/main/data/opus/{lang}?recursive=true"
    with urllib.request.urlopen(url) as r:
        tree = json.load(r)
    out = [(x["path"].split("/")[3], x["path"], int(x.get("size") or 0)) for x in tree if x["path"].endswith(".tar.gz")]
    return sorted(out, key=lambda t: (t[0], int(Path(t[1]).name.split(".")[0])))


def download(url: str, dest: Path, size: int, tries: int = 6) -> None:
    """Baja a <dest>.part con curl (reintentos y reanudación) y lo renombra sólo si el tamaño es el
    esperado: un archivo cortado nunca queda con el nombre final."""
    import subprocess

    part = dest.with_suffix(dest.suffix + ".part")
    for _ in range(tries):
        subprocess.run(["curl", "-sSL", "--retry", "5", "--retry-all-errors", "-C", "-", "-o", str(part), url], check=False)
        if part.exists() and (not size or part.stat().st_size == size):
            part.replace(dest)
            return
        time.sleep(5)
    raise RuntimeError(f"no se pudo bajar {url} completo ({part.stat().st_size if part.exists() else 0} de {size} bytes)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, choices=["es", "fr", "en"])
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-archives", action="store_true", help="no borrar los .tar.gz después de procesarlos")
    ap.add_argument("--limit-archives", type=int, default=0, help="procesar sólo los primeros N (pruebas)")
    ap.add_argument("--resume", action="store_true",
                    help="seguir una corrida cortada: no borra mswc_words y saltea los archivos ya procesados (done.json)")
    args = ap.parse_args(argv)
    lang = args.lang
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    meta_dir = ROOT / "data" / "reference" / "mswc" / lang
    tmp_dir = meta_dir / "archives"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with (ROOT / "data" / "lexicon" / lang / "vocab.tsv").open(encoding="utf-8", newline="") as fh:
        vocab = {nfc(r["word"]): r for r in csv.DictReader(fh, delimiter="\t")}
    rows = {}
    for split in ("train", "dev", "test"):
        with (meta_dir / f"{split}.csv").open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["VALID"] == "True" and r["SPEAKER"] not in ("", "NA") and nfc(r["WORD"]) in vocab:
                    rows[r["LINK"].replace("/", "_")] = {**r, "mswc_split": split}
    print(f"[{lang}] {len(rows)} clips válidos de {len({nfc(r['WORD']) for r in rows.values()})} palabras del vocabulario",
          flush=True)

    run_id = new_run_id()
    done_path = meta_dir / "done.json"
    done = set(json.loads(done_path.read_text())) if (args.resume and done_path.exists()) else set()
    if not args.resume:
        clear(ROOT / "data" / "audios", lang, "mswc_words")
        done_path.unlink(missing_ok=True)
    store = AudioStore(ROOT / "data" / "audios", lang, "mswc_words", run_id)
    todo = archives(lang)
    if args.limit_archives:
        todo = todo[: args.limit_archives]
    stats = Counter()
    t0 = time.time()
    for k, (split, path, size) in enumerate(todo, 1):
        if path in done:
            continue
        local = tmp_dir / f"{split}_{Path(path).name}"
        if not local.exists() or (size and local.stat().st_size != size):
            download(f"{HF}/resolve/main/{path}", local, size)
        with tarfile.open(local) as tar:
            for m in tar:
                r = rows.get(m.name)
                if r is None or not m.isfile():
                    continue
                try:
                    audio, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32", always_2d=False)
                except Exception:  # noqa: BLE001
                    stats["no_decodifica"] += 1
                    continue
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                audio = trim(audio, sr)
                if len(audio) < 0.1 * sr:
                    stats["muy_corto"] += 1
                    continue
                audio = AF.resample(torch.from_numpy(np.ascontiguousarray(audio)), sr, SR).numpy()
                w = vocab[nfc(r["WORD"])]
                spk = r["SPEAKER"][:16]
                store.add(w["word_id"], "mswc_" + m.name.rsplit("_", 1)[-1].removesuffix(".opus"), audio, SR,
                          label=w["word"], voice="mswc", speaker=spk, voice_id=f"mswc:{spk}", split=w["split"],
                          voice_role=speaker_role(r["SPEAKER"], args.seed, args.test_frac, args.val_frac),
                          params={"gender": r["GENDER"], "mswc_split": r["mswc_split"], "archive": f"{split}/{Path(path).name}"})
                stats["guardados"] += 1
        if not args.keep_archives:
            local.unlink()
        store.save_index()
        done.add(path)
        done_path.write_text(json.dumps(sorted(done)))
        print(f"  {k}/{len(todo)} {split}/{Path(path).name}: {stats['guardados']} clips guardados "
              f"({time.time() - t0:.0f} s)", flush=True)

    idx = list(store.rows.values())
    roles = Counter(r["voice_role"] for r in idx)
    spk_roles = Counter(r["voice_role"] for r in {r["voice_id"]: r for r in idx}.values())
    g = git_info(ROOT)
    summary = {"lang": lang, "run_id": run_id, "clips": len(idx), "clips_por_rol": dict(roles),
               "hablantes_por_rol": dict(spk_roles), "palabras": len({r["unit_id"] for r in idx}),
               "descartes": {k: v for k, v in stats.items() if k != "guardados"}, "segundos": round(time.time() - t0)}
    store.write_provenance({"created": datetime.now().isoformat(timespec="seconds"), "commit": g["commit"],
                            "dirty": g["dirty"], "script": "scripts/fetch_mswc.py", "argv": sys.argv[1:],
                            "source": f"{HF} (CC BY 4.0), data/opus/{lang}", "archives": [p for _, p, _ in todo],
                            "seed": args.seed, "test_frac": args.test_frac, "val_frac": args.val_frac,
                            "sr": SR, "trim": f"relleno digital (|x| ≤ {SILENCE}) con {MARGIN_S * 1000:.0f} ms de margen",
                            "summary": summary})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
