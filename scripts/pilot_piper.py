"""Piloto de Piper: ¿sirven sus alineaciones por fonema para cortar fonemas de las palabras?

Sintetiza 20 palabras por idioma con 2 voces, agrupa la alineación de Piper (un símbolo IPA
por punto de código) en los fonemas de espeak-ng, y compara cada segmento con una referencia
de límites exactos: los eventos de fonema de espeak-ng sobre su propio audio. Los dos audios
son distintos, así que no se comparan instantes: se compara si cada clase de fonema tiene la
firma acústica esperada (fricativas sordas con muchos cruces por cero, vocales con energía,
oclusivas cortas y débiles) en los segmentos de cada fuente.

Uso: .venv/bin/python scripts/pilot_piper.py OUT_DIR
Requiere las voces en data/voices/ (python -m piper.download_voices --download-dir data/voices ...).
"""
import ctypes as C
import json
import sys
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice, SynthesisConfig

ROOT = Path(__file__).resolve().parents[1]
VOICES = ROOT / "data" / "voices"

WORDS = {
    "es": ["perro", "pero", "chancho", "queso", "gente", "guerra", "pingüino", "calle", "lluvia", "cielo",
           "zapato", "jamón", "hijo", "taxi", "fresa", "mano", "niño", "rosa", "agua", "dedo"],
    "fr": ["oiseau", "chapeau", "fromage", "grenouille", "chien", "femme", "temps", "fils", "ville", "fille",
           "soleil", "maison", "jaune", "gâteau", "pain", "vache", "seize", "zéro", "tasse", "monde"],
    "en": ["through", "cat", "knight", "water", "one", "great", "thought", "ship", "measure", "judge",
           "chair", "laugh", "island", "fish", "zoo", "moon", "sing", "bread", "colonel", "yacht"],
}
# (modelo, speaker_id) — dos voces por idioma
PIPER_VOICES = {
    "es": [("es_AR-daniela-high", None), ("es_MX-claude-high", None)],
    "fr": [("fr_FR-upmc-medium", 0), ("fr_FR-upmc-medium", 1)],
    "en": [("en_US-libritts_r-medium", 0), ("en_US-libritts_r-medium", 1)],
}
ESPEAK_VOICE = {"es": "es-419", "fr": "fr", "en": "en-us"}
# Prueba de entrada IPA cruda: la "ll" normalizada de j j a ʝ
RAW_IPA = {"es": [("calle", "kˈaʝe"), ("pollo", "pˈoʝo")]}

VOWELS = set("aeiouɛɔəɪʊʌæɑɒøœyɐɚɜɘɨɯɤ")
CLASSES = {
    "fricativa_sorda": set("fsʃθxhχç"),
    "fricativa_sonora": set("zʒvðʁʝɣβ"),
    "oclusiva": set("ptkbdgɡ"),
    "nasal": set("mnɲŋ"),
    "liquida": set("lrɾɹʎʁj w"),
}


def phone_class(ph):
    base = ph.replace("ˈ", "").replace("ˌ", "").replace("ː", "")
    if not base:
        return None
    if base[0] in VOWELS:
        return "vocal"
    if base in ("tʃ", "dʒ", "ts", "dz"):
        return "africada"
    for name, chars in CLASSES.items():
        if base[0] in chars and len(base) <= 2:
            return name
    return "otra"


# ---------- espeak-ng por ctypes (referencia con límites exactos) ----------
lib = C.CDLL("libespeak-ng.so.1")


class _ID(C.Union):
    _fields_ = [("number", C.c_int), ("name", C.c_char_p), ("string", C.c_char * 8)]


class _EV(C.Structure):
    _fields_ = [("type", C.c_int), ("uid", C.c_uint), ("text_position", C.c_int), ("length", C.c_int),
                ("audio_position", C.c_int), ("sample", C.c_int), ("user_data", C.c_void_p), ("id", _ID)]


_CB = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.POINTER(_EV))
_buf, _evs = [], []


def _cb(wav, n, ev):
    if wav and n > 0:
        _buf.append(np.ctypeslib.as_array(wav, (n,)).copy())
    i = 0
    while ev[i].type != 0:
        if ev[i].type == 7:  # espeakEVENT_PHONEME
            _evs.append((ev[i].id.string.decode("utf8", "replace"), ev[i].audio_position))
        i += 1
    return 0


ESPEAK_SR = lib.espeak_Initialize(2, 0, None, 1 | 2)  # retrieval, eventos de fonema en IPA
_cb_ref = _CB(_cb)
lib.espeak_SetSynthCallback(_cb_ref)
lib.espeak_TextToPhonemes.restype = C.c_char_p


def espeak_phonemes(word, lang):
    """Fonemas de espeak-ng separados (con acento pegado a la vocal)."""
    lib.espeak_SetVoiceByName(ESPEAK_VOICE[lang].encode())
    p = C.c_char_p(word.encode())
    out = lib.espeak_TextToPhonemes(C.byref(p), 1, 2 | (ord("_") << 8)).decode()
    return [ph for ph in out.strip().replace(" ", "_").split("_") if ph]


def espeak_synth(word, lang):
    lib.espeak_SetVoiceByName(ESPEAK_VOICE[lang].encode())
    _buf.clear(), _evs.clear()
    b = word.encode()
    lib.espeak_Synth(b, len(b) + 1, 0, 1, 0, 1, None, None)
    lib.espeak_Synchronize()
    audio = np.concatenate(_buf).astype(np.float32) / 32768
    evs = [(name, ms) for name, ms in _evs if name.strip()]
    end_ms = len(audio) / ESPEAK_SR * 1000
    segs = [(name, ms, nxt) for (name, ms), nxt in zip(evs, [e[1] for e in evs[1:]] + [end_ms])]
    return audio, ESPEAK_SR, segs


# ---------- Piper ----------
def group_alignment(alignments, phonemes):
    """Agrupa la alineación por punto de código de Piper en los fonemas de espeak.

    Devuelve [(fonema, inicio_muestra, fin_muestra)] o None si las cadenas no coinciden.
    """
    symbols = [(a.phoneme, a.num_samples) for a in alignments]
    pos = 0
    # Saltear marcadores de inicio y espacios
    while pos < len(symbols) and symbols[pos][0] in ("^", " "):
        pos += 1
    start = sum(n for _, n in symbols[:pos])
    out = []
    for ph in phonemes:
        acc, n_acc = "", 0
        while pos < len(symbols) and acc != ph:
            sym, n = symbols[pos]
            if sym in ("^", "$", " ", "_"):
                pos += 1
                start += n
                continue
            acc += sym
            n_acc += n
            pos += 1
            if not ph.startswith(acc):
                return None
        if acc != ph:
            return None
        out.append((ph, start, start + n_acc))
        start += n_acc
    return out


def seg_stats(audio, sr, s, t):
    seg = audio[int(s):int(t)]
    if len(seg) < 20:
        return None
    rms = 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9)
    zcr = (np.abs(np.diff(np.sign(seg))) > 0).mean() * sr
    return {"dur_ms": len(seg) / sr * 1000, "rms_db": float(rms), "zcr": float(zcr)}


def save_wav(path, audio, sr):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def piper_synth(voice, text, speaker_id):
    cfg = SynthesisConfig(speaker_id=speaker_id)
    chunks = list(voice.synthesize(text, cfg, include_alignments=True))
    audio = np.concatenate([c.audio_float_array for c in chunks])
    aligns = [a for c in chunks for a in (c.phoneme_alignments or [])]
    return audio, voice.config.sample_rate, aligns, [c.phonemes for c in chunks]


def main(out_dir):
    out = Path(out_dir)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    rows, issues = [], []
    loaded = {}
    for lang, words in WORDS.items():
        for word in words:
            phonemes = espeak_phonemes(word, lang)
            audio, sr, segs = espeak_synth(word, lang)
            save_wav(out / "wav" / f"{lang}_{word}_espeak.wav", audio, sr)
            if [n for n, _, _ in segs] != phonemes:
                issues.append({"lang": lang, "word": word, "source": "espeak", "issue": "eventos != fonemas",
                               "events": [n for n, _, _ in segs], "phonemes": phonemes})
            for name, s, t in segs:
                st = seg_stats(audio, sr, s * sr / 1000, t * sr / 1000)
                if st:
                    rows.append({"lang": lang, "word": word, "source": "espeak", "voice": "espeak",
                                 "phoneme": name, "class": phone_class(name), "start_ms": s, **st})
            for model, spk in PIPER_VOICES[lang]:
                if model not in loaded:
                    loaded[model] = PiperVoice.load(VOICES / f"{model}.onnx", include_alignments=True)
                voice = loaded[model]
                vname = model + (f"#{spk}" if spk is not None else "")
                p_audio, p_sr, aligns, p_ph = piper_synth(voice, word, spk)
                save_wav(out / "wav" / f"{lang}_{word}_{vname.replace('#', '_s')}.wav", p_audio, p_sr)
                if not aligns:
                    issues.append({"lang": lang, "word": word, "source": vname, "issue": "sin alineación"})
                    continue
                total = sum(a.num_samples for a in aligns)
                grouped = group_alignment(aligns, phonemes)
                if grouped is None:
                    issues.append({"lang": lang, "word": word, "source": vname, "issue": "fonemas de Piper != espeak",
                                   "piper": "".join(sum(p_ph, [])), "espeak": "".join(phonemes)})
                    continue
                for name, s, t in grouped:
                    st = seg_stats(p_audio, p_sr, s, t)
                    if st:
                        rows.append({"lang": lang, "word": word, "source": "piper", "voice": vname,
                                     "phoneme": name, "class": phone_class(name),
                                     "start_ms": s / p_sr * 1000, **st})
                rows.append({"lang": lang, "word": word, "source": "piper_total", "voice": vname,
                             "phoneme": None, "class": None, "dur_ms": len(p_audio) / p_sr * 1000,
                             "aligned_ms": total / p_sr * 1000, "rms_db": None, "zcr": None})

    # Entrada IPA cruda (normalización de la "ll")
    raw = []
    for lang, items in RAW_IPA.items():
        for word, ipa in items:
            for model, spk in PIPER_VOICES[lang]:
                voice = loaded[model]
                vname = model + (f"#{spk}" if spk is not None else "")
                p_audio, p_sr, aligns, p_ph = piper_synth(voice, f"[[{ipa}]]", spk)
                save_wav(out / "wav" / f"{lang}_{word}_raw_{vname.replace('#', '_s')}.wav", p_audio, p_sr)
                raw.append({"word": word, "ipa": ipa, "voice": vname,
                            "piper_phonemes": "".join(sum(p_ph, [])),
                            "alignments": [(a.phoneme, int(a.num_samples)) for a in aligns]})

    (out / "segments.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    (out / "issues.json").write_text(json.dumps(issues, ensure_ascii=False, indent=1))
    (out / "raw_ipa.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1))
    print(f"{len(rows)} segmentos, {len(issues)} problemas -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
