import sys, json
sys.path.insert(0, '/home/daniel/Documents/tiny-speak')
from pathlib import Path
from training.step3_reader import train_reader

S = "/tmp/claude-1000/-home-daniel-Documents-phonological-awareness/06c0dcb9-6fc3-47bf-8ef1-f57970dd264a/scratchpad"
if __name__ == "__main__":
    name, epochs = sys.argv[1], int(sys.argv[2]); lang = sys.argv[3] if len(sys.argv) > 3 else "es"
    cfg = json.load(open(f"/home/daniel/Documents/tiny-speak/configs/reader/{name}.json"))
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg.update(phoneme_judge=S + "/{lang}_phonemes_mswc_eq", word_judge=S + ("/{lang}_words_mswc_eq_hfc" if lang == "en" else "/{lang}_words_mswc_eq"), eyes=S + "/dev_eyes_{lang}", epochs=epochs)
    out = Path(S) / f"dev_reader_{lang}_{name}"; out.mkdir(exist_ok=True)
    r = train_reader(lang, cfg, out, 0, out / "history.jsonl")
    print("DONE", lang, name, json.dumps({s: {k: round(v, 4) for k, v in r[s].items() if k != "per_word"} for s in ("val", "test")}), "best_epoch", r["best_epoch"], flush=True)
