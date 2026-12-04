import sys, json
sys.path.insert(0, '/home/daniel/Documents/tiny-speak')
from pathlib import Path
from training.step2_eyes import train_eyes

if __name__ == "__main__":
    S = "/tmp/claude-1000/-home-daniel-Documents-phonological-awareness/06c0dcb9-6fc3-47bf-8ef1-f57970dd264a/scratchpad"
    lang = sys.argv[2]; out = Path(S) / f"dev_eyes_{lang}"; out.mkdir(exist_ok=True)
    r = train_eyes(lang, {"phoneme_judge": S + "/{lang}_phonemes_mswc_eq", "epochs": int(sys.argv[1]), "num_workers": 0}, out, 0, out / "history.jsonl")
    print(json.dumps({k: {kk: r[k][kk] for kk in ("letter_accuracy", "balanced_letter_accuracy", "worst_letters", "mse")} for k in ("val", "test")}, ensure_ascii=False))
