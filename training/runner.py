import pytorch_lightning as pl
from pathlib import Path
import torch
import pandas as pd
from datetime import datetime
import time
import json
from typing import Dict, Any, List, Optional, Tuple

from training.audio_dataset import build_audio_dataloaders
from training.visual_dataset import build_visual_dataloaders
from training.audio_module import TinyEarsLightning
from training.visual_module import TinyEyesLightning
from training.reader_module import TinyReaderLightning
from training.callbacks import TrainingHistoryCallback, RealTimePlotCallback, ReaderPredictionCallback, JsonlHistoryCallback
from training.judge_gate import require_judge
from utils.checkpoints import save_model_metadata
from utils.graphemes import get_language_letters, get_phoneme_inventory


# ---------------------------------------------------------------------------
# Adaptador para correr fuera de Streamlit (API / worker)
# ---------------------------------------------------------------------------
# Cada función de entrenamiento acepta, además de lo que ya recibía:
#   output_dir : carpeta de la corrida (runs/<id>/). Si se da, el checkpoint,
#                los logs de Lightning y eval_results.pkl van ahí, y no a
#                data/checkpoints/ (la corrida oficial no se pisa).
#   seed       : semilla de entrenamiento; si se da, pl.seed_everything(seed).
#                La semilla de la partición sigue fija en 42 (decisión abierta).
#   history_path : JSONL con una línea por época (reemplaza RealTimePlotCallback).
# progress_callback(fraccion_0_a_1, mensaje) se llama al empezar y por época.


def _setup_run(seed: Optional[int]) -> None:
    if seed is not None:
        pl.seed_everything(int(seed), workers=True)
    torch.set_float32_matmul_precision("high")  # TF32 en Ampere (RTX 3080): misma exactitud práctica, más rápido


PROVENANCE_PACKAGES = ("torch", "torchaudio", "torchvision", "pytorch-lightning", "torchmetrics", "transformers",
                       "numpy", "librosa", "soundfile", "piper-tts")


def run_provenance(output_dir=None) -> Dict[str, Any]:
    """Commit, estado del árbol, versiones y GPU, tomado al EMPEZAR la corrida. Si el árbol tiene
    cambios y hay ``output_dir``, guarda el diff completo en ``output_dir/git_diff.patch``."""
    import platform
    import subprocess

    from utils.provenance import git_info, package_versions

    g = git_info()
    out = {"commit": g["commit"], "dirty": g["dirty"], "status": g.get("status", []),
           "packages": package_versions(PROVENANCE_PACKAGES), "python": platform.python_version(),
           "host": platform.node(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "started": datetime.now().isoformat(timespec="seconds")}
    # Dentro de una corrida del experimento: su ID y el commit del inicio (contra el que se mide «dirty»)
    for k in ("experiment", "experiment_commit", "dirty_scope"):
        if g.get(k):
            out[k] = g[k]
    if g["dirty"] and output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        diff = subprocess.run(["git", "diff", "HEAD"], capture_output=True, text=True).stdout
        (Path(output_dir) / "git_diff.patch").write_text(diff)
        out["diff_file"] = "git_diff.patch"
    return out


def _ckpt_dir(output_dir, default: str) -> str:
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        return str(output_dir)
    return default


def _logs_dir(output_dir, default: str) -> str:
    return str(Path(output_dir) / "lightning_logs") if output_dir is not None else default


def _run_callbacks(epochs, progress_callback, history_path) -> list:
    if history_path is None and progress_callback is None:
        return []
    return [JsonlHistoryCallback(history_path, max_epochs=epochs, progress_callback=progress_callback)]


def _split_ratios(config: Dict[str, Any], master_conf: Dict[str, Any]):
    return config.get("split_ratios") or master_conf.get("experiment_config", {}).get("split_ratios")


def _hparams(config: Dict[str, Any], master_conf: Dict[str, Any], arch_type: str) -> Dict[str, Any]:
    hparams = dict(master_conf.get("architectures", {}).get(arch_type, {}))
    hparams.update(config.get("architecture") or {})
    return hparams


def train_listener(
    language: str, 
    config: Dict[str, Any], 
    progress_callback=None,
    plot_placeholders=None,
    output_dir=None,
    seed: Optional[int] = None,
    history_path=None,
) -> Tuple[str, List[Dict]]:
    """
    Entrena un TinyEars (Listener) para un idioma específico.
    Retorna: (path_checkpoint, historial_metricas)
    """
    epochs = config.get('epochs', 10)
    lr = config.get('lr', 1e-3)
    batch_size = config.get('batch_size', 32)
    use_phonemes = config.get('use_phonemes', False)
    _setup_run(seed)
    
    # 1. Cargar configuración maestra para ratios
    from training.config import load_master_dataset_config
    master_conf = load_master_dataset_config()
    split_ratios = _split_ratios(config, master_conf)
    
    # 1.2 Forzar inventario si es fonemas
    forced_classes = None
    if use_phonemes:
        forced_classes = get_phoneme_inventory(language)
        if not forced_classes:
            msg = f"No se encontró inventario fonético para {language}. Se usará el automático."
            print(f"⚠️ {msg}")
            if progress_callback:
                progress_callback(0, msg)

    # 1.3 Data
    train_ds, val_ds, test_ds, loaders = build_audio_dataloaders(
        batch_size=batch_size, 
        num_workers=0, 
        seed=42,
        split_ratios=split_ratios,
        target_language=language,
        use_phonemes=use_phonemes,
        class_names=forced_classes
    )
    words = train_ds.class_names
    
    if not words:
        msg = f"No hay {'fonemas' if use_phonemes else 'palabras'} para el idioma {language}"
        raise ValueError(msg)

    # Inyectar hparams definidos en experiment_config
    from training.config import load_master_dataset_config
    master_conf = load_master_dataset_config()
    arch_type = "tiny_ears_phonemes" if use_phonemes else "tiny_ears_words"
    hparams = _hparams(config, master_conf, arch_type)

    # Combinamos con config de entrenamiento (lr, etc) de modo que se guarden en metadata
    config.update(hparams)

    # 2. Model
    model = TinyEarsLightning(
        class_names=words,
        learning_rate=lr,
        **hparams
    )
    
    # 3. Trainer
    history_cb = TrainingHistoryCallback()
    callbacks = [history_cb] + _run_callbacks(epochs, progress_callback, history_path)
    
    if plot_placeholders:
        callbacks.append(RealTimePlotCallback(*plot_placeholders, max_epochs=epochs))

    # Callbacks (eliminado EarlyStopping para forzar completitud de épocas)

    # Subdirectorio diferente para fonemas si se desea, o mismo con prefijo
    sub_dir = "tiny_ears_phonemes" if use_phonemes else "tiny_ears_words"
    
    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        dirpath=_ckpt_dir(output_dir, f"data/checkpoints/{sub_dir}/{language}"),
        filename="best_model",
        save_top_k=1,
        monitor="val_loss",
        mode="min"
    )

    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="auto",
        devices=1,
        callbacks=callbacks + [checkpoint_callback],
        enable_progress_bar=False, 
        default_root_dir=_logs_dir(output_dir, f"experiments/logs/{sub_dir}_{language}")
    )
    
    # 4. Train
    if progress_callback:
        type_str = "Fonemas" if use_phonemes else "Palabras"
        progress_callback(0, f"Iniciando entrenamiento Listener ({language}) [{type_str}]...")
        
    trainer.fit(model, train_dataloaders=loaders['train'], val_dataloaders=loaders['val'])
    
    # 5. Save / Return Best
    best_path = checkpoint_callback.best_model_path
    if best_path and Path(best_path).exists():
        print(f"Usando mejor modelo Listener: {best_path}")
        final_path = best_path
        
        # Guardar metadata
        meta_config = {
            "epochs": epochs, "lr": lr, "batch_size": batch_size,
            "classes": words, "language": language, "type": "listener",
            "use_phonemes": use_phonemes
        }
        final_metrics = history_cb.history[-1] if history_cb.history else {}
        save_model_metadata(final_path, meta_config, final_metrics, history=history_cb.history)
        
        try:
            device = trainer.strategy.root_device
            model.to(device)
            evaluate_and_save(model, loaders['val'], final_path, "listener")
        except Exception as e:
            print(f"Auto-eval falló: {e}")
            
        return str(final_path), history_cb.history
    else:
        # Fallback
        save_dir = Path(_ckpt_dir(output_dir, f"data/checkpoints/{sub_dir}/{language}"))
        save_dir.mkdir(parents=True, exist_ok=True)
        final_path = save_dir / "best_model.ckpt"
        trainer.save_checkpoint(final_path)
        
        # Metadata
        meta_config = {
            "epochs": epochs, "lr": lr, "batch_size": batch_size,
            "classes": words, "language": language, "type": "listener",
            "use_phonemes": use_phonemes
        }
        final_metrics = history_cb.history[-1] if history_cb.history else {}
        save_model_metadata(final_path, meta_config, final_metrics, history=history_cb.history)
        
        try:
            device = trainer.strategy.root_device
            model.to(device)
            evaluate_and_save(model, loaders['val'], final_path, "listener")
        except Exception as e:
            print(f"Auto-eval falló: {e}")
            
        return str(final_path), history_cb.history

def train_recognizer(
    language: str, 
    config: Dict[str, Any],
    progress_callback=None,
    plot_placeholders=None,
    output_dir=None,
    seed: Optional[int] = None,
    history_path=None,
) -> Tuple[str, List[Dict]]:
    """
    Entrena un TinyEyes (Recognizer) para un idioma específico.
    """
    epochs = config.get('epochs', 10)
    lr = config.get('lr', 1e-3)
    batch_size = config.get('batch_size', 32)
    _setup_run(seed)
    
    # 1. Cargar configuración maestra para ratios
    from training.config import load_master_dataset_config
    master_conf = load_master_dataset_config()
    split_ratios = _split_ratios(config, master_conf)
    
    # 1.2 Forzar alfabeto del idioma
    alphabet = get_language_letters(language)
    
    # 1.3 Data
    train_ds, val_ds, test_ds, loaders = build_visual_dataloaders(
        batch_size=batch_size, 
        num_workers=0, 
        seed=42,
        split_ratios=split_ratios,
        target_language=language,
        class_names=alphabet
    )
    class_names = train_ds.letters
    # Inyectar hparams definidos en experiment_config
    from training.config import load_master_dataset_config
    master_conf = load_master_dataset_config()
    hparams = _hparams(config, master_conf, "tiny_eyes")

    # Combinamos con config de entrenamiento (lr, etc)
    config.update(hparams)

    # 2. Model
    model = TinyEyesLightning(
        class_names=class_names,
        learning_rate=lr,
        **hparams
    )
    
    # 3. Trainer
    history_cb = TrainingHistoryCallback()
    callbacks = [history_cb] + _run_callbacks(epochs, progress_callback, history_path)
    
    if plot_placeholders:
        callbacks.append(RealTimePlotCallback(*plot_placeholders, max_epochs=epochs))

    # Callbacks (eliminado EarlyStopping para forzar completitud de épocas)

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        dirpath=_ckpt_dir(output_dir, f"data/checkpoints/tiny_eyes/{language}"),
        filename="best_model",
        save_top_k=1,
        monitor="val_loss",
        mode="min"
    )

    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="auto",
        devices=1,
        callbacks=callbacks + [checkpoint_callback],
        enable_progress_bar=False,
        default_root_dir=_logs_dir(output_dir, f"experiments/logs/tiny_eyes_{language}")
    )
    
    # 4. Train
    if progress_callback:
        progress_callback(0, f"Iniciando entrenamiento Recognizer ({language})...")

    trainer.fit(model, train_dataloaders=loaders['train'], val_dataloaders=loaders['val'])
    
    # 5. Save / Return Best
    # Si tenemos un mejor modelo guardado por el callback, lo usamos.
    # Si no (ej. 1 epoca), usamos el final.
    best_path = checkpoint_callback.best_model_path
    if best_path and Path(best_path).exists():
        print(f"Usando mejor modelo Recognizer: {best_path}")
        final_path = best_path
        
        meta_config = {
            "epochs": epochs, "lr": lr, "batch_size": batch_size,
            "classes": class_names, "language": language, "type": "recognizer"
        }
        final_metrics = history_cb.history[-1] if history_cb.history else {}
        save_model_metadata(final_path, meta_config, final_metrics, history=history_cb.history)
        
        try:
            device = trainer.strategy.root_device
            model.to(device)
            evaluate_and_save(model, loaders['val'], final_path, "recognizer")
        except Exception as e:
            print(f"Auto-eval falló: {e}")
            
        return str(final_path), history_cb.history
    else:
        # Fallback: Guardar el actual
        save_dir = Path(_ckpt_dir(output_dir, f"data/checkpoints/tiny_eyes/{language}"))
        save_dir.mkdir(parents=True, exist_ok=True)
        final_path = save_dir / "best_model.ckpt"
        trainer.save_checkpoint(final_path)
        
        # Metadata
        meta_config = {
            "epochs": epochs, "lr": lr, "batch_size": batch_size,
            "classes": class_names, "language": language, "type": "recognizer"
        }
        final_metrics = history_cb.history[-1] if history_cb.history else {}
        save_model_metadata(final_path, meta_config, final_metrics, history=history_cb.history)
        
        try:
            device = trainer.strategy.root_device
            model.to(device)
            evaluate_and_save(model, loaders['val'], final_path, "recognizer")
        except Exception as e:
            print(f"Auto-eval falló: {e}")
            
        return str(final_path), history_cb.history

def check_judges(language: str, listener_ckpt: str, config: Dict[str, Any],
                 allow_unvalidated_judge: bool = False) -> Tuple[Optional[str], List[Dict]]:
    """Rutas de los jueces que va a usar train_reader y su compuerta (judge_gate.json).

    - g2p (TinySpeller): el juez es TinyEars-fonemas = `listener_ckpt` (o
      `config['phoneme_listener_ckpt']`, que tiene que ser el mismo si viene).
    - p2w / end_to_end (TinyReader): `listener_ckpt` es TinyEars-palabras; con
      use_two_stage además hace falta `config['phoneme_listener_ckpt']` explícito.
    No se busca ningún best_model.ckpt por defecto. Cada juez tiene que haber pasado su
    compuerta (training.judge_gate) salvo allow_unvalidated_judge=True, que queda en el
    registro devuelto (va a la procedencia del checkpoint).
    Devuelve (phoneme_listener_ckpt, registros).
    """
    phase = config.get("training_phase", "end_to_end")
    ph = config.get("phoneme_listener_ckpt")
    if not listener_ckpt:
        raise ValueError("falta listener_ckpt: la ruta del juez tiene que pasarse explícita")
    records = []
    if phase == "g2p":
        if ph and Path(ph).resolve() != Path(listener_ckpt).resolve():
            raise ValueError(f"g2p: phoneme_listener_ckpt ({ph}) y listener_ckpt ({listener_ckpt}) tienen "
                             "que ser el mismo juez de fonemas")
        ph = listener_ckpt
        records.append(require_judge(ph, "phonemes", language=language, allow_unvalidated=allow_unvalidated_judge))
    else:
        records.append(require_judge(listener_ckpt, "words", language=language,
                                     allow_unvalidated=allow_unvalidated_judge))
        if config.get("use_two_stage", False):
            if not ph:
                raise ValueError("use_two_stage=True necesita config['phoneme_listener_ckpt'] explícito "
                                 "(ya no se busca data/checkpoints/tiny_ears_phonemes/<lang>/best_model.ckpt)")
            records.append(require_judge(ph, "phonemes", language=language,
                                         allow_unvalidated=allow_unvalidated_judge))
    return ph, records


def train_speller(
    language: str,
    phoneme_judge_ckpt: str,
    recognizer_ckpt: str,
    config: Dict[str, Any],
    allow_unvalidated_judge: bool = False,
    **kwargs,
) -> Tuple[str, List[Dict]]:
    """TinySpeller = train_reader en fase g2p, con el juez de fonemas explícito."""
    conf = dict(config)
    conf.update(training_phase="g2p", use_two_stage=True, phoneme_listener_ckpt=phoneme_judge_ckpt)
    return train_reader(language, phoneme_judge_ckpt, recognizer_ckpt, conf,
                        allow_unvalidated_judge=allow_unvalidated_judge, **kwargs)


def train_reader(
    language: str,
    listener_ckpt: str,
    recognizer_ckpt: str,
    config: Dict[str, Any],
    progress_callback=None,
    plot_placeholders=None,
    prediction_placeholder=None,
    output_dir=None,
    seed: Optional[int] = None,
    history_path=None,
    allow_unvalidated_judge: bool = False,
) -> Tuple[str, List[Dict]]:
    """
    Entrena un TinyReader. Soporta fases 'g2p', 'p2w', 'end_to_end'.

    Los jueces (listener_ckpt y, en dos etapas, config['phoneme_listener_ckpt']) se pasan
    explícitos y tienen que tener un judge_gate.json aprobado junto al checkpoint; si no, falla
    antes de cargar datos, salvo allow_unvalidated_judge=True (queda en la procedencia).
    """
    phoneme_listener_ckpt, judge_records = check_judges(language, listener_ckpt, config, allow_unvalidated_judge)
    epochs = config.get('epochs', 20)
    lr = config.get('lr', 1e-3)
    batch_size = config.get('batch_size', 32)
    w_perceptual = config.get('w_perceptual', 0.5) # Categorical
    w_mse = config.get('w_mse', 1.0)               # Structural
    
    use_two_stage = config.get('use_two_stage', False)
    training_phase = config.get('training_phase', 'end_to_end')
    pretrained_speller_ckpt = config.get('pretrained_speller_ckpt', None)
    _setup_run(seed)
    # 1. Cargar configuración maestra para ratios
    from training.config import load_master_dataset_config
    master_conf = load_master_dataset_config()
    split_ratios = _split_ratios(config, master_conf)
    
    # Determinar modo (Atomic para G2P)
    is_g2p = training_phase == 'g2p'
    phoneme_to_idx = None
    
    if is_g2p:
        # Extraer el mapa de fonemas del listener para el modo atómico
        if phoneme_listener_ckpt:
             from training.audio_module import TinyEarsLightning
             import torch
             # Cargamos el listener maestro para obtener sus clases oficiales
             try:
                 ph_model = TinyEarsLightning.load_from_checkpoint(phoneme_listener_ckpt, map_location="cpu")
                 ph_classes = getattr(ph_model, "class_names", [])
                 phoneme_to_idx = {p: i for i, p in enumerate(ph_classes)}
                 print(f"✅ Mapa de fonemas sincronizado: {len(phoneme_to_idx)} clases detectadas.")
             except Exception as e:
                 print(f"⚠️ Error cargando mapa de fonemas desde {phoneme_listener_ckpt}: {e}")
                 # Dejar phoneme_to_idx en None para que build_reader_dataloaders falle de forma controlada
    
    from training.reader_dataset import build_reader_dataloaders
    train_ds, val_ds, test_ds, loaders = build_reader_dataloaders(
        batch_size=batch_size, 
        num_workers=0, 
        seed=42,
        split_ratios=split_ratios,
        target_language=language,
        training_phase=training_phase,
        phoneme_to_idx=phoneme_to_idx
    )
    
    if train_ds is None or loaders is None:
        raise RuntimeError(f"❌ Error crítico: No se pudieron construir los dataloaders para {language}. Verifica que existan imágenes visuales para este idioma.")
        
    words = train_ds.class_names if hasattr(train_ds, "class_names") else []
    
    # Inyectar hparams definidos en experiment_config
    reader_type = "tiny_speller" if is_g2p else "tiny_reader"
    hparams = _hparams(config, master_conf, reader_type)
    
    # Combinamos con config de entrenamiento
    config.update(hparams)

    # 2. Model
    model = TinyReaderLightning(
        class_names=words,
        listener_checkpoint_path=listener_ckpt,
        recognizer_checkpoint_path=recognizer_ckpt,
        learning_rate=lr,
        w_perceptual=w_perceptual,
        w_mse=w_mse,
        use_two_stage=use_two_stage,
        phoneme_listener_checkpoint_path=phoneme_listener_ckpt,
        training_phase=training_phase,
        target_language=language,
        **hparams
    )
    
    # Cargar pesos de Speller si se proporciona (para fase P2W)
    if pretrained_speller_ckpt and Path(pretrained_speller_ckpt).exists():
        print(f"Cargando pesos de Speller desde {pretrained_speller_ckpt}...")
        try:
            speller_ckpt = torch.load(pretrained_speller_ckpt, map_location=model.device)
            state_dict = speller_ckpt['state_dict']
            # Filtrar solo las keys de reader_g2p
            g2p_weights = {k: v for k, v in state_dict.items() if "reader_g2p" in k}
            if g2p_weights:
                model.load_state_dict(g2p_weights, strict=False)
                print(f"✅ Pesos de G2P cargados ({len(g2p_weights)} keys).")
            
            # También cargar phoneme_listener si está en el checkpoint del speller
            ph_l_weights = {k.replace("phoneme_listener.", ""): v for k, v in state_dict.items() if "phoneme_listener" in k}
            if ph_l_weights and hasattr(model, 'phoneme_listener'):
                 model.phoneme_listener.load_state_dict(ph_l_weights)
                 print("✅ Phoneme Listener actualizado desde Speller.")
                 
        except Exception as e:
            print(f"⚠️ Error cargando pesos de Speller: {e}")

    # 3. Trainer
    history_cb = TrainingHistoryCallback()
    callbacks = [history_cb] + _run_callbacks(epochs, progress_callback, history_path)
    
    if plot_placeholders:
        callbacks.append(RealTimePlotCallback(*plot_placeholders, max_epochs=epochs))
        
    if prediction_placeholder:
        callbacks.append(ReaderPredictionCallback(loaders['val'], prediction_placeholder))

    # Callbacks (eliminado EarlyStopping para forzar completitud de épocas)

    # Nombre de archivo distintivo según fase
    sub_dir = "tiny_speller" if training_phase == "g2p" else "tiny_reader"
    
    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        dirpath=_ckpt_dir(output_dir, f"data/checkpoints/{sub_dir}/{language}"),
        filename="best_model",
        save_top_k=1,
        monitor="val_loss",
        mode="min"
    )

    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="auto",
        devices=1,
        callbacks=callbacks + [checkpoint_callback],
        enable_progress_bar=False,
        default_root_dir=_logs_dir(output_dir, f"experiments/logs/{sub_dir}_{language}")
    )
    
    # 4. Train
    if progress_callback:
        progress_callback(0, f"Iniciando entrenamiento Reader ({language}) [{training_phase}]...")
        
    trainer.fit(model, train_dataloaders=loaders['train'], val_dataloaders=loaders['val'])
    
    # 5. Save / Return Best
    best_path = checkpoint_callback.best_model_path
    if best_path and Path(best_path).exists():
        print(f"Usando mejor modelo Reader: {best_path}")
        final_path = best_path
        
        # Metadata
        meta_config = {
            "epochs": epochs, "lr": lr, "batch_size": batch_size,
            "weights": {"structural_mse": w_mse, "categorical_ce": w_perceptual},
            "listener_ckpt": listener_ckpt,
            "recognizer_ckpt": recognizer_ckpt,
            "language": language,
            "classes": words,
            "type": "reader",
            "use_two_stage": use_two_stage,
            "phoneme_listener_ckpt": phoneme_listener_ckpt,
            "training_phase": training_phase,
            "pretrained_speller_ckpt": pretrained_speller_ckpt,
            "judge_gates": judge_records,
            "allow_unvalidated_judge": allow_unvalidated_judge,
        }
        final_metrics = history_cb.history[-1] if history_cb.history else {}
        save_model_metadata(final_path, meta_config, final_metrics, history=history_cb.history)
        
        try:
            device = trainer.strategy.root_device
            model.to(device)
            evaluate_and_save(model, loaders['val'], final_path, "reader")
        except Exception as e:
            print(f"Auto-eval falló: {e}")
            
        return str(final_path), history_cb.history
    else:
        # Fallback
        save_dir = Path(_ckpt_dir(output_dir, f"data/checkpoints/{sub_dir}/{language}"))
        save_dir.mkdir(parents=True, exist_ok=True)
        final_path = save_dir / "best_model.ckpt"
        trainer.save_checkpoint(final_path)
        
        # Metadata
        meta_config = {
            "epochs": epochs, "lr": lr, "batch_size": batch_size,
            "weights": {"structural_mse": w_mse, "categorical_ce": w_perceptual},
            "listener_ckpt": listener_ckpt,
            "recognizer_ckpt": recognizer_ckpt,
            "language": language,
            "classes": words,
            "type": "reader",
            "use_two_stage": use_two_stage,
            "phoneme_listener_ckpt": phoneme_listener_ckpt,
            "training_phase": training_phase,
            "pretrained_speller_ckpt": pretrained_speller_ckpt,
            "judge_gates": judge_records,
            "allow_unvalidated_judge": allow_unvalidated_judge,
        }
        final_metrics = history_cb.history[-1] if history_cb.history else {}
        save_model_metadata(final_path, meta_config, final_metrics, history=history_cb.history)
        
        try:
            device = trainer.strategy.root_device
            model.to(device)
            evaluate_and_save(model, loaders['val'], final_path, "reader")
        except Exception as e:
            print(f"Auto-eval falló: {e}")
            
        return str(final_path), history_cb.history

def evaluate_and_save(model, val_loader, final_path, model_type: str):
    import pickle
    device = next(model.parameters()).device
    model.eval()

    if isinstance(final_path, str):
        final_path = Path(final_path)

    eval_data = {}
    
    if "listener" in model_type:
        all_preds = []
        all_labels = []
        all_embeddings = []
        eval_list = []
        with torch.no_grad():
            from torch.nn.utils.rnn import pad_sequence
            for batch in val_loader:
                waveforms = [w.to(device) for w in batch["waveforms"]]
                labels = batch["label"].to(device)
                if isinstance(waveforms, list):
                    wave_input = pad_sequence(waveforms, batch_first=True).to(device)
                else:
                    wave_input = waveforms
                logits, embeddings = model.model(wave_input)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_embeddings.extend(embeddings.mean(dim=1).cpu().numpy())

                # Guardar muestras para visualización
                if len(eval_list) < 50:
                    for i in range(min(len(preds), 50 - len(eval_list))):
                        eval_list.append({
                            "prediction": model.class_names[preds[i]],
                            "target": model.class_names[labels[i]],
                            "confidence": torch.softmax(logits[i], dim=0).max().item()
                        })
        
        eval_data = {
            "samples": eval_list,
            "labels": all_labels,
            "embeddings": all_embeddings,
            "confusion": {
                "y_true": all_labels,
                "y_pred": all_preds,
                "class_names": model.class_names
            }
        }
        
    elif "recognizer" in model_type:
        all_preds = []
        all_labels = []
        all_embeddings = []
        eval_list = []
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                logits, embeddings = model.model(images)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_embeddings.extend(embeddings.cpu().numpy())

                # Guardar muestras
                if len(eval_list) < 50:
                    for i in range(min(len(preds), 50 - len(eval_list))):
                        eval_list.append({
                            "prediction": model.class_names[preds[i]],
                            "target": model.class_names[labels[i]],
                            "confidence": torch.softmax(logits[i], dim=0).max().item()
                        })
                
        eval_data = {
            "samples": eval_list,
            "labels": all_labels,
            "embeddings": all_embeddings,
            "confusion": {
                "y_true": all_labels,
                "y_pred": all_preds,
                "class_names": model.class_names
            }
        }
        
    elif "reader" in model_type:
        eval_list = []
        all_phoneme_preds = []
        all_phoneme_targets = []
        all_embeddings = []
        all_labels = []
        is_g2p = getattr(model, "training_phase", "end_to_end") == "g2p"
        
        with torch.no_grad():
            for batch in val_loader:
                if "waveforms" in batch:
                    batch["waveforms"] = [w.to(device) for w in batch["waveforms"]]
                if "waveform" in batch and hasattr(batch["waveform"], "to"):
                    batch["waveform"] = batch["waveform"].to(device)
                if "label" in batch and hasattr(batch["label"], "to"):
                    batch["label"] = batch["label"].to(device)

                try:
                    res = model.get_predictions(batch)
                    # Manejar retornos de 5 o 6 valores (compatibilidad)
                    if len(res) == 6:
                        words, preds, confs, targets, batch_embs, batch_labs = res
                    elif len(res) == 5:
                        words, preds, confs, targets, batch_embs = res
                        batch_labs = labels # Fallback a etiquetas del batch si no las devuelve el modelo
                    else:
                        continue
                        
                        # Recolectar para PCA (limite 1000)
                        if len(all_embeddings) < 1000:
                            all_embeddings.extend(batch_embs.cpu().numpy())
                            all_labels.extend(batch_labs.cpu().numpy())

                        if is_g2p:
                            # Para la matriz de confusión, recolectamos todos los fonemas individuales (como índices)
                            for p_str, t_str in zip(preds, targets):
                                p_list = p_str.split()
                                t_list = t_str.split()
                                for p, t in zip(p_list, t_list):
                                    if p in model.phoneme_to_idx and t in model.phoneme_to_idx:
                                        all_phoneme_preds.append(model.phoneme_to_idx[p])
                                        all_phoneme_targets.append(model.phoneme_to_idx[t])
                        else:
                            # Para el Reader P2W, la matriz de confusión es sobre palabras
                            # preds y confs ya vienen listos
                            # Las etiquetas reales están en batch_labs (que son los word_targets)
                            all_phoneme_preds.extend([model.class_to_idx[p] for p in preds])
                            all_phoneme_targets.extend(batch_labs.cpu().tolist())

                    # Guardar una muestra para la tabla de visualización (máx 100 palabras)
                    if len(eval_list) < 100:
                        for i in range(min(len(words), 100 - len(eval_list))):
                            input_key = "grapheme" if is_g2p else "word"
                            entry = {
                                input_key: words[i],
                                "prediction": preds[i],
                                "confidence": confs[i],
                            }
                            if targets:
                                entry["target"] = targets[i]
                            eval_list.append(entry)
                except Exception as e:
                    print(f"evaluate_and_save reader batch error: {e}")

        # Estructura estandarizada de eval_results.pkl
        eval_data = {
            "samples": eval_list,
            "labels": all_labels,
            "preds": all_phoneme_preds, # Reutilizamos esta clave para compatibilidad
            "embeddings": all_embeddings,
            "confusion": {
                "y_true": all_phoneme_targets,
                "y_pred": all_phoneme_preds,
                "class_names": getattr(model, "phoneme_class_names", []) if is_g2p else model.class_names
            }
        }

    eval_path = final_path.parent / "eval_results.pkl"
    with open(eval_path, "wb") as f:
        pickle.dump(eval_data, f)


# ---------------------------------------------------------------------------
# Jueces (F3): TinyEars sobre el audio de Piper, con compuerta en voces no vistas
# ---------------------------------------------------------------------------


def _judge_predictions(model, loader) -> Dict[str, list]:
    """Predicción del juez sobre un loader: etiqueta verdadera, predicha y metadatos por muestra."""
    device = next(model.parameters()).device
    model.eval()
    y_true, y_pred, meta = [], [], []
    with torch.no_grad():
        for batch in loader:
            logits = model([w.to(device) for w in batch["waveforms"]], [m["voice_id"] for m in batch["metadata"]])
            y_pred += logits.argmax(dim=1).cpu().tolist()
            y_true += batch["label"].tolist()
            meta += batch["metadata"]
    return {"y_true": y_true, "y_pred": y_pred, "meta": meta}


def balanced_accuracy(y_true, y_pred) -> float:
    """Promedio de la exactitud por clase (cada clase pesa igual, sin importar cuántas muestras tenga)."""
    from collections import defaultdict

    acc = defaultdict(lambda: [0, 0])
    for t, p in zip(y_true, y_pred):
        acc[t][0] += t == p
        acc[t][1] += 1
    return float(sum(ok / n for ok, n in acc.values()) / len(acc)) if acc else float("nan")


def judge_report(pred: Dict[str, list], class_names: List[str], top_confusions: int = 20) -> Dict[str, Any]:
    """κ de Cohen, exactitud, exactitud por clase y por voz, y los pares más confundidos."""
    from collections import Counter, defaultdict

    from training.judge_gate import accuracy, cohen_kappa

    yt, yp = pred["y_true"], pred["y_pred"]
    from training.piper_dataset import voice_group

    by_class, by_voice = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for t, p, m in zip(yt, yp, pred["meta"]):
        by_class[t][0] += t == p
        by_class[t][1] += 1
        by_voice[voice_group(m["voice_id"])][0] += t == p  # MSWC: todos sus hablantes juntos
        by_voice[voice_group(m["voice_id"])][1] += 1
    conf = Counter((class_names[t], class_names[p]) for t, p in zip(yt, yp) if t != p)
    by_source = defaultdict(lambda: ([], []))
    for t, p, m in zip(yt, yp, pred["meta"]):
        src = "mswc" if str(m["voice_id"]).startswith("mswc:") else "piper"
        by_source[src][0].append(t)
        by_source[src][1].append(p)
    return {
        "n": len(yt), "kappa": cohen_kappa(yt, yp), "accuracy": accuracy(yt, yp),
        "balanced_accuracy": balanced_accuracy(yt, yp),
        "per_source": {s: {"n": len(a), "kappa": cohen_kappa(a, b), "accuracy": accuracy(a, b),
                           "balanced_accuracy": balanced_accuracy(a, b)} for s, (a, b) in sorted(by_source.items())},
        "chance": 1.0 / len(class_names),
        "per_class": {class_names[c]: {"accuracy": ok / n, "n": n} for c, (ok, n) in sorted(by_class.items())},
        "per_voice": {v: {"accuracy": ok / n, "n": n} for v, (ok, n) in sorted(by_voice.items())},
        "top_confusions": [{"true": a, "pred": b, "n": n} for (a, b), n in conf.most_common(top_confusions)],
    }


def judge_data(language: str, judge: str, config: Dict[str, Any], seed: int):
    """Datos y normalización de un juez a partir de su configuración: (clases, loaders, resumen,
    voice_norm). La usan train_judge y el cálculo de centroides, para que sean los mismos datos."""
    from training.piper_dataset import build_judge_data

    mswc_equated = None
    if config.get("mswc_equate"):  # lista de idiomas: igualar el MSWC de train (hablantes y clips por palabra)
        from training.piper_dataset import equate_mswc

        mswc_equated = equate_mswc(list(config["mswc_equate"]), roles=tuple(config.get("mswc_equate_roles", ["train"])),
                                   phonemes=judge == "phonemes" and bool(config.get("mswc_equate_cuts", False)))[language]
    classes, loaders, summary = build_judge_data(
        language, judge, batch_size=int(config.get("batch_size", 32)), num_workers=int(config.get("num_workers", 4)),
        val_variation=int(config.get("val_variation", 4)), include_pool=bool(config.get("include_pool", True)),
        include_mswc=bool(config.get("include_mswc", False)), seed=seed,
        speed_perturb=tuple(config["speed_perturb"]) if config.get("speed_perturb") else None,
        mswc_equated=mswc_equated, augment=config.get("augment"))
    if mswc_equated is not None:
        summary["mswc_equate"] = list(config["mswc_equate"])
    voice_norm = None
    if config.get("voice_norm", True):  # normalización por hablante: ver experiments/judges_pilot
        from training.piper_dataset import voice_norm_stats

        voice_norm = voice_norm_stats(language, n_words=int(config.get("voice_norm_words", 200)),
                                      include_mswc=bool(config.get("include_mswc", False)))
    return classes, loaders, summary, voice_norm


def train_judge(
    language: str,
    judge: str,
    config: Dict[str, Any],
    progress_callback=None,
    output_dir=None,
    seed: Optional[int] = None,
    history_path=None,
) -> Tuple[str, List[Dict]]:
    """Entrena un juez (``judge`` = phonemes | words) con el audio de Piper de ``language``
    (training/piper_dataset.py) y lo evalúa UNA vez en test, con las voces que nunca escuchó.
    Escribe junto al checkpoint ``judge_gate.json`` (pasa o no el umbral de PLAN_IPA §5) y
    ``test_report.json`` (κ, exactitud por clase y por voz, confusiones). Devuelve (checkpoint, historial).
    """
    from training.config import load_master_dataset_config
    from training.judge_gate import make_judge_gate, write_judge_gate

    if judge not in ("phonemes", "words"):
        raise ValueError(f"juez desconocido: {judge}")
    seed = 0 if seed is None else int(seed)
    prov = run_provenance(output_dir)
    _setup_run(seed)
    epochs = int(config.get("epochs", 30))
    lr = float(config.get("lr", 1e-3))
    batch_size = int(config.get("batch_size", 32))
    classes, loaders, summary, voice_norm = judge_data(language, judge, config, seed)

    arch_type = "tiny_ears_phonemes" if judge == "phonemes" else "tiny_ears_words"
    hparams = _hparams(config, load_master_dataset_config(), arch_type)
    model = TinyEarsLightning(class_names=classes, learning_rate=lr, voice_norm=voice_norm, **hparams)

    history_cb = TrainingHistoryCallback()
    sub_dir = arch_type
    ckpt_cb = pl.callbacks.ModelCheckpoint(dirpath=_ckpt_dir(output_dir, f"data/checkpoints/{sub_dir}/{language}"),
                                           filename="best_model", save_top_k=1, monitor="val_loss", mode="min")
    trainer = pl.Trainer(max_epochs=epochs, accelerator="auto", devices=1, precision=config.get("precision", "32-true"),
                         benchmark=False, deterministic=config.get("deterministic", "warn"),
                         callbacks=[history_cb, ckpt_cb] + _run_callbacks(epochs, progress_callback, history_path),
                         enable_progress_bar=False, default_root_dir=_logs_dir(output_dir, f"experiments/logs/{sub_dir}_{language}"),
                         limit_train_batches=config.get("limit_train_batches"), limit_val_batches=config.get("limit_val_batches"))
    if progress_callback:
        progress_callback(0, f"Juez de {'fonemas' if judge == 'phonemes' else 'palabras'} ({language}): "
                             f"{summary['n']['train']} muestras de train, {len(classes)} clases")
    trainer.fit(model, train_dataloaders=loaders["train"], val_dataloaders=loaders["val"])

    best = ckpt_cb.best_model_path
    if not best or not Path(best).exists():
        best = str(Path(_ckpt_dir(output_dir, f"data/checkpoints/{sub_dir}/{language}")) / "best_model.ckpt")
        trainer.save_checkpoint(best)
    best_model = TinyEarsLightning.load_from_checkpoint(best, class_names=classes, map_location=trainer.strategy.root_device)

    # Evaluación única en test (voces no vistas): la compuerta y el informe salen de acá
    if progress_callback:
        progress_callback(1.0, f"Evaluando en test ({summary['n']['test']} muestras, voces {', '.join(summary['voices']['test'])})")
    rep = judge_report(_judge_predictions(best_model, loaders["test"]), classes)
    gate = make_judge_gate(judge, {"kappa": rep["kappa"], "accuracy": rep["accuracy"]}, split="test",
                           train_voices=summary["voices"]["train"], test_voices=summary["voices"]["test"],
                           language=language, checkpoint=best)
    write_judge_gate(best, gate)
    report = {"judge": judge, "language": language, "seed": seed, "split": "test", "gate": gate, **rep,
              "data": summary, "config": {**config, "epochs": epochs, "lr": lr, "batch_size": batch_size,
                                          "voice_norm": bool(voice_norm), "hparams": hparams},
              "commit": prov["commit"], "dirty": prov["dirty"], "provenance": prov,
              "created": datetime.now().isoformat(timespec="seconds")}
    (Path(best).parent / "test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))

    meta_config = {"epochs": epochs, "lr": lr, "batch_size": batch_size, "classes": classes, "language": language,
                   "type": "listener", "use_phonemes": judge == "phonemes", "judge": judge, "data_source": "piper",
                   "seed": seed, **hparams}
    final_metrics = dict(history_cb.history[-1]) if history_cb.history else {}
    final_metrics.update({"test_kappa": rep["kappa"], "test_accuracy": rep["accuracy"], "gate_passed": gate["passed"]})
    save_model_metadata(best, meta_config, final_metrics, history=history_cb.history)
    return str(best), history_cb.history
