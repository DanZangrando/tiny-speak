"""
utils/ — Utilidades de TinySpeak.

Los nombres se re-exportan de forma perezosa (``from utils import AUDIO_SR, load_waveform`` sigue
funcionando): importar el paquete no carga torch ni audio. Así la API, el visor y el lanzador del
experimento usan submódulos puros (``utils.provenance``, ``utils.runs``, ``utils.phon_features``)
sin pagar la importación de torch.

Submódulos:
    audio          → carga y síntesis de audio
    checkpoints    → gestión de checkpoints
    device         → detección de hardware
    graphemes      → tokenización y fonemas
    plotting       → visualizaciones y SoftDTW
    serialization  → carga/guardado de JSON
"""
from importlib import import_module

_EXPORTS = {
    "utils.audio": ("AUDIO_SR", "BATCH_SIZE", "load_waveform", "synthesize_word", "save_waveform_to_audio_file",
                    "generar_audio_gtts", "generar_audio_espeak", "generar_audio_segun_metodo",
                    "aplicar_variaciones_audio", "generar_variaciones_completas", "save_audio_file", "change_speed"),
    "utils.device": ("encontrar_device",),
    "utils.graphemes": ("tokenize_graphemes", "get_language_letters", "get_phoneme_inventory",
                        "get_phonemes_from_word", "get_default_words", "LETTERS"),
    "utils.checkpoints": ("list_checkpoints", "save_model_metadata", "delete_run_artifacts",
                          "save_training_metrics", "load_training_metrics", "list_metrics_files"),
    "utils.plotting": ("plot_waveform_native", "plot_logits_native", "SoftDTW"),
    "utils.serialization": ("convert_numpy_types", "load_dataset_config", "save_dataset_config"),
    "training.callbacks": ("RealTimePlotCallback", "ReaderPredictionCallback"),
}
_WHERE = {name: mod for mod, names in _EXPORTS.items() for name in names}
__all__ = list(_WHERE)


def __getattr__(name):
    mod = _WHERE.get(name)
    if mod is None:
        raise AttributeError(f"module 'utils' has no attribute {name!r}")
    value = getattr(import_module(mod), name)
    globals()[name] = value
    return value
