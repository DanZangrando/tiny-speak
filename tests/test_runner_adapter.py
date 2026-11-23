"""El adaptador de training/runner.py corre sin Streamlit."""
import json

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from training import runner
from training.callbacks import JsonlHistoryCallback


class _Tiny(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 1)

    def training_step(self, batch, _):
        x, y = batch
        loss = torch.nn.functional.mse_loss(self.lin(x), y)
        self.log("train_loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def test_jsonl_history_callback_writes_one_line_per_epoch(tmp_path):
    seen = []
    path = tmp_path / "history.jsonl"
    cb = JsonlHistoryCallback(path, max_epochs=3, progress_callback=lambda f, m: seen.append(f))
    ds = TensorDataset(torch.randn(8, 2), torch.randn(8, 1))
    trainer = pl.Trainer(max_epochs=3, accelerator="cpu", callbacks=[cb], enable_progress_bar=False,
                         logger=False, enable_checkpointing=False, default_root_dir=tmp_path)
    trainer.fit(_Tiny(), DataLoader(ds, batch_size=4))
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    assert [l["epoch"] for l in lines] == [0, 1, 2]
    assert "train_loss" in lines[0]
    assert seen[-1] == 1.0


def test_runner_no_usa_streamlit():
    src = open(runner.__file__, encoding="utf-8").read()
    assert "st.error" not in src and "import streamlit" not in src


def test_runner_guarda_w_mse_con_su_etiqueta():
    src = open(runner.__file__, encoding="utf-8").read()
    assert '"structural_mse": w_perceptual' not in src
    assert src.count('"weights": {"structural_mse": w_mse, "categorical_ce": w_perceptual}') == 2


def test_helpers_de_salida(tmp_path):
    assert runner._ckpt_dir(tmp_path / "r1", "data/x") == str(tmp_path / "r1")
    assert runner._ckpt_dir(None, "data/x") == "data/x"
    assert runner._split_ratios({"split_ratios": {"train": 1}}, {}) == {"train": 1}
    assert runner._hparams({"architecture": {"hidden_dim": 64}}, {"architectures": {"t": {"hidden_dim": 256, "nhead": 4}}}, "t") == {"hidden_dim": 64, "nhead": 4}
