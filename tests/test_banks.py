import pytest
import torch

from utils.banks import centroids_from


def test_centroides_y_dispersion():
    embs = torch.tensor([[0.0, 0.0], [2.0, 0.0], [10.0, 10.0]])
    mu, n, spread = centroids_from(embs, torch.tensor([0, 0, 1]), 2)
    assert torch.allclose(mu, torch.tensor([[1.0, 0.0], [10.0, 10.0]]))
    assert n.tolist() == [2, 1]
    assert torch.allclose(spread, torch.tensor([1.0, 0.0]))


def test_clase_sin_ejemplos_falla():
    with pytest.raises(ValueError):
        centroids_from(torch.zeros(2, 3), torch.tensor([0, 0]), 2)
