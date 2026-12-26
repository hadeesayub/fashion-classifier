import math

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from train import SmallCNN, evaluate

CPU = torch.device("cpu")


def loader(x, y, batch_size):
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


@pytest.mark.parametrize("n_classes", [3, 10])
def test_output_size_follows_n_classes(n_classes):
    assert SmallCNN(n_classes)(torch.rand(2, 1, 28, 28)).shape == (2, n_classes)


def test_wrong_image_size_raises():
    with pytest.raises(RuntimeError):
        SmallCNN()(torch.rand(1, 1, 32, 32))


def test_evaluate_matches_manual_loss_and_accuracy():
    torch.manual_seed(0)
    model = SmallCNN().eval()
    x, y = torch.rand(10, 1, 28, 28), torch.randint(0, 10, (10,))
    with torch.no_grad():
        logits = model(x)
    res = evaluate(model, loader(x, y, 4), CPU)  # uneven last batch
    assert math.isclose(res["loss"], F.cross_entropy(logits, y).item(), rel_tol=1e-5)
    assert math.isclose(res["acc"], (logits.argmax(1) == y).float().mean().item(), rel_tol=1e-6)


def test_evaluate_leaves_weights_unchanged():
    model = SmallCNN()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    evaluate(model, loader(torch.rand(8, 1, 28, 28), torch.zeros(8, dtype=torch.long), 4), CPU)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert not model.training
