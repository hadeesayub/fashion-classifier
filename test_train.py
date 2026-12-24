"""
Automated tests for the Fashion-MNIST classifier (train.py).

Run from the project folder:
    python -m pip install pytest
    python -m pytest -v

The tests use small random data, so they run in a few seconds and
need no dataset download.
"""
import torch
from torch.utils.data import DataLoader, TensorDataset

from train import SmallCNN, evaluate, per_class_accuracy, set_seed, train_one_epoch

CPU = torch.device("cpu")


def make_loader(n=32, batch_size=16, seed=0):
    """Small loader with random 28x28 images in [0, 1] and random labels."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, 28, 28, generator=gen)
    y = torch.randint(0, 10, (n,), generator=gen)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def test_output_shape():
    """One score per class for every image in the batch."""
    out = SmallCNN()(torch.rand(4, 1, 28, 28))
    assert out.shape == (4, 10)


def test_same_seed_gives_identical_initial_weights():
    set_seed(123)
    a = SmallCNN()
    set_seed(123)
    b = SmallCNN()
    for (name, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(pa, pb), f"weights differ in {name}"


def test_different_seeds_give_different_weights():
    set_seed(1)
    a = SmallCNN()
    set_seed(2)
    b = SmallCNN()
    assert not torch.equal(a.conv1.weight, b.conv1.weight)


def test_evaluation_with_noise_is_reproducible():
    """Same noise seed -> exactly the same noisy images and the same accuracy."""
    set_seed(0)
    model = SmallCNN()
    loader = make_loader()
    r1 = evaluate(model, loader, CPU, noise_std=0.2, seed=5)
    r2 = evaluate(model, loader, CPU, noise_std=0.2, seed=5)
    assert r1["acc"] == r2["acc"]
    assert torch.equal(r1["imgs"], r2["imgs"])


def test_noise_changes_images_but_keeps_valid_pixel_range():
    set_seed(0)
    model = SmallCNN()
    loader = make_loader()
    clean = evaluate(model, loader, CPU, noise_std=0.0)
    noisy = evaluate(model, loader, CPU, noise_std=0.5)
    assert not torch.equal(clean["imgs"], noisy["imgs"])
    assert noisy["imgs"].min() >= 0.0
    assert noisy["imgs"].max() <= 1.0


def test_accuracy_is_a_valid_fraction():
    set_seed(0)
    res = evaluate(SmallCNN(), make_loader(), CPU)
    assert 0.0 <= res["acc"] <= 1.0
    assert len(res["preds"]) == 32


def test_per_class_accuracy_covers_all_classes():
    set_seed(0)
    res = evaluate(SmallCNN(), make_loader(n=500, batch_size=100), CPU)
    acc = per_class_accuracy(res)
    assert len(acc) == 10
    assert all(0.0 <= v <= 1.0 for v in acc.values())


def test_training_step_updates_weights():
    set_seed(0)
    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model.fc2.weight.detach().clone()
    loss, acc = train_one_epoch(model, make_loader(), optimizer, CPU)
    assert torch.isfinite(torch.tensor(loss))
    assert not torch.equal(before, model.fc2.weight)


def test_model_can_overfit_a_tiny_dataset():
    """Sanity check: if the model cannot even learn 32 images, something is broken."""
    set_seed(0)
    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    loader = make_loader()
    first_loss, _ = train_one_epoch(model, loader, optimizer, CPU)
    for _ in range(60):
        last_loss, _ = train_one_epoch(model, loader, optimizer, CPU)
    assert last_loss < first_loss
