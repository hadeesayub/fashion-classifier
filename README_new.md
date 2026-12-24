# Fashion-MNIST Classifier: Training, Evaluation and Failure Analysis

A small PyTorch project that trains a CNN to classify clothing images (Fashion-MNIST), evaluates it, and studies **where and why it fails**, including how it behaves under image noise and whether training with noise helps.

Author: Hadees Ayub

## Goal

Build a reproducible training and evaluation pipeline and look closely at failure modes, not only at accuracy. Clothing is a loose stand-in for textiles; the same questions (what looks alike? what breaks under noise?) matter for vision systems on real robots.

## Setup and run

```bash
pip install -r requirements.txt
python train.py --epochs 5 --seed 42 --out runs/run1                      # baseline
python train.py --epochs 5 --seed 42 --train-noise 0.2 --out runs/run2    # noise training
```

The script downloads the dataset, trains the model, and writes to the output folder:
`results.json` (config, per-epoch metrics, test accuracy, per-class accuracy), `confusion_matrix.png`, `failures_clean.png`, `failures_noisy.png`, `model.pt` (not included in this repository).

Reproducibility: the seed fixes the train/validation split, weight initialization and data shuffling. The full configuration is saved with each run.

## Method

- Model: small CNN (2 conv layers, 2 fully connected layers), Adam optimizer, 5 epochs.
- Data: 50,000 train / 10,000 validation (split from the training set), 10,000 test images.
- Robustness check: the trained model is evaluated on the test set with Gaussian noise added (standard deviation 0.1, 0.2, 0.3).
- Failure analysis: the mistakes the model was *most confident* about are plotted.
- Run 2 repeats run 1 but adds Gaussian noise (standard deviation 0.2) to the training images.

## Results

| Test condition | Run 1 (clean training) | Run 2 (noise 0.2 in training) |
| --- | --- | --- |
| Clean | 88.8 % | 87.0 % |
| Noise std 0.1 | 81.7 % | 87.2 % |
| Noise std 0.2 | 48.1 % | 85.9 % |
| Noise std 0.3 | 26.2 % | 82.0 % |

**Finding:** the baseline model is accurate on clean images but brittle: accuracy falls from 88.8 % to 26.2 % at noise 0.3. Training with noise raised accuracy at noise 0.3 by about 56 points, at a cost of about 1.8 points on clean images. The model never saw noise level 0.3 during training, so the gain is not only memorization of one noise level.

### Accuracy per class (clean test set)

| Class | Run 1 | Run 2 | Change |
| --- | --- | --- | --- |
| T-shirt/top | 78.2 % | 85.0 % | +6.8 |
| Trouser | 97.8 % | 97.5 % | -0.3 |
| Pullover | 82.8 % | 82.3 % | -0.5 |
| Dress | 84.7 % | 87.8 % | +3.1 |
| Coat | 86.4 % | 80.4 % | -6.0 |
| Sandal | 98.3 % | 94.6 % | -3.7 |
| Shirt | 71.6 % | 54.3 % | -17.3 |
| Sneaker | 94.9 % | 97.3 % | +2.4 |
| Bag | 98.1 % | 96.7 % | -1.4 |
| Ankle boot | 94.9 % | 94.0 % | -0.9 |

## Failure analysis

- **Hardest classes (run 1):** Shirt (71.6 %), T-shirt/top (78.2 %) and Pullover (82.8 %). These are all upper-body garments with similar shapes.
- **Easiest classes:** Sandal, Bag, Trouser, Sneaker and Ankle boot, all at 94.9 % or higher.
- **Cost of noise training is not evenly spread:** the overall loss is small (1.8 points), but it is concentrated in Shirt (-17.3 points) and Coat (-6.0 points), while T-shirt/top improved (+6.8 points).
- **Hypothesis (not tested):** Shirt differs from similar classes mainly in fine details such as collars and buttons, and training with noise may blur exactly these details. This could be tested with a smaller training noise level or by comparing the failure images of both runs.
- TODO: add 1 or 2 bullets from `runs/run1/confusion_matrix.png`, `failures_clean.png` and `failures_noisy.png`: which classes is Shirt confused with, and what does the model predict on noisy images?

## Limitations

- Each result is a single run with one seed; differences of a point or two (for example the clean accuracy) could be random. The large gain under noise is much bigger than that.
- Only Gaussian noise was tested. Real camera problems (blur, lighting changes, dirt) behave differently.
- Fashion-MNIST is a small, clean benchmark and not representative of real robot data.

## What I would do next

Test other kinds of image corruption (blur, brightness), repeat the runs with several seeds, try a smaller noise level to reduce the loss on Shirt, try a pretrained model, and track experiments with a tool such as MLflow or Weights & Biases.

## Automated tests

`test_train.py` contains automated tests (pytest) for the model and the evaluation code: output shape, reproducibility with fixed seeds, noise handling (reproducible, pixel values stay valid), valid accuracy values, a training step that changes the weights, and a check that the model can overfit a tiny dataset.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v test_train.py
```

The tests use small random data, so they need no dataset download and run in seconds.

## Setup problems I ran into

- `ModuleNotFoundError: torchvision`: the package was missing; installed with `python -m pip install torch torchvision matplotlib numpy`.
- Warning `Ignoring invalid distribution ~orch`: an interrupted PyTorch install had left a broken folder in `site-packages`; deleting it and reinstalling fixed it.
- `can't open file train.py` and `no tests ran`: the terminal was in the wrong folder; fixed by opening the project folder in VS Code and running from there.
- pytest collected a second copy of the test file from an unzipped `files` folder; deleting the duplicate fixed the import error.

## Note on tools

The starter code and the first version of the tests were written with help from an AI assistant. I ran the experiments and tests, reviewed the code, analyzed the results and wrote the analysis myself.
