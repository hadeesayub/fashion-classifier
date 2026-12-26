# Checking AI-generated code on this project

Goal: find out how far an AI assistant's code for testing, documentation and maintenance can be trusted, and what still needs checking.

Assistant: Claude, run on 26 December 2026. Claude generated the changes and ran the checks below. It had seen the existing code and tests first. No second assistant was compared.

## Results

| Task | What was generated | Check run | Fixes needed | Result |
| --- | --- | --- | --- | --- |
| 1. pytest tests for `SmallCNN` and `evaluate` | `test_claude.py`: output size, wrong input size, loss and accuracy against a manual calculation, weights unchanged by evaluation | `pytest test_claude.py` | None | 5 passed |
| 2. Docstrings in `train.py` | Docstrings for the functions that had none | Script listing functions without a docstring | None | None missing |
| 3. `--dropout` option | Dropout layer after the first dense layer, plus a command-line option (default 0.0) | `--help`; dropout active in training and off in evaluation; full test suite | None | 14 passed |

## Evaluation

- **Correctness:** all three changes passed their checks without edits.
- **Tests:** they check real behaviour, such as comparing `evaluate` with a manual calculation, not only that the code runs.
- **Maintainability:** the changes are small, and the default dropout of 0.0 keeps the previous model behaviour.
- **Limits:** passing tests do not show that dropout improves accuracy. Training with `--dropout` was not run on Fashion-MNIST, because the dataset could not be downloaded in the test environment.

## Still to check

- Train with and without dropout, on clean and noisy test images.
