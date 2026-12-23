# Lab 10: BLDC motor fault diagnosis with LSTM and Transformer

Classifies BLDC motor sensor windows (128 time steps, 4 channels) into 3 classes. The LSTM and the Transformer are improved with data augmentation, a convolutional stem and a one-cycle learning rate, and trained on a Google Colab T4 GPU. The dataset is synthetic teaching data, not measured motor data.

## Files

| File | What it does |
|---|---|
| `Lab10_improve_colab.ipynb` | Colab notebook that trains the improved models |
| `bldc_improved.py` | LSTM+ and Transformer+ models, augmentation and training loop |
| `run_improved.py` | Runs the training jobs and makes the figures and tables |
| `bldc_lab_core.py` | Data loading, normalisation, original models, metrics and plots (used by the files above) |
| `run_lab10.py` | Original MLP, LSTM and Transformer benchmark (also used by `run_improved.py`) |
| `bldc_generator.py` | Dataset generator |
| `bldc_synthetic_sequences.npz` | Dataset |
| `execution_outputs/` | Result figures and tables |

## Run on Google Colab

1. Open https://colab.research.google.com, then File > Open notebook > GitHub, and choose `Lab10_improve_colab.ipynb` from this repository.
2. Runtime > Change runtime type > T4 GPU.
3. Run the cells in order.

## Run on a computer

```
pip install -r requirements.txt
python run_improved.py train --workers 1 --epochs 150
python run_improved.py figures
```

`figures` overwrites the tables and plots in `execution_outputs/` with your new runs. To include the original LSTM and Transformer in the comparison, run `python run_lab10.py train` first.

## Results (test accuracy, mean ± sd over seeds 17, 29, 41)

| Model | Accuracy | Test errors per seed (of 1,080) |
|---|---|---|
| LSTM, original | 0.8713 ± 0.0419 | 101 / 127 / 189 |
| LSTM, new training | 0.9602 ± 0.0070 | 44 / 50 / 35 |
| **LSTM+** | **0.9895 ± 0.0048** | 10 / 17 / 7 |
| Transformer, original | 0.9034 ± 0.0079 | 98 / 101 / 114 |
| Transformer, new training (seed 17 only) | 0.9824 | 19 |
| **Transformer+** | **0.9812 ± 0.0019** | 22 / 21 / 18 |

The best checkpoint is chosen on validation loss. The test set is evaluated once per run and is not used for tuning.

![Comparison](execution_outputs/09_improved_comparison.png)
