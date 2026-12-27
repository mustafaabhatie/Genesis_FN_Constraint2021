# Genesis-FN on CONSTRAINT 2021

Code for "Hybrid Feature-Based Fake News Detection with Genesis-FN: An Evolutionary Optimization Approach".

Genesis-FN is a linear SVM on three feature blocks (word n-gram TF-IDF, character n-gram TF-IDF, nine text statistics).
One genetic algorithm layer tunes the three block weights, the SVM parameter C and the decision threshold, using macro-F1 on the validation split.

## Run

```
pip install -r requirements.txt
python download_data.py     # official splits: 6,420 / 2,140 / 2,140
python genesis_fn.py        # both baselines, 3 GA seeds, McNemar tests
python ablation.py          # feature-block ablation, a few minutes
python extra_tests.py       # random search, RBF kernel and prediction time (long; QUICK=1 for a short check)
python make_figures.py      # Figures 2 and 3 from the CSV files in results/ (needs matplotlib)
```

`genesis_fn.py` needs no GPU. The complete Kaggle notebook (`genesis_fn_kaggle.ipynb`), including a short check run, took about 87 minutes on 4 CPU cores.
For a quick check: `QUICK=1 python genesis_fn.py`.

## Results on the test split

| Model | Accuracy | Macro-F1 | AUC | Errors |
|---|---|---|---|---|
| Default linear SVM (C=1) | 96.21% | 0.9621 | 0.9946 | 81 |
| Grid-tuned linear SVM (C=10) | 96.36% | 0.9635 | 0.9946 | 78 |
| Genesis-FN (seeds 0, 1, 2) | 96.40% each | 0.9639 | 0.9946 | 77 |

Exact McNemar tests: p = 0.344 against the default SVM and p = 1.000 against the grid-tuned SVM, so the differences are not statistically significant.

Extra comparisons (`results/extra_tests.csv`): random search with 384 candidates reached 96.31%, 96.40% and 96.40% (not significantly different from Genesis-FN).
A grid-tuned SVM with an RBF kernel reached 97.06% (63 errors), which is significantly better than Genesis-FN (p = 0.009 to 0.013 across seeds).
For these numbers the genetic and random searches used an exact kernel-matrix solver, checked against scikit-learn's LinearSVC; `extra_tests.py` uses scikit-learn directly.
More detail is in `results/`.

## Data

The dataset is not included. `download_data.py` gets it from the Hugging Face mirror `nanyy1025/covid_fake_news`.
Please cite the dataset paper: Patwa et al., "Fighting an Infodemic: COVID-19 Fake News Dataset", 2021, https://doi.org/10.1007/978-3-030-73696-5_3
