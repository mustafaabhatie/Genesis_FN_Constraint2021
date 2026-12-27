# CONSTRAINT 2021 — linear SVM + one GA layer (Kaggle, CPU, 5203 s)

Official split 6420 / 2140 / 2140. GA fitness = macro-F1 on validation; final model refit on train+val; test scored once.

| Model | Test acc | Macro-F1 | AUC | Errors |
|---|---|---|---|---|
| Default SVM (C=1) | 96.21% | 0.9621 | 0.9946 | 81 |
| Grid SVM (C=10) | 96.36% | 0.9635 | 0.9946 | 78 |
| SVM + GA, seed 0 | 96.40% | 0.9639 | 0.9946 | 77 |
| SVM + GA, seed 1 | 96.40% | 0.9639 | 0.9946 | 77 |
| SVM + GA, seed 2 | 96.40% | 0.9639 | 0.9946 | 77 |

GA over 3 seeds: mean 96.40%, sd 0.00 (different chromosomes, identical test errors).

Exact McNemar (test set):
- GA vs default: 3 vs 7 discordant, p = 0.344 (all 3 seeds)
- GA vs grid: 3 vs 4 discordant, p = 1.0 (all 3 seeds)

Conclusion: The GA gain over default (4 posts) and over grid (1 post) is not statistically significant.
