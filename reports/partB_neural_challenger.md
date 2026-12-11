# Part B Stage 3 — Neural-network challenger (PyTorch)

Same train/test files and the **same fitted preprocessing** as Stage 2 (`models/cancel_pipeline.joblib` minus its final estimator), converted to dense float32. 20% of the training set is held out as validation (stratified, seed 42): 7654 train / 1914 validation rows, 32 input features.

## 17. Architecture

`Linear(32→64) → BatchNorm1d(64) → ReLU → Linear(64→32) → BatchNorm1d(32) → ReLU → Linear(32→1)` (logit output, no BN/ReLU). Linear weights use He (Kaiming normal) initialisation, biases zero.

| Layer | Formula | Parameters |
|---|---|---|
| Linear 1 | 32×64 + 64 | 2112 |
| BatchNorm 1 | 2×64 (scale, shift) | 128 |
| Linear 2 | 64×32 + 32 | 2080 |
| BatchNorm 2 | 2×32 | 64 |
| Output | 32×1 + 1 | 33 |
| **Total (formula)** | | **4417** |
| `sum(p.numel())` | | **4417** |

Assertion passed: the two counts are equal.

## 18. Loss and optimiser

`BCEWithLogitsLoss(pos_weight=14.277)` (negatives/positives in the training part) and Adam (lr 1e-3).

## 19–20. Training loop, scheduler, early stopping

DataLoader with batches of 256, shuffled each epoch. Per batch: zero_grad → forward → loss → backward → step. Validation runs in `model.eval()` under `torch.no_grad()`. `ReduceLROnPlateau` (mode max on validation PR-AUC, factor 0.5, patience 3); early stopping on validation PR-AUC, patience 8, cap 60 epochs.

| epoch | train_loss | val_pr_auc | lr | note |
|---|---|---|---|---|
| 1 | 1.430968 | 0.224033 | 0.001000 |  |
| 2 | 1.168202 | 0.281424 | 0.001000 |  |
| 3 | 1.097936 | 0.297874 | 0.001000 |  |
| 4 | 1.064444 | 0.307540 | 0.001000 |  |
| 5 | 1.033705 | 0.311512 | 0.001000 |  |
| 6 | 1.011449 | 0.316077 | 0.001000 | best (saved) |
| 7 | 0.992122 | 0.311989 | 0.001000 |  |
| 8 | 0.973246 | 0.309218 | 0.001000 |  |
| 9 | 0.954975 | 0.305085 | 0.001000 |  |
| 10 | 0.941665 | 0.300900 | 0.001000 |  |
| 11 | 0.933863 | 0.298549 | 0.000500 |  |
| 12 | 0.919330 | 0.296422 | 0.000500 |  |
| 13 | 0.910982 | 0.296516 | 0.000500 |  |
| 14 | 0.908689 | 0.293502 | 0.000500 | early stop |

Best epoch **6** (validation PR-AUC 0.3161); training stopped at epoch **14** by early stopping. The `lr` column shows the scheduler halving the learning rate whenever validation PR-AUC stalls.

Best weights saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`, reloaded into a freshly constructed model; validation logits match within 1e-6 (assertion passed).

## 21. Comparison on the test set

Thresholds follow the Stage 2 cost rule (120 × FN + 15 × FP), never chosen on test: Stage 2 uses its saved threshold 0.13 (training out-of-fold); the MLP's threshold 0.64 is chosen on its validation predictions.

| model | threshold | pr_auc | recall | precision | cost_per_1000 |
|---|---|---|---|---|---|
| Stage 2: (a) LR default | 0.1300 | 0.3390 | 0.5096 | 0.2572 | 5311.4548 |
| Stage 3: MLP 64-32 | 0.6400 | 0.3060 | 0.5350 | 0.2478 | 5261.2876 |

### Recommendation

Serve the **Stage 2 logistic regression**. On the same test orders the MLP costs slightly less (₹5261 vs ₹5311 per 1,000 orders; PR-AUC 0.306 vs 0.339), a gap well inside the fold-to-fold noise seen in Stage 2 (PR-AUC std ≈ 0.03). The logistic model is far easier to explain to operations (signed coefficients, simple SHAP), is a few KB, scores in microseconds with no PyTorch dependency in the API image, and is trivial to retrain and audit. The network adds parameters, training variance and a heavy runtime for no reliable gain on this mostly linear signal; revisit it only if richer, non-linear features are added.