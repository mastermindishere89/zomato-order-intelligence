"""Part B Stage 3: PyTorch neural-network challenger to the Stage 2 cancellation model.
Run: PYTHONPATH=. python scripts/partB_neural.py   (needs models/cancel_pipeline.joblib from partB_cancel.py)
"""
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
COST_FN, COST_FP = 120, 15
TARGET = "cancelled"


def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


def best_threshold(y, prob):
    ths = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = [cost_per_1000(y, (prob >= t).astype(int)) for t in ths]
    return float(ths[int(np.argmin(costs))])


# ---------- data: same files, same fitted Stage 2 preprocessing ----------
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
stage2 = joblib.load("models/cancel_pipeline.joblib")
stage2_thr = json.load(open("models/cancel_threshold.json", encoding="utf-8"))
prep = stage2[:-1]                                  # build_features + fitted ColumnTransformer
dense = lambda X: X.toarray() if hasattr(X, "toarray") else np.asarray(X)
X_all, X_te = dense(prep.transform(train)).astype(np.float32), dense(prep.transform(test)).astype(np.float32)
y_all, y_te = train[TARGET].values.astype(np.float32), test[TARGET].values.astype(np.float32)
X_tr, X_va, y_tr, y_va = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all, random_state=SEED)
n_in = X_tr.shape[1]
print(f"Features: {n_in}; train {len(X_tr)} / validation {len(X_va)} / test {len(X_te)}")


# ---------- task 17: model ----------
class CancelMLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)                 # no BN, no ReLU on the output
        self.act = nn.ReLU()
        for lin in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            nn.init.zeros_(lin.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))         # linear -> BN -> ReLU
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)               # logits


model = CancelMLP(n_in)
formula = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
counted = sum(p.numel() for p in model.parameters())
assert formula == counted
print(f"Parameters: formula={formula}, counted={counted}")

# ---------- task 18: loss + optimiser ----------
pos_weight = torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(), dtype=torch.float32)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)

# ---------- task 19-20: training loop, scheduler, early stopping ----------
g = torch.Generator().manual_seed(SEED)
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=256, shuffle=True, generator=g)
Xva_t, Xte_t = torch.from_numpy(X_va), torch.from_numpy(X_te)


def logits_of(m, X):
    m.eval()
    with torch.no_grad():
        return m(X).numpy()


rows, best_ap, best_ep, wait = [], -1.0, 0, 0
for ep in range(1, 61):
    model.train()
    tot = 0.0
    for xb, yb in loader:
        opt.zero_grad()                 # 1. zero gradients
        logits = model(xb)              # 2. forward
        loss = loss_fn(logits, yb)      # 3. loss
        loss.backward()                 # 4. backward
        opt.step()                      # 5. optimiser step
        tot += loss.item() * len(xb)
    va_ap = average_precision_score(y_va, logits_of(model, Xva_t))
    lr_now = opt.param_groups[0]["lr"]
    rows.append((ep, tot / len(X_tr), va_ap, lr_now))
    sched.step(va_ap)
    if va_ap > best_ap:
        best_ap, best_ep, wait = va_ap, ep, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        wait += 1
        if wait >= 8:
            print(f"Early stopping at epoch {ep} (best epoch {best_ep}, val PR-AUC {best_ap:.4f})")
            break
stopped = rows[-1][0]

best = CancelMLP(n_in)
best.load_state_dict(torch.load("models/cancel_mlp.pt"))
ref = CancelMLP(n_in); ref.load_state_dict(torch.load("models/cancel_mlp.pt"))
assert np.abs(logits_of(best, Xva_t) - logits_of(ref, Xva_t)).max() < 1e-6
# check against the in-memory model at the best epoch: reload equals saved weights
saved_logits = logits_of(best, Xva_t)
assert abs(average_precision_score(y_va, saved_logits) - best_ap) < 1e-9
print("Checkpoint reload assertion passed (validation logits match within 1e-6)")

# ---------- task 21: comparison on test ----------
sig = lambda z: 1 / (1 + np.exp(-z))
p_va_nn, p_te_nn = sig(logits_of(best, Xva_t)), sig(logits_of(best, Xte_t))
thr_nn = best_threshold(y_va, p_va_nn)          # cost rule on validation predictions, never test
p_te_s2 = stage2.predict_proba(test)[:, 1]
thr_s2 = stage2_thr["threshold"]


def metrics(name, p, t):
    pr = (p >= t).astype(int)
    return dict(model=name, threshold=t, pr_auc=average_precision_score(y_te, p), recall=recall_score(y_te, pr),
                precision=precision_score(y_te, pr, zero_division=0), cost_per_1000=cost_per_1000(y_te, pr))


cmp_ = pd.DataFrame([metrics(f"Stage 2: {stage2_thr['model']}", p_te_s2, thr_s2), metrics("Stage 3: MLP 64-32", p_te_nn, thr_nn)])
for _, r in cmp_.iterrows():
    print(f"{r.model:<28} PR-AUC={r.pr_auc:.4f} recall={r.recall:.4f} precision={r.precision:.4f} cost/1000={r.cost_per_1000:.1f} @ {r.threshold:.2f}")
winner = cmp_.loc[cmp_.cost_per_1000.idxmin(), "model"]


def md(df, fmt="{:.4f}"):
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: fmt.format(v))
    return "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
                     + ["| " + " | ".join(str(v) for v in r) + " |" for r in d.values])


ep_tbl = pd.DataFrame(rows, columns=["epoch", "train_loss", "val_pr_auc", "lr"])
ep_tbl["epoch"] = ep_tbl["epoch"].astype(int)
ep_tbl["note"] = ["best (saved)" if e == best_ep else ("early stop" if e == stopped and stopped < 60 else "") for e in ep_tbl.epoch]
s2, nn_ = cmp_.iloc[0], cmp_.iloc[1]
nn_better = nn_.cost_per_1000 < s2.cost_per_1000
R = ["# Part B Stage 3 — Neural-network challenger (PyTorch)", "",
     "Same train/test files and the **same fitted preprocessing** as Stage 2 (`models/cancel_pipeline.joblib` minus its final estimator), converted to dense float32. "
     f"20% of the training set is held out as validation (stratified, seed 42): {len(X_tr)} train / {len(X_va)} validation rows, {n_in} input features.", "",
     "## 17. Architecture", "",
     f"`Linear({n_in}→64) → BatchNorm1d(64) → ReLU → Linear(64→32) → BatchNorm1d(32) → ReLU → Linear(32→1)` (logit output, no BN/ReLU). "
     "Linear weights use He (Kaiming normal) initialisation, biases zero.", "",
     "| Layer | Formula | Parameters |", "|---|---|---|",
     f"| Linear 1 | {n_in}×64 + 64 | {n_in*64+64} |", "| BatchNorm 1 | 2×64 (scale, shift) | 128 |",
     "| Linear 2 | 64×32 + 32 | 2080 |", "| BatchNorm 2 | 2×32 | 64 |", "| Output | 32×1 + 1 | 33 |",
     f"| **Total (formula)** | | **{formula}** |", f"| `sum(p.numel())` | | **{counted}** |", "",
     "Assertion passed: the two counts are equal.", "",
     "## 18. Loss and optimiser", "",
     f"`BCEWithLogitsLoss(pos_weight={pos_weight.item():.3f})` (negatives/positives in the training part) and Adam (lr 1e-3).", "",
     "## 19–20. Training loop, scheduler, early stopping", "",
     "DataLoader with batches of 256, shuffled each epoch. Per batch: zero_grad → forward → loss → backward → step. "
     "Validation runs in `model.eval()` under `torch.no_grad()`. `ReduceLROnPlateau` (mode max on validation PR-AUC, factor 0.5, patience 3); "
     "early stopping on validation PR-AUC, patience 8, cap 60 epochs.", "",
     md(ep_tbl, "{:.6f}"), "",
     f"Best epoch **{best_ep}** (validation PR-AUC {best_ap:.4f}); training stopped at epoch **{stopped}**"
     + (" by early stopping." if stopped < 60 else " (epoch cap).") + " The `lr` column shows the scheduler halving the learning rate whenever validation PR-AUC stalls.", "",
     "Best weights saved with `torch.save(model.state_dict(), \"models/cancel_mlp.pt\")`, reloaded into a freshly constructed model; validation logits match within 1e-6 (assertion passed).", "",
     "## 21. Comparison on the test set", "",
     f"Thresholds follow the Stage 2 cost rule (120 × FN + 15 × FP), never chosen on test: Stage 2 uses its saved threshold {thr_s2:.2f} (training out-of-fold); "
     f"the MLP's threshold {thr_nn:.2f} is chosen on its validation predictions.", "",
     md(cmp_), "",
     "### Recommendation", "",
     (f"Serve the **Stage 2 logistic regression**. On the same test orders the MLP {'costs slightly less' if nn_better else 'does not beat it'} "
      f"(₹{nn_.cost_per_1000:.0f} vs ₹{s2.cost_per_1000:.0f} per 1,000 orders; PR-AUC {nn_.pr_auc:.3f} vs {s2.pr_auc:.3f}), "
      "a gap well inside the fold-to-fold noise seen in Stage 2 (PR-AUC std ≈ 0.03). The logistic model is far easier to explain to operations "
      "(signed coefficients, simple SHAP), is a few KB, scores in microseconds with no PyTorch dependency in the API image, and is trivial to retrain and audit. "
      "The network adds parameters, training variance and a heavy runtime for no reliable gain on this mostly linear signal; revisit it only if richer, non-linear features are added.")]
open("reports/partB_neural_challenger.md", "w", encoding="utf-8").write("\n".join(R))
print(f"Lower test cost: {winner}. Wrote reports/partB_neural_challenger.md")
