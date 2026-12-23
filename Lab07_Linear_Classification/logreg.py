"""
logreg.py
---------
Binary logistic regression written from scratch in NumPy, plus the metrics
used in the lab (manual Sections 3.2 - 3.5 and 4).

    z = w^T x + b,   P(GENTLE TURN | x) = sigmoid(z)
    loss = mean binary cross-entropy + (lambda / 2) * ||w||^2
"""

import numpy as np


# ---------------------------------------------------------------- scaling
class StandardScaler:
    """Standardize with statistics from the TRAINING split only."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std > 0, std, 1.0)   # zero-variance feature -> scale 1
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_


# ---------------------------------------------------------------- helpers
def sigmoid(z):
    """Numerically stable sigmoid."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_from_logits(z, y):
    """Numerically stable mean BCE: max(z,0) - z*y + log(1 + exp(-|z|))."""
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


# ---------------------------------------------------------------- model
class LogisticRegressionGD:
    def __init__(self, lr=0.01, optimizer="sgd", batch_size=64, max_epochs=200,
                 l2=1e-4, patience=15, seed=0):
        self.lr, self.optimizer, self.batch_size = lr, optimizer, batch_size
        self.max_epochs, self.l2, self.patience, self.seed = max_epochs, l2, patience, seed

    # -- forward
    def decision_function(self, X):
        return X @ self.w + self.b

    def predict_proba(self, X):
        return sigmoid(self.decision_function(X))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def loss(self, X, y, include_l2=False):
        L = bce_from_logits(self.decision_function(X), y)
        if include_l2:
            L += 0.5 * self.l2 * float(self.w @ self.w)
        return L

    # -- training
    def fit(self, X, y, X_val, y_val, verbose=False):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.w = rng.normal(0.0, 0.01, size=d)      # small random init
        self.b = 0.0
        # Adam state
        mw, vw, mb, vb, step = np.zeros(d), np.zeros(d), 0.0, 0.0, 0
        b1, b2, eps = 0.9, 0.999, 1e-8
        bs = min(self.batch_size, n)

        hist = dict(epoch=[], train_loss=[], val_loss=[], train_acc=[], val_acc=[])
        best = dict(val_loss=np.inf, epoch=0, w=self.w.copy(), b=self.b)
        wait = 0
        self.stop_reason = f"reached max_epochs={self.max_epochs}"

        for epoch in range(1, self.max_epochs + 1):
            idx = rng.permutation(n)                  # shuffle training rows every epoch
            for start in range(0, n, bs):
                bi = idx[start:start + bs]
                Xb, yb = X[bi], y[bi]
                err = self.predict_proba(Xb) - yb     # dBCE/dz
                gw = Xb.T @ err / len(bi) + self.l2 * self.w
                gb = float(err.mean())
                if self.optimizer == "adam":
                    step += 1
                    mw = b1 * mw + (1 - b1) * gw; vw = b2 * vw + (1 - b2) * gw ** 2
                    mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb ** 2
                    mw_h = mw / (1 - b1 ** step); vw_h = vw / (1 - b2 ** step)
                    mb_h = mb / (1 - b1 ** step); vb_h = vb / (1 - b2 ** step)
                    self.w -= self.lr * mw_h / (np.sqrt(vw_h) + eps)
                    self.b -= self.lr * mb_h / (np.sqrt(vb_h) + eps)
                else:
                    self.w -= self.lr * gw
                    self.b -= self.lr * gb

            tr_l, va_l = self.loss(X, y), self.loss(X_val, y_val)
            hist["epoch"].append(epoch)
            hist["train_loss"].append(tr_l); hist["val_loss"].append(va_l)
            hist["train_acc"].append(float((self.predict(X) == y).mean()))
            hist["val_acc"].append(float((self.predict(X_val) == y_val).mean()))
            if verbose and (epoch == 1 or epoch % 10 == 0):
                print(f"  epoch {epoch:3d}  train BCE {tr_l:.4f}  val BCE {va_l:.4f}  "
                      f"val acc {hist['val_acc'][-1]:.3f}")

            if va_l < best["val_loss"] - 1e-6:
                best = dict(val_loss=va_l, epoch=epoch, w=self.w.copy(), b=self.b)
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    self.stop_reason = (f"early stopping: val loss did not improve for "
                                        f"{self.patience} epochs")
                    break

        # restore the lowest-validation-loss parameters
        self.w, self.b = best["w"], best["b"]
        self.best_epoch, self.epochs_run = best["epoch"], epoch
        self.history = hist
        return self


# ---------------------------------------------------------------- metrics
def confusion_matrix(y, yhat):
    """Rows = true label, columns = prediction. Label 1 = GENTLE TURN."""
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y, yhat):
        cm[t, p] += 1
    return cm


def classification_metrics(y, prob, threshold=0.5):
    yhat = (prob >= threshold).astype(int)
    cm = confusion_matrix(y, yhat)
    out = dict(accuracy=float((yhat == y).mean()), confusion=cm)
    for c, name in [(0, "straight"), (1, "turn")]:
        tp = cm[c, c]
        prec = tp / cm[:, c].sum() if cm[:, c].sum() else 0.0
        rec = tp / cm[c, :].sum() if cm[c, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[f"precision_{name}"], out[f"recall_{name}"], out[f"f1_{name}"] = prec, rec, f1
    out["roc_auc"] = roc_auc(y, prob)
    return out


def roc_curve(y, score):
    """ROC points (FPR, TPR) sweeping the threshold over all unique scores."""
    order = np.argsort(-score, kind="mergesort")
    s, yy = score[order], y[order]
    distinct = np.where(np.diff(s))[0]
    thr_idx = np.r_[distinct, len(yy) - 1]
    tps = np.cumsum(yy)[thr_idx]
    fps = (thr_idx + 1) - tps
    tpr = np.r_[0.0, tps / max(yy.sum(), 1)]
    fpr = np.r_[0.0, fps / max((1 - yy).sum(), 1)]
    return fpr, tpr, np.r_[np.inf, s[thr_idx]]


def roc_auc(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
