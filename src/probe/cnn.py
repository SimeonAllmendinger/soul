"""Convolutional probe over `[C, tau, position]`.

The architecture is fixed at roughly 6k parameters: two 3x3 convolution blocks with 16 and 32
channels, global pooling, and one linear head. The size is limited by the number of labeled
prompts (1,295 in the smallest class), since a larger network could memorise the training fold.
As for the signal classifiers, no hyperparameters are tuned per task.

The filters can learn local structure in (tau, position) that position-averaged curves do not
represent, e.g. a burst of flips at one point in time, entropy and Rényi-2 diverging late in a
block, or uncertainty concentrated at the start of the answer.

The class follows the sklearn interface (`fit(X, y)`, `predict_proba(X)`, `classes_`), so
`classify.scores` applies unchanged.

torch is imported in the constructor, so the package can be imported without it.
"""

from __future__ import annotations

import numpy as np


class CNN:
    """Two conv blocks, ~6k parameters, one softmax head."""

    name = "cnn"

    def __init__(self, *, epochs: int = 60, batch: int = 64, lr: float = 3e-3,
                 patience: int = 10, val_frac: float = 0.2, width: int = 16,
                 dropout: float = 0.3, seed: int = 0):
        try:
            import torch  # noqa: F401
        except ImportError as exc:                       # pragma: no cover - env-dependent
            raise ImportError(
                "the CNN probe needs torch (requirements.txt pins torch>=2.5); the stage-4 "
                "models in src/signals/classify.py do not."
            ) from exc
        self.epochs, self.batch, self.lr = epochs, batch, lr
        self.patience, self.val_frac = patience, val_frac
        self.width, self.dropout, self.seed = width, dropout, seed

    @staticmethod
    def _is_multilabel(y) -> bool:
        return np.asarray(y).ndim == 2

    def _build(self, channels: int, n_classes: int):
        import torch
        import torch.nn as nn

        class MeanMax(nn.Module):
            """Global mean and max over (tau, position), concatenated.

            The mean measures how strongly a filter responds overall, the maximum whether it
            responds anywhere. Together they capture both diffuse and localized patterns.
            """

            def forward(self, x):
                return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)

        w = self.width
        return nn.Sequential(
            nn.Conv2d(channels, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(),
            nn.MaxPool2d(2),
            MeanMax(), nn.Dropout(self.dropout), nn.Linear(4 * w, n_classes),
        )

    # --- sklearn interface ---

    def fit(self, X: np.ndarray, y):
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        # Limit torch to one thread. torch and the numpy/sklearn stack of anaconda each load
        # their own libomp; with both using several threads, a fit after `pipeline.build` in
        # the same process causes a segmentation fault (exit 139).
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.multilabel_ = self._is_multilabel(y)
        if self.multilabel_:
            self.classes_ = np.arange(y.shape[1])
            codes = y.astype(np.float32)
        else:
            self.classes_ = np.array(sorted(set(y.tolist())))
            codes = np.searchsorted(self.classes_, y).astype(np.int64)

        # Channel statistics from the training rows only, to avoid leakage from the test fold.
        self._mu = X.mean(axis=(0, 2, 3), keepdims=True)
        self._sd = X.std(axis=(0, 2, 3), keepdims=True) + 1e-6

        # Inner split of the training fold for early stopping; the test fold is not used.
        order = rng.permutation(len(X))
        n_val = max(int(self.val_frac * len(X)), 1)
        va, tr = order[:n_val], order[n_val:]
        if self.multilabel_:
            if min(codes[tr].sum(axis=0).min(), codes[va].sum(axis=0).min()) == 0:
                va = tr = order                          # a head lacks positives in one split
        elif len(set(codes[tr].tolist())) < len(self.classes_) or \
             len(set(codes[va].tolist())) < len(self.classes_):
            va = tr = order                              # too few items of a class to hold out

        def to_torch(rows):
            return (torch.from_numpy((X[rows] - self._mu) / self._sd),
                    torch.from_numpy(codes[rows]))

        xtr, ytr = to_torch(tr)
        xva, yva = to_torch(va)

        self._net = self._build(X.shape[1], len(self.classes_))
        if self.multilabel_:
            # One sigmoid per head. `pos_weight` is the ratio of negatives to positives,
            # corresponding to the class weights in the multiclass case.
            pos = codes[tr].sum(axis=0)
            loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
                (len(tr) - pos) / np.maximum(pos, 1), dtype=torch.float32))
        else:
            counts = np.bincount(codes[tr], minlength=len(self.classes_)).astype(float)
            weight = torch.tensor((counts.sum() / np.maximum(counts, 1)) / len(counts),
                                  dtype=torch.float32)
            loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(xtr, ytr), batch_size=self.batch, shuffle=True)

        best, best_state, waited = np.inf, None, 0
        for _ in range(self.epochs):
            self._net.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss_fn(self._net(xb), yb).backward()
                opt.step()
            self._net.eval()
            with torch.no_grad():
                val = float(loss_fn(self._net(xva), yva))
            if val < best - 1e-4:
                best, waited, best_state = val, 0, \
                    {k: v.clone() for k, v in self._net.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        if best_state is not None:
            self._net.load_state_dict(best_state)
        self._net.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        z = ((np.asarray(X, dtype=np.float32) - self._mu) / self._sd)
        with torch.no_grad():
            out = self._net(torch.from_numpy(z))
            return (torch.sigmoid(out) if self.multilabel_ else torch.softmax(out, dim=1)).numpy()

    def predict(self, X):
        p = self.predict_proba(X)
        return p > 0.5 if self.multilabel_ else self.classes_[p.argmax(1)]

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self._net.parameters())
