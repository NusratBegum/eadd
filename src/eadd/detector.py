# SPDX-FileCopyrightText: 2026 Nusrat Begum
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
"""Enhanced Adversarial Drift Detection (EADD).

EADD watches a stream of unlabelled rows of numerical features and raises an
alarm when the feature distribution P(X) changes. It is the detector of the
M.Sc. thesis "Enhanced Adversarial Drift Detection for MLOps Feature
Monitoring" (Mahidol University, 2026), with the settings of its final
evaluation. It has four parts:

1. Classifier two-sample test (C2ST): a LightGBM classifier tries to tell a
   reference window from the current window; its 5-fold out-of-fold AUC is
   the test statistic. A test runs only when the AUC is at least 0.7.
2. Reservoir reference: a uniform sample (Algorithm R) of every sample since
   the last alarm, so the reference does not move along with gradual or
   incremental drift.
3. History null: the null AUCs come from earlier windows of the same stream,
   so the test keeps the stream's normal variation, such as autocorrelation.
   The adaptive sequential permutation test (ASPT) stops drawing null
   windows once the decision is clear.
4. TreeSHAP ranking: after an alarm, the features that separate the two
   windows, ranked by their share of the mean absolute SHAP value.

"Adversarial" refers to the C2ST, where a classifier is trained to separate
the two windows; it has nothing to do with adversarial attacks.
"""

import time
from collections import deque
from typing import Dict, List, Optional

import lightgbm as lgb
import numpy as np
import shap
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


class EnhancedAdversarialDriftDetector:
    """Unsupervised feature drift detector for streams of numerical rows.

    Parameters
    ----------
    n_reference_samples : size of the reservoir reference window (500).
    n_current_samples : size of the current window, the newest samples (200).
    monitoring_frequency : samples between two checks (50).
    auc_threshold : smallest AUC that is tested (0.7).
    significance_level : alpha of the test (0.05).
    n_permutations : most null windows drawn per test (199).
    min_permutations : null windows drawn before ASPT may stop early (10).
    n_folds : cross-validation folds of every AUC (5).
    history_size : samples kept for the history null (5,000).
    history_stride : step between the starts of two null windows (10).
    seed : random seed; None uses the clock.
    """

    def __init__(
        self,
        n_reference_samples: int = 500,
        n_current_samples: int = 200,
        monitoring_frequency: int = 50,
        auc_threshold: float = 0.7,
        significance_level: float = 0.05,
        n_permutations: int = 199,
        min_permutations: int = 10,
        n_folds: int = 5,
        history_size: int = 5000,
        history_stride: int = 10,
        seed: Optional[int] = None,
    ):
        self.n_reference_samples = n_reference_samples
        self.n_current_samples = n_current_samples
        self.monitoring_frequency = monitoring_frequency
        self.auc_threshold = auc_threshold
        self.significance_level = significance_level
        self.n_permutations = n_permutations
        self.min_permutations = min_permutations
        self.n_folds = n_folds
        self.history_stride = history_stride
        self.seed = int(time.time()) if seed is None else int(seed)
        self.rng = np.random.default_rng(self.seed)
        # own generator for the test, so the reservoir does not depend on how many null windows were drawn
        self.perm_rng = np.random.default_rng(self.seed + 1)

        self.reference_window: List[np.ndarray] = []
        self.current_window: List[np.ndarray] = []
        self.history: deque = deque(maxlen=history_size)
        self.feature_names: Optional[List[str]] = None
        self.n_updates = 0
        self.samples_seen = 0  # since the last alarm
        self.steps_since_check = 0
        self.last_auc: Optional[float] = None  # AUC of the latest check
        self.last_report: Optional[Dict] = None  # the latest alarm

    def update(self, features: Dict[str, float]) -> bool:
        """Add one row ({feature_name: value}); return True when drift is detected."""
        if self.feature_names is None:
            self.feature_names = [str(k) for k in features]
        # the arrival time rides along as the last column, so it follows a sample through the reservoir
        x = np.append(np.fromiter(features.values(), dtype=float), self.n_updates)
        self.n_updates += 1
        self.samples_seen += 1
        self.steps_since_check += 1
        self.history.append(x)

        if len(self.reference_window) < self.n_reference_samples:
            self.reference_window.append(x)
            return False

        self.current_window.append(x)
        if len(self.current_window) > self.n_current_samples:
            # a sample enters the reservoir only after it leaves the current window
            oldest = self.current_window.pop(0)
            k = self.samples_seen - self.n_current_samples
            if self.rng.random() < self.n_reference_samples / k:
                self.reference_window[self.rng.integers(0, self.n_reference_samples)] = oldest

        if self.steps_since_check >= self.monitoring_frequency and len(self.current_window) >= self.n_current_samples:
            self.steps_since_check = 0
            return self._check()
        return False

    def _check(self) -> bool:
        ref = np.array(self.reference_window)[:, :-1]
        cur = np.array(self.current_window)[:, :-1]
        X = np.vstack([ref, cur])
        y = np.concatenate([np.zeros(len(ref)), np.ones(len(cur))])
        auc = self.last_auc = self._cv_auc(X, y, self.seed)
        if auc < self.auc_threshold:
            return False

        p_value, reject, draws = self._aspt(auc)
        if not reject:
            return False

        self.last_report = {
            "t": self.n_updates - 1,
            "auc": float(auc),
            "p_value": float(p_value),
            "null_draws": draws,
            "features": self._shap_ranking(X, y),
        }
        # restart: the current window becomes the new reference
        self.reference_window = list(self.current_window)
        self.history = deque(self.current_window, maxlen=self.history.maxlen)
        self.current_window = []
        self.samples_seen = len(self.reference_window)
        return True

    def _aspt(self, observed_auc: float):
        """History-null test with sequential stopping; returns (p, reject, draws)."""
        alpha = self.significance_level
        alpha_early, alpha_final = alpha / 3, 2 * alpha / 3  # split so the Type I error stays at most alpha
        n = self.n_current_samples
        past = np.array(self.history)[:-n]  # everything before the current window
        starts = np.arange(0, len(past) - n + 1, self.history_stride)
        starts = self.perm_rng.permutation(starts)[: self.n_permutations]
        ref = np.array(self.reference_window)
        exceed = 0
        for i, s in enumerate(starts, 1):
            w = past[s:][:n]
            r = ref[~np.isin(ref[:, -1], w[:, -1])]  # a null-window sample is not also a reference sample
            X = np.vstack([r[:, :-1], w[:, :-1]])
            y = np.concatenate([np.zeros(len(r)), np.ones(len(w))])
            exceed += self._cv_auc(X, y, int(self.perm_rng.integers(0, 2**31))) >= observed_auc
            if i < self.min_permutations or i == len(starts):
                continue
            if exceed == 0 and 1 / (i + 1) <= alpha_early:  # early reject
                return 1 / (i + 1), True, i
            if exceed / i > 2 * alpha:  # early accept
                return (exceed + 1) / (i + 1), False, i
        p = (exceed + 1) / (len(starts) + 1)
        return p, p <= alpha_final, len(starts)

    def _cv_auc(self, X: np.ndarray, y: np.ndarray, random_state: int) -> float:
        """Out-of-fold AUC of the window classifier."""
        folds = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=random_state)
        pred = np.zeros(len(y))
        for train, test in folds.split(X, y):
            clf = self._classifier()
            try:
                clf.fit(X[train], y[train])
                pred[test] = clf.predict_proba(X[test])[:, 1]
            except Exception:
                pred[test] = 0.5
        try:
            return roc_auc_score(y, pred)
        except ValueError:
            return 0.5

    def _shap_ranking(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Each feature's share (in %) of the mean absolute TreeSHAP value, largest first."""
        clf = self._classifier().fit(X, y)
        values = shap.TreeExplainer(clf).shap_values(X)
        if isinstance(values, list):
            values = values[1]
        if len(X) >= 100:
            self.rng.choice(len(X), 100, replace=False)  # keeps the random stream identical to the thesis runs
        s = np.abs(values).mean(axis=0)
        s = s / (s.sum() or 1.0)
        ranking = {name: float(v * 100) for name, v in zip(self.feature_names, s)}
        return dict(sorted(ranking.items(), key=lambda kv: kv[1], reverse=True))

    def _classifier(self):
        return lgb.LGBMClassifier(n_estimators=50, learning_rate=0.1, num_leaves=31,
                                  random_state=self.seed, n_jobs=1, verbose=-1)

    def get_last_report(self) -> Optional[Dict]:
        """The last alarm: sample index t, AUC, p-value, null windows drawn and the feature ranking."""
        return self.last_report


EADD = EnhancedAdversarialDriftDetector
