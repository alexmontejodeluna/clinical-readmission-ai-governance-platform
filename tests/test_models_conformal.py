"""Layer 2 tests: IRLS, FastBinnedGBT, convergent Platt/PAVA & Mondrian minority rescue."""

from __future__ import annotations

import numpy as np

from clinical_ai_platform.models.calibration import IsotonicPAVACalibrator, PlattCalibrator, roc_auc_score_np
from clinical_ai_platform.models.conformal import MarginalSplitConformal, MondrianSplitConformal
from clinical_ai_platform.models.gbt import FastBinnedGBTClassifier
from clinical_ai_platform.models.logistic import IRLSLogisticRegression, Standardizer


def _make_imbalanced(n: int = 5000, seed: int = 17) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    logits = -2.1 + 0.9 * X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 2]
    p = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, p).astype(int)
    return X, y


def test_irls_and_fast_binned_gbt_imbalanced() -> None:
    X, y = _make_imbalanced(4000)
    sc = Standardizer()
    irls = IRLSLogisticRegression(l2=3.0).fit(sc.fit_transform(X[:2600]), y[:2600])
    assert roc_auc_score_np(y[2600:], irls.predict_proba(sc.transform(X[2600:]))) > 0.72
    gbt = FastBinnedGBTClassifier(n_estimators=25, learning_rate=0.09, max_depth=3, min_samples_leaf=40).fit(X[:2600], y[:2600])
    assert roc_auc_score_np(y[2600:], gbt.predict_proba(X[2600:])) > 0.70


def test_convergent_platt_and_pava_calibrators() -> None:
    X, y = _make_imbalanced(3000, seed=29)
    # Test Platt on unscaled raw score too (must not diverge!)
    pl = PlattCalibrator().fit(X[:1500, 0] * 3.0 + 5.0, y[:1500])
    pp = pl.predict_proba(X[1500:, 0] * 3.0 + 5.0)
    assert np.all((pp > 0.0) & (pp < 1.0)) and float(np.mean(pp)) < 0.35

    sc = Standardizer()
    irls = IRLSLogisticRegression(l2=3.0).fit(sc.fit_transform(X[:1500]), y[:1500])
    p_ca = irls.predict_proba(sc.transform(X[1500:2200]))
    p_te = irls.predict_proba(sc.transform(X[2200:]))
    p_iso = IsotonicPAVACalibrator().fit(p_ca, y[1500:2200]).predict_proba(p_te)
    assert np.all((p_iso > 0.0) & (p_iso < 1.0))


def test_mondrian_rescues_minority_coverage() -> None:
    X, y = _make_imbalanced(6000, seed=37)
    sc = Standardizer()
    irls = IRLSLogisticRegression(l2=3.0).fit(sc.fit_transform(X[:2400]), y[:2400])
    p_ca = irls.predict_proba(sc.transform(X[2400:4200]))
    p_te = irls.predict_proba(sc.transform(X[4200:]))
    marg = MarginalSplitConformal(alpha=0.10).fit(p_ca, y[2400:4200]).evaluate(p_te, y[4200:])
    mond = MondrianSplitConformal(alpha=0.10).fit(p_ca, y[2400:4200]).evaluate(p_te, y[4200:])
    assert mond["readmit_y1_coverage"] > marg["readmit_y1_coverage"] + 0.25
    assert mond["empty_set_count"] == 0
