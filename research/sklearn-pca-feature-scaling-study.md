# PCA feature scaling: latent alignment and reconstruction tradeoffs

Independent reproducible study, 30 December 2026. Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0. Synthetic data only; no upstream defect or merge is claimed.

## Method and findings

Eight Gaussian features: three share a Gaussian latent factor, five are independent nuisance features. Vary latent variance ratio (0.1, 1, 4), magnify either group (3, 10, 100), and include baseline and uniform scaling. Fit one-component full-SVD PCA on 256 training points, before and after training-only standardization, and evaluate 1,024 held-out points, across 24 seeds. Executed 576 paired conditions, 1,152 PCA fits and 5,184 successful numerical controls.

Selected medians (latent R² is squared correlation between held-out component score and latent truth; raw-error fraction is raw reconstruction MSE relative to predicting the training mean):

| Ratio | Scaling | Raw R² | Standardized R² | Raw error fraction | Standardized error fraction |
|---:|---|---:|---:|---:|---:|
|0.1|None|0.142788|0.115131|0.861050|0.861603|
|0.1|Signal ×100|0.204629|0.115131|0.620420|0.783294|
|0.1|Nuisance ×100|0.000342|0.115131|0.803139|0.917713|
|1|None|0.746149|0.732208|0.641963|0.646079|
|1|Nuisance ×100|0.000343|0.732208|0.803150|0.999773|
|4|None|0.922995|0.916840|0.356056|0.358497|
|4|Nuisance ×10|0.000335|0.916840|0.808879|0.976732|
|4|Nuisance ×100|0.000346|0.916840|0.803185|1.001403|

For ratio 1 and nuisance ×100, standardized-scale held-out MSE was 0.899990 raw versus 0.768963 standardized. Standardization recovers the latent factor, but raw PCA better reconstructs magnified actual measurements. Standardized PCA's direction was invariant to positive feature rescaling; uniform scaling also preserved raw PCA's direction. These are distinct optimization objectives rather than a software defect. Weak meaningful signal magnification can favor raw PCA.

## Reproduction

```python
import numpy as np
import sklearn
import platform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from collections import defaultdict

print("python", platform.python_version(),
      "numpy", np.__version__, "sklearn", sklearn.__version__)
results = defaultdict(list)
ntrain, ntest, p = 256, 1024, 8
checks = models = 0
for ratio in [0.1, 1., 4.]:
    for seed in range(24):
        rng = np.random.default_rng(seed)
        z = rng.normal(size=ntrain + ntest)
        X = rng.normal(size=(ntrain + ntest, p))
        X[:, :3] += np.sqrt(ratio) * z[:, None]
        conditions = [("baseline", 1., np.ones(p))]
        for group in ["signal", "nuisance"]:
            for mag in [3., 10., 100.]:
                scale = np.ones(p)
                scale[:3] = mag if group == "signal" else 1
                scale[3:] = mag if group == "nuisance" else 1
                conditions.append((group, mag, scale))
        conditions.append(("global", 10., np.full(p, 10.)))
        ref_std = ref_raw = None
        for group, mag, scale in conditions:
            Y = X * scale
            train, test = Y[:ntrain], Y[ntrain:]
            ss = StandardScaler().fit(train)
            xtr, xte = ss.transform(train), ss.transform(test)
            raw = PCA(n_components=1, svd_solver="full").fit(train)
            std = PCA(n_components=1, svd_solver="full").fit(xtr)
            models += 2
            pred_tr = raw.inverse_transform(raw.transform(train))
            pred_te = raw.inverse_transform(raw.transform(test))
            pred_s_tr = ss.inverse_transform(std.inverse_transform(std.transform(xtr)))
            pred_s_te = ss.inverse_transform(std.inverse_transform(std.transform(xte)))
            def mse(a, b):
                return np.mean((a - b) ** 2)
            def r2(score):
                return np.corrcoef(score.ravel(), z[ntrain:])[0, 1] ** 2
            assert mse(train, pred_tr) <= mse(train, pred_s_tr) + 1e-9
            checks += 1
            assert mse(xtr, ss.transform(pred_s_tr)) <= mse(xtr, ss.transform(pred_tr)) + 1e-9
            checks += 1
            for obj, u in [(raw, train), (std, xtr)]:
                centered = u - u.mean(axis=0)
                vals, vecs = np.linalg.eigh(centered.T @ centered)
                assert np.isclose(abs(obj.components_[0] @ vecs[:, -1]), 1., atol=1e-10)
                checks += 1
                assert np.isclose(obj.explained_variance_[0], vals[-1] / (ntrain - 1), rtol=1e-10)
                checks += 1
                assert np.allclose(obj.transform(u).T @ (u - obj.inverse_transform(obj.transform(u))), 0, atol=1e-7)
                checks += 1
            r_raw, r_std = r2(raw.transform(test)), r2(std.transform(xte))
            m_raw, m_std = mse(xte, ss.transform(pred_te)), mse(xte, ss.transform(pred_s_te))
            baseline_error = mse(test, np.broadcast_to(train.mean(axis=0), test.shape))
            raw_m_raw, raw_m_std = mse(test, pred_te) / baseline_error, mse(test, pred_s_te) / baseline_error
            if group == "baseline":
                ref_std, ref_raw = std.components_.copy(), raw.components_.copy()
            else:
                assert np.allclose(abs(std.components_ @ ref_std.T), 1., atol=1e-10)
                checks += 1
                if group == "global":
                    assert np.allclose(abs(raw.components_ @ ref_raw.T), 1., atol=1e-10)
                    checks += 1
            results[(ratio, group, mag)].append((r_raw, r_std, m_raw, m_std, raw_m_raw, raw_m_std))
print("conditions", sum(len(a) for a in results.values()), "models", models, "assertions", checks)
print("latent R² raw/std; standardized MSE raw/std; raw-error fraction raw/std")
for key, data in results.items():
    print(key, " ".join(f"{v:.6f}" for v in np.median(data, axis=0)))
```

Expected summary: conditions 576, models 1152, assertions 5184.

Limitations: synthetic Gaussian one-factor data; no claim of universal advantage or real-world population estimates. Actual measurement units, multiple factors, non-Gaussian data and distribution shifts may alter the tradeoff. Use preprocessing and metrics appropriate for the scientific objective.
