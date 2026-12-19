# PhishGuard — URL-Based Phishing Detection

PhishGuard is a Flask web app that takes a URL and classifies it as phishing or legitimate using a `GradientBoostingClassifier` over 30 URL, page-content, WHOIS, and third-party lookup features. I built it as my final year project while learning machine learning, and it is a learning artifact — not something built for real-world deployment.

## What it does

- Flask web app: submit a URL, get a phishing/legitimate verdict with a confidence score.
- 30 features extracted from the URL: string features, page-fetch/DOM features, WHOIS features, and a few third-party lookups.
- Model: Gradient Boosting trained on an 80/20 split of 11,054 labelled URLs (8,843 train / 2,211 test).
- User accounts and detection history stored in SQLite (`user_data.db`).
- Per-feature breakdown shown alongside the verdict.

## Repository layout

| Path | What it is |
|---|---|
| `app.py` | Flask app: auth, `/IDS` prediction route, history, stats, and a scikit-learn compatibility shim for the pickle. |
| `feature.py` | `FeatureExtraction`: computes the 30 features per URL (includes live HTTP, WHOIS, and third-party calls). |
| `templates/` | Jinja2 templates for the UI (`index`, `login`, `home`, `ml`, `comparison`, `threat_intel`, `biotrapped_dashboard`, and others). |
| `model/model.pkl` | Served Gradient Boosting model (pickled with scikit-learn 1.0.1). |
| `phishing.csv` | Labelled training data: 11,054 rows, 30 features, `class ∈ {-1, +1}`. |
| `Phishing URL Detection.ipynb` | Notebook that loads `phishing.csv`, compares ten classifiers, and pickles the winner. |
| `requirements.txt` | Pinned runtime dependencies (Flask 3.1.3, scikit-learn 1.2.2, etc.). |
| `scripts/` | Reproducible checks: `evaluate_model.py`, `compare_models.py`, `test_features.py`. |
| `reports/` | JSON outputs from those scripts (evaluation metrics, model comparison, feature tests, route and smoke tests). |
| `AUDIT_FRESH.md` | Full independent audit with line-level evidence, reproductions, and ranked fixes. |
| `user_data.db` | SQLite database with seeded accounts, login attempts, and detection history. |

## How it works

1. Browser POSTs the URL to `/IDS` (`templates/ml.html`).
2. The `/IDS` handler in `app.py` calls `FeatureExtraction(url)` (`app.py:342`, `feature.py`).
3. `FeatureExtraction` fetches the page, parses the DOM, does a WHOIS lookup, and appends 30 feature values (`feature.py:25-73`).
4. `app.py` wraps the values in a NumPy array (`reshape(1, 30)`) and calls `gbc.predict_proba` (`app.py:343`, `app.py:368-370`).
5. The result is written to the SQLite `phishing_detections` table (`app.py:373-384`).
6. The verdict and per-feature breakdown are rendered in `templates/ml.html`.

## The pipeline

- **Training:** `Phishing URL Detection.ipynb` loads `phishing.csv`, trains ten classifiers, compares them, and pickles the winner to `pickle/model.pkl`.
- **Serving:** `app.py` loads `model/model.pkl` once at startup and serves predictions (`app.py:21-23`).
- The two halves share a feature contract (column order and the 30 `feature_names_in_` names) but not a shared feature-extraction module. The notebook never imports `feature.py`, and the two paths write/read different filenames. See Limitations.

## Measured numbers

| Metric | Value | Where it comes from |
|---|---|---|
| Default 80/20 split accuracy | **97.4%** (`0.9742`) | `reports/evaluation_results.json` → `evaluation_default_split.accuracy` |
| Same split, deduplicated retrain | **95.0%** (`0.9504`) | `reports/evaluation_results.json` → `dedup_retrain.test_accuracy` |
| 5-fold CV on deduplicated data | **94.9% ± 0.4%** (`0.9494 ± 0.0039`) | `reports/evaluation_results.json` → `cross_validation_dedup` |
| Duplicate overlap in the default split | **66.4%** of test rows also appear in training | `reports/evaluation_results.json` → `seen_vs_unseen.seen_pct` |
| Claimed in the UI | **99.2%** (hardcoded placeholder) | `templates/index.html`, `comparison.html`, `login.html` |

The defensible headline is **~95% on deduplicated data**; 97.4% is the default split with known duplicate leakage, and 99.2% is not supported by anything in the repo.

## What I got right

- Label mapping: `classes_` is `[-1, 1]`; `predict_proba[:, 0]` is the phishing probability and `[:, 1]` the legitimate probability, verified against the dataset labels and `reports/evaluation_results.json`.
- Feature order: the CSV header order matches `feature.py`'s append order, and the model records the 30 `feature_names_in_`. The app passes a plain NumPy array, so the match is positional rather than enforced.
- Ten-algorithm comparison in the notebook, with accuracy, F1, recall, and precision for each model.
- Per-feature breakdown in the UI gives visibility beyond a single verdict, though the Yes/No labels and colors do not match the dataset's `-1/0/1` encoding (see below).
- The served pickle reproduces the notebook's 97.42% test accuracy on the default split (`AUDIT_FRESH.md` §3.3).

## What I got wrong (post-hoc audit)

- **Train/serve skew is provable.** The notebook writes `pickle/model.pkl`; `app.py` reads `model/model.pkl`. Nothing bridges the two paths, and the served model came from a run whose script is not in the repo.
- **The training CSV was not produced by `feature.py`.** The notebook says the data was borrowed from Kaggle; the CSV's `HTTPS` column has 1,167 zeros, but `Hppts()` can only return `1` or `-1`. The training features came from a different implementation than the one used at inference.
- **Seven feature functions are demonstrably wrong:**
  - `UsingIp` calls `ipaddress` on the whole URL instead of the host, so a URL containing an IP is scored legitimate.
  - `HTTPSDomainURL` tests `'https' in self.domain`, but `domain` is the netloc and never contains the scheme, so it always returns `1`.
  - `SubDomains` counts dots across the entire URL, including path and query.
  - `shortUrl`'s regex `t\.co` matches inside `att.com`.
  - `InfoEmail`'s regex `[mail\(\)|mailto:]` is a character class, not alternation, so almost any text matches.
  - `AbnormalURL` compares a `str` to a WHOIS object, so it always returns `-1`.
  - `IframeRedirection` looks for the literal `<iframe>` and misses the normal case `<iframe src=...>`.
- **The UI claims 99.2% accuracy in six occurrences across `index.html`, `comparison.html`, and `login.html`.** The best held-out accuracy in the notebook is 97.4% (`reports/evaluation_results.json`: 0.9742). That figure is a static placeholder and should be removed or wired to a real metric.
- **The result page inverts the feature semantics.** `app.py:361-366` maps `1` to "Yes" and `0` to "safe" (green), while the dataset convention is `1 = legitimate`, `0 = suspicious`, `-1 = phishing`. The highlight panel communicates the opposite of what the model computed.
- **The comparison table mixes training and test metrics.** Accuracy and F1 are test values; Recall and Precision are training values (`storeResults` call sites).
- **The random split leaks duplicates.** The dataset has 5,205 exact duplicate rows, and 66.4% of test rows also appear in training; deduplicating and retraining drops held-out accuracy to 95.0%.
- **Security defects in the web layer** (details in `AUDIT_FRESH.md` §4.5): hardcoded Flask secret key, unauthenticated `/debug/users` dump, open redirect, unsalted SHA-256 password hashing, plaintext passwords written to `login_attempts`, default seeded accounts, debug mode on, no CSRF protection, and a committed `user_data.db` containing password hashes and plaintext login attempts.
- **Most live features collapse to `-1` ("phishing") when the network fails:** with HTTP, WHOIS, and search forced to fail, 20 of 30 features are `-1`, 0 are `0`, and 10 are `+1`.

## Limitations

- Not ready for real-world deployment: no automated test suite, Dockerfile, or CI. `requirements.txt` exists and pins the runtime dependencies.
- The pickle was created under scikit-learn 1.0.1 and is loaded under 1.2.2; a compatibility shim in `app.py:25-39` reconstructs the missing `_loss` attribute. Under newer scikit-learn the import/load fails, so the pinned version is required.
- The UI's accuracy claim does not match the evaluation.
- The training CSV producer is not in the repo, so train/serve skew cannot be measured, only proven.
- Feature extraction makes unbounded outbound requests and third-party calls (`requests.get` has no timeout), so a single URL can be slow or hang; measured live latency was 6–28 seconds per URL.
- The model leans heavily on one feature: `HTTPS` carries ~70% of feature importance. Three upstream signals (`WebsiteTraffic`, `PageRank`, `GoogleIndex`) are dead or unreliable at serving time.
- Pickle deserialisation is not safe; I would replace it with ONNX or skops.

## Reproducing the audit

Run from the repository root with the pinned environment installed:

```powershell
python scripts/evaluate_model.py   # writes reports/evaluation_results.json
python scripts/compare_models.py   # writes reports/model_comparison_results.json
python scripts/test_features.py    # writes reports/feature_tests_results.json
```

`AUDIT_FRESH.md` contains the full set of line-level findings, one-line reproductions, and ranked fixes. `reports/` also holds route-test, server-smoke, and live-probe results.

## What I'd do differently

- Put feature extraction in one shared module imported by both the notebook and the app, which kills train/serve skew.
- Fix the seven feature functions and retrain, reporting the new — possibly lower — accuracy honestly.
- Compute and display a real accuracy number from the evaluation instead of a hardcoded placeholder.
- Pin dependency versions and remove `warnings.filterwarnings('ignore')`; the `_loss` shim exists because versions were not pinned, and the filter hid the warning that would have caught the mismatch.
- Use a stratified split, cross-validation, a confusion matrix, and ROC-AUC instead of a single random 80/20 split.
- Remove `/debug/users`, move the secret to an environment variable, turn off debug mode, replace unsalted SHA-256 with a proper password hash, stop logging plaintext passwords, add CSRF protection, and remove the committed database from the repo.

## How to run

- Python 3.11.9, scikit-learn 1.2.2, Flask 3.1.3 (see `requirements.txt`).
- `pip install -r requirements.txt`
- `python app.py`
- Open <http://localhost:5000>

Run under the pinned scikit-learn version; the pickle does not load under newer releases.

## About this project

This was my final year project. I built it while learning ML for the first time. After finishing it, I audited it and wrote up the defects above — that audit is more instructive than the project itself. If you're reading this as a hiring manager: the project is a learning artifact, the audit is the signal.
