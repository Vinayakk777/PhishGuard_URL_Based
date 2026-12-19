# PhishGuard URL-Based — Independent Audit

**Scope.** This document audits the code in this repository, not the README. Every
claim below is either **[VERIFIED]** by reading the file or running the code,
**[INFERRED]** from verified evidence, or **[NOT VERIFIED]** because the repository
does not contain enough information to decide. Line numbers refer to the files as
they exist in this checkout.

**Method.** I read `app.py` (529 lines), `feature.py` (461 lines), both notebooks,
the ten templates, the three scripts under `scripts/`, and `reports/`. I loaded
`model/model.pkl` and reproduced its metrics, ran the feature extractor against
real URLs, read the login and debug routes, and queried `user_data.db` directly.

**Label conventions**

| Label | Meaning |
|---|---|
| **[VERIFIED]** | I read the cited line or executed the cited code and observed the result. |
| **[INFERRED]** | Follows from verified evidence but was not executed end-to-end. |
| **[NOT VERIFIED]** | The repository cannot confirm it; treat as unknown. |

---

## 1. What this project actually is

**[VERIFIED]** A Flask web application that takes a URL, computes 30 hand-engineered
features from live network calls, and runs a pre-trained scikit-learn
`GradientBoostingClassifier` to label the URL as phishing or legitimate. The entry
point is `app.py:324` (`/IDS`), the model is loaded once at `app.py:21`, and the
feature extractor is `FeatureExtraction` in `feature.py:14`.

**[VERIFIED]** The classifier was trained on `phishing.csv`: 11,054 rows, 30 feature
columns plus an `Index` and a `class` column, with `class ∈ {-1, +1}`
(`reports/evaluation_results.json:30-33`). Class balance is 6,157 legitimate /
4,897 phishing, i.e. 55.7% / 44.3% (`reports/evaluation_results.json:70-76`).

**[VERIFIED]** The served artifact is `model/model.pkl`, a 225,846-byte
`GradientBoostingClassifier` pickled with scikit-learn **1.0.1**
(`_sklearn_version` string embedded in the pickle). `requirements.txt:11` pins
**1.2.2**, a different version. Under the scikit-learn installed in this
environment (1.9.1), `python -c "import app"` fails with
`ModuleNotFoundError: No module named 'sklearn.ensemble._gb_losses'`
(`app.py:7`).

**[VERIFIED]** The training code lives in the notebooks, not in a `.py` script: the
complete run is `Phishing URL Detection.ipynb` (98 cells), and an earlier
`Phishing URL Detection_partial.ipynb` (28 cells) is also present. The complete
notebook reads `phishing.csv` in cell 4, splits 80/20 with `random_state=42` in
cell 19, trains ten classifiers, and pickles the Gradient Boosting model in cell 94.
There is no training script, no pipeline, and no dependency lock for the training
environment.

**[VERIFIED]** The repository also contains a second, unrelated subsystem: a
session-based login and "biotrapping" flow backed by `user_data.db` (tables
`users`, `login_attempts`, `phishing_detections`). This part is not documented in
the notebook and is where most of the security defects live.

**[VERIFIED]** The repository has no `tests/` directory, no `Dockerfile`, no
`.github/` CI configuration, and no `pickle/` directory (the notebook's output
path). `app - Copy.py` is a stale duplicate of `app.py`.

**[NOT VERIFIED]** The provenance of `phishing.csv`. Cell 4 only calls
`pd.read_csv("phishing.csv")`; no download, scrape, or generation code exists in
the repository. The notebook gives no source, license, or collection date for the
data.

---

## 2. Architecture: training vs. serving

The project has two pipelines that share the 30 feature names but almost nothing
else. The important structural fact is that **training features come from a static
CSV while serving features are recomputed from the live internet**.

```
TRAINING  (offline, notebook only)
  phishing.csv  (11,054 rows x 30 features + class)
        |  pandas.read_csv                              cell 4  (raw line 280)
        v
  X (30 cols), y = class                                cell 4
        |  train_test_split(test_size=0.2, random_state=42)
        |                                               cell 19 (raw line 1045)
        v
  8,843 train  /  2,211 test
        |  10 classifiers: LR, KNN, SVM, NB, DT, RF, GBM, CatBoost, XGB, MLP
        v
  GradientBoostingClassifier(loss=deviance, learning_rate=0.7,
                             max_depth=4, n_estimators=100)
        |  pickle.dump(gbc, open('pickle/model.pkl','wb'))
        |                                               cell 94 (raw line 13454)
        v
  pickle/model.pkl  --[no code in repo copies this]-->  model/model.pkl
                                                         (225,846 B, sklearn 1.0.1)

SERVING  (Flask)
  browser --POST /IDS--> app.IDS()                        app.py:324
                              |
                              v
                    FeatureExtraction(url)                feature.py:16
                              |
        +---------------------+----------------------+
        |  9 live network calls, each wrapped in try/except:
        |    requests.get(url)                          feature.py:26  (no timeout)
        |    whois.whois(domain)                        feature.py:38
        |    data.alexa.com  (dead endpoint)            feature.py:396
        |    checkpagerank.net                          feature.py:407
        |    googlesearch.search(url, 5)                feature.py:421
        +---------------------+----------------------+
                              v
                    30-element list, order fixed at feature.py:42-73
                              |
                              v
              gbc.predict_proba(x)                        app.py:368-370
                              |
                              v
              P(class=+1) < 0.5 ? "Suspicious" : "Safe"   app.py:377, 389
                              |
              +---------------+---------------+
              v                               v
        ml.html result                 INSERT INTO phishing_detections
                                       app.py:378-381
```

**[VERIFIED]** The 30-element order produced by `FeatureExtraction.__init__`
(`feature.py:42-73`) is exactly the order of the model's `feature_names_in_`
(`reports/evaluation_results.json:35-66`). I loaded the model and compared the
lists element by element; they match. This is the one part of the train/serve
contract that is correct.

**[VERIFIED]** The label mapping in the app is also correct:
`model.classes_ == [-1, 1]`, so `predict_proba(x)[0,0]` is P(phishing) and
`[0,1]` is P(legitimate) (`app.py:369-370`). The threshold is `0.5` on
P(legitimate) (`app.py:389`).

**[INFERRED]** The two pipelines are coupled by convention only: the notebook must
produce a model whose 30 inputs match `feature.py`'s output order, and nothing
enforces this at build or test time. There is no schema, no feature-name check at
load time, and no test that the served model accepts the extractor's output.

---

## 3. Genuine strengths

These are real, and they are the parts worth defending in an interview.

1. **[VERIFIED]** The extraction layer is separated from the web layer. All
   feature logic is in `feature.py`; `app.py` only orchestrates
   (`app.py:342-343`). That makes the feature code testable in isolation, and
   `scripts/test_features.py` (103 lines) does exercise it.

2. **[VERIFIED]** The feature order matches the model exactly, as shown above.
   This is a common source of silent bugs in projects like this, and it is not
   present here.

3. **[VERIFIED]** The served artifact reproduces its reported score. I loaded
   `model/model.pkl` under scikit-learn 1.0.1 and got **0.9742198** test accuracy on
   the default split, matching `reports/evaluation_results.json:93`
   (`0.9742198100407056`) to the digit. The artifact is not a different model from
   the one that was evaluated.

4. **[VERIFIED]** The evaluation is more thorough than the application. `scripts/
   evaluate_model.py` (314 lines) reports accuracy, balanced accuracy, per-class
   precision/recall/F1, ROC-AUC, PR-AUC, log-loss, Brier score, MCC, Cohen's kappa,
   a full confusion matrix, a threshold sweep, a seen-vs-unseen split, a
   deduplicated retrain, and 5-fold cross-validation
   (`reports/evaluation_results.json:90-492`). Most portfolio projects stop at
   `accuracy_score`.

5. **[VERIFIED]** The evaluation script reports the duplicate-row problem rather
   than hiding it: `seen_pct = 66.35` (`reports/evaluation_results.json:158`), and
   it separately reports a deduplicated retrain at 0.9504 test accuracy
   (`:405`) and 0.9494 ± 0.0039 5-fold CV (`:429-430`). That is honest measurement.

6. **[VERIFIED]** Dependencies are pinned to exact versions
   (`requirements.txt:7-16`), including Flask, Werkzeug, numpy, pandas,
   scikit-learn, beautifulsoup4, requests, googlesearch-python, python-whois, and
   python-dateutil.

7. **[VERIFIED]** The scikit-learn compatibility shim at `app.py:25-39` is a
   correct fix for the pinned environment. I downloaded the 1.2.2 wheel and
   confirmed that `sklearn/ensemble/_gb_losses.py` still contains
   `BinomialDeviance`, `MultinomialDeviance`, `LOSS_FUNCTIONS`, and
   `__init__(self, n_classes)` — the exact names and signature the shim assumes.
   The shim is fragile (it depends on a private module) but not wrong for 1.2.2.

8. **[VERIFIED]** The UI is complete and internally consistent: a 481-line
   `templates/base.html`, plus `index`, `login`, `home`, `ml`, `comparison`,
   `threat_intel`, `fake_login`, and `biotrapped_dashboard` templates. The end-to-end
   flow (form → features → prediction → result page) works when the dependencies
   are installed.

---

## 4. Defects, with one-line reproductions

Each item has a `Repro:` line. Unless stated otherwise, the defect was executed,
not inferred.

### 4.1 Data and evaluation

**D1. The headline "99.2%" is not supported by anything in the repository.**
**[VERIFIED]** The notebook's own comparison table tops out at **0.974** for
Gradient Boosting (cell 89), and the Gradient Boosting test accuracy printed in
cell 64 is `0.974`. The string `99.2` appears six times in the templates:
`templates/index.html:25`, `templates/index.html:152`,
`templates/comparison.html:19`, `templates/comparison.html:63`,
`templates/comparison.html:138`, `templates/login.html:121`.
*Repro:* `grep -n "99.2" templates/*.html` → six hits; notebook cell 89 shows
`0.974` as the maximum. No `0.992` appears anywhere in the notebook outputs.

**D2. The default split leaks duplicates, and the headline number uses that split.**
**[VERIFIED]** The dataset contains **5,205 exact duplicate rows**
(`reports/evaluation_results.json:79`) and 5,269 duplicate rows across all columns
(`:80`); only 5,785 of 11,054 feature vectors are unique (`:78`). The default
train/test split is not deduplicated, so **66.35% of test rows also appear in
training** (`:158`).
*Repro:* `python scripts/evaluate_model.py` → `seen_pct: 66.35006784260516`.

**D3. The leakage is real but does not materially inflate this particular score —
the honest number is ~95%, not 97.4% or 99.2%.** **[VERIFIED]** On the same split,
seen rows score 0.9741 and unseen rows score 0.9745
(`reports/evaluation_results.json:159,161`), so duplicate overlap is not what
produces 97.4%. The deduplicated retrain is **0.9504** test accuracy (`:405`) and
**0.9494 ± 0.0039** over 5 folds (`:429-430`). The defensible headline is therefore
**≈95% on deduplicated data**, with the 97.4% figure labeled as "default split,
known duplicate leakage".
*Repro:* `python scripts/evaluate_model.py` → `dedup_retrain.test_accuracy:
0.9504273504273504` and `cross_validation_dedup.accuracy.mean: 0.9493932281956233`.

**D4. The model is near-deterministic and effectively uncalibrated.**
**[VERIFIED]** Probability outputs saturate:
`[−1]*30 → P(legit)=0.0000`; `[0]*30 → P(legit)=0.0001`;
`[+1]*30 → P(legit)=1.0000`; live `google.com` and `github.com` → `P(legit)=1.0000`.
There is no meaningful middle range, so the displayed "safety score" is not a
calibrated probability. *Repro:* load `model/model.pkl`, call
`predict_proba` on those vectors.

**D5. One feature dominates: HTTPS carries ~70% of the model's importance.**
**[VERIFIED]** `HTTPS` importance is **0.6966**; the next is `AnchorURL` at 0.1322
(`reports/evaluation_results.json:279-284`). In the training data, HTTPS `+1` has an
11.1% phishing rate, HTTPS `0` has 98.2%, and HTTPS `−1` has 85.8% (computed from
`phishing.csv`, `HTTPS` column; repro D). A one-line rule
"phishing iff HTTPS != 1" scores **88.9%** accuracy on the full dataset. This means
the model is largely a TLS-presence detector, which is a weak and easily evaded
signal for modern phishing.
*Repro:* group `phishing.csv` by the `HTTPS` column and compute
`(class == -1).mean()` per group.

**D6. The extractor can never emit the HTTPS value `0`, though 1,167 training rows
(10.6%) are `0` and 98.2% of those are phishing.** **[VERIFIED]**
`Hppts()` returns only `1` (scheme contains `https`) or `-1` (`feature.py:136-143`).
`reports/evaluation_results.json:88` records `https_zero_rows: 1167`. The `0`
bucket is therefore unreachable at serving time. *Repro:*
`FeatureExtraction("http://x.com").Hppts()` → `-1`; the extractor has no branch
that returns `0`.

**D7. No class weighting is used, but this is not a real problem here.**
**[VERIFIED]** The classes are 55.7% / 44.3% (`reports/evaluation_results.json:70-76`),
so imbalance is mild; balanced accuracy (0.9723, `:94`) is close to raw accuracy.
I list this only to close the question — it is not a defect, so it has no repro.

### 4.2 Feature-extraction bugs (seven functions)

All seven were executed in isolation against fixed inputs. The extractor's
convention (matching the dataset) is `1 = legitimate`, `0 = suspicious`,
`−1 = phishing`.

| # | Function | Lines | Input | Returns | Should be |
|---|---|---|---|---|---|
| 1 | `UsingIp` | `feature.py:76-81` | `http://122.166.50.118/x` | `1` | `−1` |
| 2 | `shortUrl` | `feature.py:92-102` | `https://www.att.com/` | `−1` | `1` |
| 3 | `SubDomains` | `feature.py:127-133` | `https://a.com/p.html?x=1.2.3` | `−1` | `1` |
| 4 | `HTTPSDomainURL` | `feature.py:191-197` | `https://example.com/` and `http://example.com/` | `1`, `1` | not constant |
| 5 | `InfoEmail` | `feature.py:306-312` | text `hello world no email` | `−1` | `1` |
| 6 | `AbnormalURL` | `feature.py:315-321` | text `<html>hello</html>` | `−1` | `1` |
| 7 | `IframeRedirection` | `feature.py:363-369` | `<iframe src="x"></iframe>` | `1` | `−1` |

- **D8. `UsingIp` checks the whole URL string as an IP literal.** `ipaddress.
  ip_address(self.url)` only succeeds for a bare address, so a real URL that
  contains an IP is scored legitimate (`feature.py:76-81`).
  *Repro:* `FeatureExtraction("http://122.166.50.118/x").UsingIp()` → `1`.

- **D9. `shortUrl` uses an unanchored regex over the full URL.** `att.com` contains
  the substring `t.co`, which matches the `t\.co` alternative, so a legitimate
  domain is flagged as a shortener (`feature.py:92-102`).
  *Repro:* `FeatureExtraction("https://www.att.com/").shortUrl()` → `−1`.

- **D10. `SubDomains` counts dots in the entire URL, including path and query.**
  `https://a.com/p.html?x=1.2.3` has four dots (one in the host, three in the
  path/query), so a one-subdomain site is scored as if it had many
  (`feature.py:127-133`).
  *Repro:* `FeatureExtraction("https://a.com/p.html?x=1.2.3").SubDomains()` → `−1`.

- **D11. `HTTPSDomainURL` tests `'https' in self.domain`, but `self.domain` is the
  netloc (`example.com`), which never contains the literal `https`.** It therefore
  returns `1` for every normal URL, including plain HTTP, making it a constant
  feature (`feature.py:191-197`; `self.domain` is set at `feature.py:33`). The
  scheme check it appears to intend is already done by `Hppts()`.
  *Repro:* both `https://example.com/` and `http://example.com/` return `1`.

- **D12. `InfoEmail`'s regex is a character class, not an alternation.**
  `[mail\(\)|mailto:]` matches any single character from `m, a, i, l, t, o, (,
  ), |, :`, so almost any English text matches and the function returns `−1` for
  nearly every page (`feature.py:306-312`). In live tests it was `−1` for
  `google.com`, `github.com`, and `neverssl.com`.
  *Repro:* `FeatureExtraction(..., text="hello world no email").InfoEmail()` → `−1`.

- **D13. `AbnormalURL` compares the page HTML to the `whois` object.** A non-empty
  HTML string can never equal a whois object, so the function returns `−1` for any
  page with content (`feature.py:315-321`). It was `−1` for all three live test
  URLs.
  *Repro:* `FeatureExtraction(..., text="<html>hello</html>").AbnormalURL()` → `−1`.

- **D14. `IframeRedirection` looks for the literal string `<iframe>`.** Any iframe
  with attributes (`<iframe src=...>`, the normal case) is missed
  (`feature.py:363-369`).
  *Repro:* text `<iframe src="x"></iframe>` → `1`.

**D15. The result page inverts the feature semantics.** **[VERIFIED]**
`app.py:361-366` sets `'value': 'Yes' if value == 1` and `'safe': value == 0`, but
the dataset convention is `1 = legitimate`, `0 = suspicious`, `−1 = phishing`. The
template then colors `safe` features green and the rest red
(`templates/ml.html:72-77`). A legitimate `UsingIp = 1` is therefore shown as
"Yes" and red; a suspicious `0` is shown as green. The "explainability" panel
communicates the opposite of what the model computed.
*Repro:* run `/IDS` on `https://google.com` and compare the colored rows to the
printed feature values.

### 4.3 Train/serve mismatch

**D16. With every network lookup failing, 20 of 30 features fall back to `−1`
(phishing).** **[VERIFIED]** With `requests.get`, `whois.whois`, and `search` all
forced to raise, `FeatureExtraction("https://example.com").getFeaturesList()`
returns a vector with 20 `−1`s, 0 zeros, and 10 `+1`s.
*Repro:* appendix G; it prints `20 0 10`.

**D17. Several upstream services are dead or unreliable.** **[VERIFIED]**
`data.alexa.com` refused the connection during the audit, so `WebsiteTraffic`
returned `−1` in the live test (`feature.py:396-402`). `checkpagerank.net`
returned a 200 HTML page without the expected `div.prnew`, so `PageRank` also fell
through to `−1` (`feature.py:407-416`). The Google search stub returned no results,
so `GoogleIndex` was `−1` (`feature.py:419-426`). In the live vectors, indices 25,
26, and 27 (`WebsiteTraffic`, `PageRank`, `GoogleIndex`) were `−1` for `google.com`,
`github.com`, and `neverssl.com`.
*Repro:* `requests.get("http://data.alexa.com/data?cli=10&dat=s&url=https://www.google.com/")`
→ `ConnectionError`; `BeautifulSoup(requests.get("https://www.checkpagerank.net/index.php",
params={"name":"google.com"}).text, "html.parser").find("div", class_="prnew")` → `None`.

**D18. The HTTP fetch has no timeout.** **[VERIFIED]** `requests.get(url)` at
`feature.py:26` passes no `timeout`, and the Alexa and PageRank fetches do the same
(`feature.py:396,407`). Measured serving latency was **6.62 s** for
`google.com`, **5.99 s** for `github.com`, and **28.48 s** for `neverssl.com`.
A slow URL blocks the Flask worker for the duration.
*Repro:* time `FeatureExtraction("http://neverssl.com").getFeaturesList()`.

**D19. The failure mode is asymmetric: most exceptions are encoded as `−1`, i.e.
"unknown" is treated as "malicious".** **[INFERRED]** This follows from the
`except: return -1` pattern in most functions (e.g. `feature.py:188, 197, 303,
312, 321, 426`), while a few exceptions return `+1` instead (`UsingIp` at
`feature.py:81`, `Hppts` at `feature.py:143`). The live test shows the effect
empirically: the benign, deliberately-plain-HTTP site `http://neverssl.com` was
scored **P(phishing)=0.9904 → "SUSPICIOUS"**, while `google.com` and
`github.com` scored `P(legit)=1.0000`. Some of that gap is legitimate (the site
really is HTTP), but the score is saturated; the UI renders the complement as a
"safety score" of 0.96%, so the same number is presented as near-certain phishing
without being a calibrated probability. *Repro:* the live-test script in the
appendix.

**D20. Two hard imports make the module fail if optional packages are absent.**
**[VERIFIED]** `feature.py:7-8` imports `googlesearch` and `whois` at module load.
If either is missing, `import feature` raises and the app cannot start. Both were
missing in this environment (`ModuleNotFoundError: No module named 'googlesearch'`,
then `'whois'`). *Repro:* `python -c "import feature"` in a clean environment.

### 4.4 Reproducibility and packaging

**D21. The notebook writes to a directory the app does not read.**
**[VERIFIED]** Cell 94 saves `pickle/model.pkl` (raw line 13454); the app reads
`model/model.pkl` (`app.py:21`). The `pickle/` directory does not exist in the
repository. Running the notebook does not produce the served artifact at the
served path. *Repro:* `ls pickle` → not found; `ls model/model.pkl` → present.

**D22. The artifact's scikit-learn version does not match the pinned version.**
**[VERIFIED]** `model/model.pkl` embeds `_sklearn_version = 1.0.1`;
`requirements.txt:11` pins `scikit-learn==1.2.2`. Under the installed 1.9.1,
`import app` fails at `app.py:7`. The shim at `app.py:25-39` bridges the
`loss_`→`_loss` rename for 1.2.2, but it depends on a private module
(`sklearn.ensemble._gb_losses`) that later releases removed.
*Repro:* `python -c "import app"` → `ModuleNotFoundError: No module named
'sklearn.ensemble._gb_losses'`.

**D23. `app - Copy.py` is a stale duplicate.** **[VERIFIED]** A `difflib` diff
shows it differs from `app.py` mainly by the missing `_gb_losses` import and the
missing `_loss` shim (`app.py:7,25-39`). It is dead code and a second, inconsistent
copy of the app. *Repro:* diff the two files (appendix).

**D24. No tests, CI, or container.** **[VERIFIED]** `tests/`, `.github/`, and
`Dockerfile` are all absent. The only executable checks are the ad-hoc scripts in
`scripts/`.
*Repro:* `Test-Path tests,.github,Dockerfile` → all `False`.

**D25. The pinned environment cannot regenerate the artifact.** **[VERIFIED]**
The training environment used scikit-learn 1.0.1, but `requirements.txt` pins
1.2.2. Retraining under 1.2.2 produces a different pickle version, and because the
GBM's `random_state` is `null` (`reports/evaluation_results.json:23`) the trees are
not guaranteed to be reproducible. There is also no lockfile for the notebook
kernel; the only fixed seed is the split's `random_state=42` (cell 19).
*Repro:* compare `_sklearn_version` in the pickle to `requirements.txt:11`.

### 4.5 Web security

**D26. Hardcoded Flask secret key.** **[VERIFIED]** `app.secret_key =
'your_secret_key_here'` (`app.py:42`). Anyone with the source can forge session
cookies. *Repro:* read line 42.

**D27. Unauthenticated user dump.** **[VERIFIED]** `GET /debug/users` has no
login check and returns `(name, password_hash)` for every user
(`app.py:519-526`). *Repro:* start the app and request `/debug/users` without a
session; it returns the JSON array.

**D28. Open redirect.** **[VERIFIED]** `POST /redirect-to-url` takes `url` from the
form and calls `redirect(url)` with no allowlist (`app.py:459-465`). Any logged-in
user can be sent to an arbitrary external site. *Repro:* `POST /redirect-to-url`
with `url=https://example.org`.

**D29. Unsalted SHA-256 password hashing.** **[VERIFIED]** `hash_password` returns
`hashlib.sha256(password.encode()).hexdigest()` with no salt and no work factor
(`app.py:116-117`). *Repro:* the committed database confirms it:
`SHA-256("123") = a665a459...` is user 1's stored hash, and `SHA-256("12345") =
5994471a...` is users 2 and 3's hash.

**D30. Plaintext passwords are written to `login_attempts`.**
**[VERIFIED]** `log_login_attempt` inserts the raw `password` value
(`app.py:123-126`). The committed `user_data.db` contains 30 such rows, including
literal `12dsfddsfdsds3` and `123wdewdew`. *Repro:* query
`SELECT id, username, password FROM login_attempts`.

**D31. Debug mode is on.** **[VERIFIED]** `app.run(debug=True, use_reloader=False)`
(`app.py:529`). The Werkzeug debugger can execute code if exposed and is not safe
outside a development machine. *Repro:* read line 529.

**D32. Default accounts with known passwords.** **[VERIFIED]** The seed inserts
`admin` / `admin123` and `john` / `password123` (`app.py:103-106`). The committed
database also contains users whose hashes match short numeric passwords (`123`,
`12345`), as shown in D29. *Repro:* `hash_password('admin123')` equals the seeded
admin hash.

**D33. No CSRF protection.** **[VERIFIED]** There is no Flask-WTF dependency and no
`csrf` or `csrf_token` string anywhere in `app.py`, `requirements.txt`, or the
templates. The POST forms are `templates/login.html:67,85` (`/userlog`,
`/userreg`), `templates/ml.html:20,51` (`/IDS`, `/redirect-to-url`),
`templates/index.html:83,103`, and `templates/fake_login.html:141`.
*Repro:* `grep -ri csrf app.py requirements.txt templates/` → no matches.

**D34. Client IP is taken from `X-Forwarded-For`.** **[VERIFIED]** `get_client_info`
prefers `HTTP_X_FORWARDED_FOR` over `request.remote_addr` (`app.py:131-134`). A
client can spoof the logged IP unless a trusted proxy strips the header. Whether
that is exploitable depends on deployment, hence the code-level claim only.
*Repro:* send `X-Forwarded-For: 1.2.3.4` and observe the stored `ip_address`.

**D35. The committed database is itself a leak.** **[VERIFIED]** `user_data.db`
contains six user rows with password hashes and 30 login-attempt rows with
plaintext passwords (`user_data.db`, tables `users` and `login_attempts`).
Regardless of the app code, shipping this file in the repository exposes
credentials. *Repro:* `sqlite3 user_data.db "SELECT * FROM users"`.

### 4.6 Notebook quality

**D36. `storeResults` mixes test and training metrics in every call.**
**[VERIFIED]** The helper (`cell 21`) stores `(accuracy, f1, recall, precision)`.
Every call passes test accuracy and test F1 but **training** recall and
**training** precision: cells 27, 34, 40, 46, 53, 60, 68, 76, 81, 86. The
comparison table's Recall and Precision columns are therefore training metrics,
not test metrics. *Repro:* read the calls; e.g. cell 27 passes
`acc_test_log, f1_score_test_log, recall_score_train_log, precision_score_train_log`.

**D37. The Naive Bayes row is degenerate and uncommented.**
**[VERIFIED]** Naive Bayes scores 0.605 accuracy and 0.997 precision in the
comparison table (cell 89); cell 44 shows the test accuracy is 0.605, barely above
the 0.5586 majority-class baseline (`reports/evaluation_results.json:95`). That is
the signature of a classifier that predicts almost everything as one class, and it
is included in the table with no note.
*Repro:* cell 44 output and cell 89 table.

**D38. CatBoost is trained but omitted from the comparison script.**
**[VERIFIED]** The notebook trains CatBoost (cells 72-74) but
`scripts/compare_models.py:3` says it is omitted because it is not installed. The
two comparison artifacts therefore cover different model sets.
*Repro:* compare cell 89's ten rows with `scripts/compare_models.py`'s
`MODELS`/grid.

---

## 5. Honest verdict

This is a working student/portfolio project: the Flask flow runs end to end, the
model is real, the feature order is correct, and the evaluation script is more
honest than the marketing pages that wrap it. The detection story does not hold up:
the 99.2% figure is unsupported (the best measured test accuracy is 0.974, and the
deduplicated number is 0.950), seven of the thirty feature functions are wrong or
constant, the model leans ~70% on the single `HTTPS` feature and flags a benign
HTTP site as 99% phishing, and the served pickle does not match the pinned
environment. Treat it as a learning artifact and a demo, not as a security
product; the defensible claim is "about 95% on deduplicated data, with known
feature and serving limitations."

---

## 6. Ranked fixes

Ordered by impact divided by effort. Effort is a rough estimate for one developer.

| # | Fix | Effort | Why |
|---|---|---|---|
| 1 | Replace every "99.2%" with the measured 0.950 (dedup) or 0.974 (default split, labeled as leaked). | 1 hour | Credibility; the current claim is contradicted by the repo's own notebook. |
| 2 | Remove `/debug/users`, move the secret to an env var, set `debug=False`, delete the default accounts, stop logging plaintext passwords, add CSRF. | 1–2 days | The app is trivially exploitable today (D26–D35). |
| 3 | Fix the seven feature functions (`UsingIp`, `shortUrl`, `SubDomains`, `HTTPSDomainURL`, `InfoEmail`, `AbnormalURL`, `IframeRedirection`) and add one assertion per function. | 2–3 days | Three features are constant at serving time; four are conditionally wrong. |
| 4 | Replace the dead network features (Alexa, checkpagerank, googlesearch) with deterministic or offline signals, or make them return `0` ("unknown") and document the choice. | 1–2 weeks | 20/30 features collapse to `−1` when the network fails (D16–D19). |
| 5 | Add request timeouts and run extraction off the request thread; cache per-domain results. | 2–3 days | Measured 6–28 s blocking latency per URL (D18). |
| 6 | Make the artifact reproducible: save from the notebook to `model/`, pin the training scikit-learn version (or retrain under 1.2.2), and add a load-and-predict smoke test. | 1 day | `pickle/` vs `model/` mismatch and 1.0.1 vs 1.2.2 skew (D21–D25). |
| 7 | Fix `storeResults` so all four columns are test metrics, and rerun the table. | 1 hour | The current comparison table mixes splits (D36). |
| 8 | Ablate `HTTPS`: retrain without it, or add HTTPS-enabled phishing samples, and report both scores. | ~1 week | The model is largely a TLS-presence detector (D5–D6). |
| 9 | Delete `app - Copy.py`, add a `tests/` directory and a CI job, and write a README with the real numbers. | 1 day | Removes dead code and locks in the fixes (D23–D24). |

---

## Appendix: exact reproductions

Run from the repository root. Python 3.11 is the default `python`; Python 3.9
(`C:\Users\Admin\AppData\Local\Programs\Python\Python39\python.exe`) has
scikit-learn 1.0.1 and can load the served pickle. Python 3.11 has 1.9.1 and
cannot import `app.py`.

**A. Prove the app fails under the installed scikit-learn**

```powershell
python -c "import app"
# ModuleNotFoundError: No module named 'sklearn.ensemble._gb_losses'
```

**B. Load the served model and reproduce its metrics (Python 3.9)**

```python
import csv, pickle, numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

model = pickle.load(open("model/model.pkl", "rb"))
print(model.classes_)            # [-1  1]
print(model.n_features_in_)      # 30

rows = list(csv.reader(open("phishing.csv", encoding="utf-8")))
X = np.array([[float(v) for v in r[1:31]] for r in rows[1:]])
y = np.array([int(r[31]) for r in rows[1:]])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
print("accuracy", (model.predict(Xte) == yte).mean())   # 0.9742198...
print(confusion_matrix(yte, model.predict(Xte), labels=[-1, 1]))
# [[933  43]
#  [ 14 1221]]
```

**C. Reproduce the seven feature bugs (Python 3.11, packages stubbed)**

```python
import sys, types, warnings
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")
gs = types.ModuleType("googlesearch"); gs.search = lambda *a, **k: []
sys.modules["googlesearch"] = gs
wh = types.ModuleType("whois"); wh.whois = lambda *a, **k: {}
sys.modules["whois"] = wh
from feature import FeatureExtraction

def bare(url, domain="", text=""):
    o = object.__new__(FeatureExtraction)
    o.url, o.domain = url, domain
    o.response = type("R", (), {"text": text, "history": []})()
    o.whois_response = ""; o.soup = ""
    return o

print(bare("http://122.166.50.118/x").UsingIp())            # 1
print(bare("https://www.att.com/").shortUrl())              # -1
print(bare("https://a.com/p.html?x=1.2.3").SubDomains())    # -1
print(bare("http://example.com/", "example.com").HTTPSDomainURL())  # 1
print(bare("https://example.com/", text="hello world").InfoEmail()) # -1
print(bare("https://example.com/", text="<html>hi</html>").AbnormalURL())  # -1
print(bare("https://example.com/", text='<iframe src="x"></iframe>').IframeRedirection())  # 1
```

**D. Prove the model is HTTPS-dominated**

```python
import csv, numpy as np
rows = list(csv.reader(open("phishing.csv", encoding="utf-8")))
header = rows[0][1:31]
data = np.array([[float(v) for v in r[1:31]] for r in rows[1:]])
y = np.array([int(r[31]) for r in rows[1:]])
i = header.index("HTTPS")
for v in (-1, 0, 1):
    m = data[:, i] == v
    print(v, m.sum(), (y[m] == -1).mean())
# -1 3556 0.858 | 0 1167 0.982 | 1 6331 0.111
rule = np.where(data[:, i] == 1, 1, -1)
print("one-rule accuracy", (rule == y).mean())   # 0.8889
```

**E. Live serving test (real HTTP; `whois` and `googlesearch` stubbed)**

The live test used real `requests.get` calls. `whois` and `googlesearch` were
stubbed only because those packages are not installed here; the whois stub supplied
synthetic 2015/2030 dates and the Google stub returned `[]`. That affects the
whois and Google features, not the HTTP fetches.

```text
https://www.google.com   -> SAFE        P(legit)=1.0000   P(phish)=0.0000   6.62 s
https://github.com       -> SAFE        P(legit)=1.0000   P(phish)=0.0000   5.99 s
http://neverssl.com      -> SUSPICIOUS  P(legit)=0.0096   P(phish)=0.9904  28.48 s
```

The third line is the important one: a deliberately plain-HTTP test site is
reported as 99.04% phishing, and the request blocks for 28 seconds.

**F. Notebook cell map used in the citations**

| Topic | Cell | Raw JSON line |
|---|---|---|
| `read_csv("phishing.csv")` | 4 | 280 |
| `train_test_split(..., random_state=42)` | 19 | 1045 |
| `storeResults` definition | 21 | — |
| GBM test accuracy (0.974) | 64 | — |
| Naive Bayes (0.605 / 0.997) | 44 | — |
| `pickle.dump(gbc, 'pickle/model.pkl')` | 94 | 13454 |
| Comparison table (max 0.974) | 89 | — |

**G. Offline network-failure probe (D16)**

```python
import sys, types, warnings
from unittest.mock import patch
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")
gs = types.ModuleType("googlesearch"); gs.search = lambda *a, **k: []
sys.modules["googlesearch"] = gs
wh = types.ModuleType("whois"); wh.whois = lambda *a, **k: {}
sys.modules["whois"] = wh
from feature import FeatureExtraction

def boom(*a, **k):
    raise RuntimeError("network disabled")

with patch("feature.requests.get", boom), patch("feature.whois.whois", boom), patch("feature.search", boom):
    f = FeatureExtraction("https://example.com").getFeaturesList()
print(f.count(-1), f.count(0), f.count(1))   # 20 0 10
```

---

## What I could not verify

- **[NOT VERIFIED]** The origin, license, and collection date of `phishing.csv`.
  No producer code exists in the repo (cell 4 only reads the file).
- **[NOT VERIFIED]** Whether the notebook was executed in the order shown. Outputs
  exist, but there is no execution log or timestamp proof.
- **[NOT VERIFIED]** Whether `model/model.pkl` was copied from `pickle/model.pkl` by
  hand. The paths differ and no copy step exists, but the artifact reproduces the
  reported metrics, which is consistent with it being the same model.
- **[NOT VERIFIED]** The deployment context that would make the `X-Forwarded-For`
  trust exploitable (D34). The code trusts the header; whether a proxy strips it
  is outside the repository.
- **[NOT VERIFIED]** Any performance, privacy, or threat-intelligence claim made in
  `templates/threat_intel.html` or `templates/home.html`. Those pages render stored
  rows; I did not validate the semantics of "Safe URLs Detected" or the hardcoded
  `100% System Status` (`templates/home.html:21`).
