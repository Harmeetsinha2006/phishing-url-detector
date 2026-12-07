# Phishing URL Dataset

## Included Sample Dataset (`phishing_urls_sample.csv`)
This folder contains a curated, offline-safe benchmark dataset (`phishing_urls_sample.csv`) modeled after public phishing URL datasets (such as UCI Phishing Websites, PhishTank, and Kaggle Phishing Site URLs) for academic demonstration and reproducible offline training.

- **Columns:**
  - `url`: URL string (synthetic/sanitized examples — never visited or fetched by the application)
  - `label`: `0` = Legitimate / Benign, `1` = Phishing / Suspicious

- **Design Highlights:**
  - Includes **HTTPS phishing examples** so the classifier does not falsely assume HTTPS guarantees safety.
  - Includes **long legitimate URLs** (documentation, repositories, search queries) so the classifier does not overfit on length alone.
  - Uses **diverse registered domains** so `model.py` can perform **domain-grouped train/test splitting** (`GroupShuffleSplit`) and prevent domain-level data leakage.

## Using Larger Public Datasets
You can replace or supplement `phishing_urls_sample.csv` with any public CSV dataset containing `url` and `label` columns (where `0`/`benign`/`legitimate` maps to `0` and `1`/`phishing`/`malicious` maps to `1`), then select it in `model.py` or the **ML Threat Classifier Lab** tab.
