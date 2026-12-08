# 🛡️ CyberShield — Phishing URL Detection System

A modern, offline-first **Phishing URL Detection System** built with Python, Streamlit, Pandas, NumPy, Matplotlib, and Scikit-learn. Designed for cybersecurity education, college project demonstrations, and developer portfolios.

---

## 🌐 Live Web Demo (Limited Edition)

Try the browser-based preview hosted directly on GitHub Pages:

- **Live Demo URL:** https://harmeetsinha2006.github.io/phishing-url-detector/

> **Note on Limited Demo Scope:** The GitHub Pages demo (`docs/index.html`) runs **10 core client-side heuristic checks** and caps custom URL scans at **10 per browser session** (sample presets are unlimited). To use the full 28-feature extractor, Scikit-learn Random Forest ML classifier, confusion matrix evaluation, and local scan history dashboard, run the Python/Streamlit app locally.

---

## 🎯 Project Overview

Phishing attacks remain one of the most common initial access vectors in cybersecurity. Attackers craft deceptive website links—using IP hosts, lookalike subdomains, Punycode homographs, `@` redirects, or urgency keywords—to trick users into revealing credentials or downloading malware.

**CyberShield Phishing URL Detector** analyzes URLs **strictly offline** using static structural and lexical feature extraction to compute an explainable **0–100 Risk Score** (**Low Risk**, **Medium Risk**, or **High Risk**), backed by an optional **Scikit-learn Random Forest** classifier trained with domain-grouped anti-leakage splitting.

---

## 🧩 Problem Statement

Users often rely on superficial cues—such as seeing a padlock icon (`HTTPS`) or recognizing a familiar brand word somewhere in a link—to judge whether a URL is safe. In reality:
1. Attackers routinely obtain free TLS certificates (`https://`) for phishing sites.
2. Brand names placed in subdomains (e.g., `paypal.com.account-verify.tk`) mislead users who do not inspect the true registered domain.
3. Visiting suspicious links directly to inspect them exposes users or analysts to drive-by downloads, tracking pixels, and browser exploits.

This project solves that problem by inspecting **only the URL text itself**—never visiting the target website or executing remote scripts—and explaining every risk indicator in plain, beginner-friendly language.

---

## ✨ Key Features

### 1. Safe Offline URL Analysis (`url_analyzer.py`)
- Validates URL syntax and rejects unsafe non-web schemes (`javascript:`, `data:`, `vbscript:`, `file:`).
- Extracts scheme, subdomain labels, registered domain, top-level domain (including multi-part suffixes like `.co.uk`), port, path, and query keys.
- Detects raw IPv4, IPv6, decimal integer, hexadecimal, and octal IP addresses used in place of domain names.
- Checks HTTPS usage while explicitly warning that HTTPS never guarantees site trustworthiness.

### 2. Feature Extraction & Threat Scoring (`feature_extractor.py`, `risk_scoring.py`)
- Inspects **28 lexical and structural URL features**: URL length, hostname Shannon entropy, dot/hyphen/`@`/double-slash counts, percent-encoding, subdomain depth, non-standard ports, Punycode (`xn--`), URL shorteners, high-abuse TLDs, dangerous file extensions, phishing lure keywords, and brand impersonation patterns.
- Computes a transparent **0–100 Risk Score** classified as:
  - 🟢 **Low Risk** (`0–29`)
  - 🟡 **Medium Risk** (`30–64`)
  - 🔴 **High Risk** (`65–100`)
- Displays **why** each URL received its score (evidence, category, point contribution, and explanation) alongside actionable **security recommendations**.

### 3. Dark Cybersecurity Dashboard (`app.py`)
- Responsive dark UI with red, yellow, and green risk badges.
- Matplotlib **Risk Score Gauge**, **Category Breakdown Bar Chart**, **Confusion Matrix**, and **Top Feature Importances** visualizations.
- Quick-test sample buttons for both legitimate and suspicious URLs.
- **Privacy-Sanitized Local Scan History** (`scan_history.json`): strips userinfo credentials, fragments, and query parameter values before saving locally, and visualizes risk trends over time.

### 4. Optional Machine Learning Classifier (`model.py`)
- Trains a `RandomForestClassifier` inside a `sklearn.pipeline.Pipeline` on `dataset/phishing_urls_sample.csv`.
- **Prevents Data Leakage:** deduplicates normalized URLs before splitting and uses **`GroupShuffleSplit` by `registered_domain`** so URLs sharing a domain never straddle train and test sets; fits `StandardScaler` exclusively on training data.
- Reports **Accuracy**, **Precision**, **Recall**, and **F1-score** on the held-out test split.
- Clearly distinguishes **statistical ML predictions** from **rule-based heuristic risk scores**.

---

## 🛠️ Technologies Used

- **Python 3.10+** (`re`, `urllib.parse`, `ipaddress`, `math`, `json`, `dataclasses`, `unittest`)
- **Streamlit** (Interactive dark cybersecurity web dashboard)
- **Pandas & NumPy** (Tabular dataset handling and numerical operations)
- **Scikit-learn** (Pipeline preprocessing, `GroupShuffleSplit`, Random Forest classification, evaluation metrics)
- **Matplotlib** (Custom dark-themed gauges, bar charts, and confusion matrix plots)

---

## 📁 Project Structure

```text
phishing-url-detector/
├── .streamlit/
│   └── config.toml                # Dark theme & disabled telemetry settings
├── dataset/
│   ├── README.md                  # Dataset schema & anti-leakage notes
│   └── phishing_urls_sample.csv   # Curated offline benchmark URL dataset
├── screenshots/
│   └── README.md                  # Folder & guide for dashboard screenshots
├── tests/
│   └── test_phishing_detector.py  # Unit tests for analyzer, scoring & ML
├── .gitignore                     # Ignores venv, caches, and scan_history.json
├── README.md                      # Project documentation
├── app.py                         # Streamlit dark cybersecurity dashboard
├── feature_extractor.py           # 28-feature extraction & Shannon entropy
├── model.py                       # Leakage-safe Scikit-learn classifier
├── requirements.txt               # Python dependencies
├── risk_scoring.py                # 0-100 explainable heuristic scoring engine
└── url_analyzer.py                # Offline URL validator, parser & sanitizer
```

---

## 🚀 Installation & Execution

### 1. Prerequisites
- Python **3.10+** installed on your machine.

### 2. Clone the Repository
```bash
git clone https://github.com/Harmeetsinha2006/phishing-url-detector.git
cd phishing-url-detector
```

### 3. Create and Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Dashboard
```bash
streamlit run app.py
```
The dashboard opens in your browser at `http://localhost:8501`.

---

## ⚙️ How the Detection System Works

1. **Input Validation & Sanitization:** `validate_and_parse_url()` verifies the URL locally without any network calls or DNS queries.
2. **Feature Extraction:** `extract_features()` computes structural counts (length, subdomains, punctuation, encoding), Shannon entropy of the hostname, brand-impersonation checks, IP host checks, and phishing keyword matches.
3. **Heuristic Risk Scoring:** `evaluate_url_risk()` assigns weighted points across four categories (*Domain & Host Identity*, *Protocol & Transport*, *Structure & Obfuscation*, *Keywords & Patterns*), caps the score at `100`, and classifies the URL as **Low**, **Medium**, or **High Risk**.
4. **Optional ML Classification:** `train_phishing_model()` loads the CSV dataset, deduplicates URLs, performs a domain-grouped 80/20 split, fits a `StandardScaler` + `RandomForestClassifier` pipeline on training data only, and evaluates unseen test domains.

---

## 🧪 Running Unit Tests

Run all unit tests from the project root:
```bash
python -m unittest discover -s tests -v
```

### Sample Test Cases
| Sample URL | Expected Heuristic Result | Key Reason |
|---|---|---|
| `https://docs.python.org/3/library/urllib.parse.html` | **Low Risk** | Official domain, clean path, no lure keywords |
| `https://bit.ly/3xPhishVerifyNow` | **Medium Risk** | URL shortener masks final destination |
| `https://paypal.com.account-verify-session.tk/signin/auth` | **High Risk** | Brand spoofing in subdomain + `.tk` TLD + lure keywords (even over HTTPS) |
| `http://192.168.1.45/paypal/login.php?cmd=_login-submit` | **High Risk** | Raw IPv4 host + missing HTTPS + brand/lure path |
| `https://www.paypal.com@evil-phishing-portal.tk/login` | **High Risk** | `@` authority redirect trick + brand mismatch + `.tk` TLD |

---

## ⚠️ Security Boundaries & Limitations

- **Zero Live Visiting or Script Execution:** The system never connects to target URLs, fetches HTML, or executes JavaScript.
- **HTTPS Is Not a Safety Guarantee:** Attackers routinely use valid HTTPS certificates on phishing domains.
- **False Positives & False Negatives:** Heuristic rules can flag legitimate complex URLs (e.g., marketing tracking links) or miss clean-looking newly registered phishing domains.
- **No Real-Time Threat Intelligence:** This project does not integrate live blocklist APIs (such as Google Safe Browsing, PhishTank, or VirusTotal).
- **Heuristic vs. ML Separation:** Heuristic scores reflect human-authored security rules, whereas ML probabilities reflect statistical similarity to the bundled sample dataset.

---

## 🔮 Future Improvements

- Optional opt-in integration with threat-intelligence APIs (e.g., VirusTotal / URLhaus / Google Safe Browsing) using environment API keys.
- Training and benchmarking on larger multi-hundred-thousand-row public phishing datasets.
- Browser extension companion for warning users before clicking suspicious links.
- WHOIS / domain-age lookup module (as an explicit opt-in online mode).

---

## 📸 Screenshots

Capture screenshots of the running Streamlit dashboard (`streamlit run app.py`) and save them inside the [`screenshots/`](screenshots/README.md) directory (for example `screenshots/dashboard_scanner.png`, `screenshots/dashboard_ml_lab.png`, and `screenshots/dashboard_history.png`) for your portfolio or project report.

### Observed ML Benchmark Output (`dataset/phishing_urls_sample.csv`)
- **Dataset:** 326 deduplicated URLs across 309 unique registered domains (262 train / 64 test via `GroupShuffleSplit`)
- **Accuracy:** `95.31%` | **Precision:** `94.29%` | **Recall:** `97.06%` | **F1-Score:** `95.65%`
