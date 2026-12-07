"""
Unit tests for CyberShield Phishing URL Detection System.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from feature_extractor import FEATURE_NAMES, extract_features
from model import DEFAULT_DATASET_PATH, load_and_featurize_dataset, predict_url_ml, train_phishing_model
from risk_scoring import evaluate_url_risk
from url_analyzer import MAX_URL_LENGTH, validate_and_parse_url


class TestURLAnalyzer(unittest.TestCase):
    """Tests for offline URL parsing, domain splitting, and input validation."""

    def test_valid_https_and_multipart_tld(self) -> None:
        parsed = validate_and_parse_url("https://news.bbc.co.uk/technology?page=2")
        self.assertTrue(parsed.uses_https)
        self.assertEqual(parsed.hostname, "news.bbc.co.uk")
        self.assertEqual(parsed.subdomain, "news")
        self.assertEqual(parsed.registered_domain, "bbc.co.uk")
        self.assertEqual(parsed.tld, "co.uk")
        self.assertFalse(parsed.is_ip_address)

    def test_ip_address_variants_detected(self) -> None:
        for ip_url in (
            "http://192.168.1.45/login",
            "https://[2001:db8::1]/auth",
            "http://2130706433/signin",
            "http://0x5b.0x86.0xd0.0x37/verify",
        ):
            parsed = validate_and_parse_url(ip_url)
            self.assertTrue(parsed.is_ip_address, f"Expected IP detection for {ip_url}")

    def test_history_sanitization_strips_sensitive_data(self) -> None:
        parsed = validate_and_parse_url(
            "https://alice:SuperSecret@example.com/reset?token=secret123&user=bob#frag"
        )
        self.assertNotIn("SuperSecret", parsed.sanitized_summary)
        self.assertNotIn("secret123", parsed.sanitized_summary)
        self.assertNotIn("bob", parsed.sanitized_summary)
        self.assertNotIn("frag", parsed.sanitized_summary)
        self.assertIn("token=<redacted>", parsed.sanitized_summary)

    def test_invalid_and_dangerous_urls_raise_errors(self) -> None:
        for bad_url in ("", "   ", "not a url", "javascript:alert(1)", "ftp://example.com/file"):
            with self.assertRaises(ValueError):
                validate_and_parse_url(bad_url)

        with self.assertRaises(ValueError):
            validate_and_parse_url("https://example.com/" + ("a" * MAX_URL_LENGTH))

        with self.assertRaises(TypeError):
            validate_and_parse_url(12345)  # type: ignore[arg-type]


class TestRiskScoring(unittest.TestCase):
    """Tests for feature extraction and explainable heuristic risk scoring."""

    def test_legitimate_urls_score_low_risk(self) -> None:
        for safe_url in (
            "https://docs.python.org/3/library/urllib.parse.html",
            "https://github.com/Harmeetsinha2006/password-strength-analyzer",
            "https://www.nist.gov/cyberframework",
        ):
            result = evaluate_url_risk(safe_url)
            self.assertEqual(result.risk_level, "Low Risk", f"Unexpected score for {safe_url}: {result.score}")
            self.assertLessEqual(result.score, 29)

    def test_https_phishing_still_scores_high_risk(self) -> None:
        # HTTPS encryption alone must NOT force a safe score when phishing indicators exist.
        phish_url = "https://paypal.com.account-verify-session.tk/signin/auth"
        result = evaluate_url_risk(phish_url)
        self.assertTrue(result.parsed_url.uses_https)
        self.assertEqual(result.risk_level, "High Risk")
        self.assertGreaterEqual(result.score, 65)
        self.assertGreater(result.indicator_count, 0)

    def test_ip_and_at_symbol_phishing_high_risk(self) -> None:
        ip_res = evaluate_url_risk("http://192.168.1.45/paypal/login.php?cmd=_login-submit")
        self.assertEqual(ip_res.risk_level, "High Risk")

        at_res = evaluate_url_risk("https://www.paypal.com@evil-phishing-portal.tk/login")
        self.assertEqual(at_res.risk_level, "High Risk")
        self.assertTrue(any("@" in ind.name for ind in at_res.triggered_indicators))

    def test_url_shortener_triggers_medium_risk(self) -> None:
        short_res = evaluate_url_risk("https://bit.ly/3xPhishVerifyNow")
        self.assertIn(short_res.risk_level, {"Medium Risk", "High Risk"})
        self.assertEqual(short_res.features.is_url_shortener, 1)

    def test_feature_vector_matches_feature_names(self) -> None:
        parsed = validate_and_parse_url("https://example.com/login")
        feats = extract_features(parsed)
        vec = feats.to_ml_dict()
        self.assertEqual(tuple(vec.keys()), FEATURE_NAMES)


class TestMachineLearningPipeline(unittest.TestCase):
    """Tests for ML dataset loading, anti-leakage splitting, and predictions."""

    def test_dataset_and_model_training_without_domain_leakage(self) -> None:
        x_df, y_series, groups, stats = load_and_featurize_dataset(DEFAULT_DATASET_PATH)
        self.assertGreaterEqual(stats["deduplicated_rows"], 200)
        self.assertEqual(len(x_df.columns), len(FEATURE_NAMES))
        self.assertEqual(set(y_series.unique()), {0, 1})
        self.assertGreater(groups.nunique(), 50)

        eval_res = train_phishing_model(DEFAULT_DATASET_PATH)
        self.assertGreaterEqual(eval_res.accuracy, 0.85)
        self.assertGreaterEqual(eval_res.f1_score, 0.85)
        self.assertIn("GroupShuffleSplit", eval_res.split_strategy)

        legit_pred = predict_url_ml("https://docs.python.org/3/library/re.html", eval_res.pipeline)
        self.assertEqual(legit_pred["predicted_class"], 0)

        phish_pred = predict_url_ml(
            "http://192.168.1.45/paypal/login.php?cmd=_login-submit", eval_res.pipeline
        )
        self.assertEqual(phish_pred["predicted_class"], 1)


if __name__ == "__main__":
    unittest.main()
