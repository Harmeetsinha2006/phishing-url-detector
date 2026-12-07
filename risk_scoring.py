"""
risk_scoring.py
---------------
Explainable heuristic risk scoring engine for URL threat assessment.

Important Security & Accuracy Disclaimers:
- Scores range strictly from 0 to 100 and are derived from static URL features.
- Low Risk (0-29), Medium Risk (30-64), High Risk (65-100).
- HTTPS alone NEVER guarantees that a website is safe or trustworthy.
- Heuristic rules can produce false positives (legitimate complex URLs flagged)
  and false negatives (clean-looking malicious URLs missed).
- No real-time threat intelligence feeds or live webpage inspections are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from feature_extractor import URLFeatures, extract_features
from url_analyzer import URLAnalysisResult, validate_and_parse_url

RISK_THRESHOLDS = {
    "Low Risk": (0, 29),
    "Medium Risk": (30, 64),
    "High Risk": (65, 100),
}

SECURITY_DISCLAIMER = (
    "Heuristic analysis inspects static URL structure offline and does NOT query live "
    "threat-intelligence feeds or visit the webpage. Heuristic rules can produce false "
    "positives and false negatives, and HTTPS encryption alone never proves a site is safe."
)


@dataclass
class RiskIndicator:
    """Single explainable heuristic finding that contributed to the risk score."""

    name: str
    category: str
    severity: str  # "High", "Medium", "Low"
    points: int
    evidence: str
    explanation: str


@dataclass
class PassedCheck:
    """Security hygiene check that passed during static URL inspection."""

    name: str
    category: str
    detail: str


@dataclass
class RiskAssessment:
    """Complete explainable threat assessment for a scanned URL."""

    parsed_url: URLAnalysisResult
    features: URLFeatures
    score: int
    risk_level: str
    indicator_count: int
    triggered_indicators: list[RiskIndicator] = field(default_factory=list)
    passed_checks: list[PassedCheck] = field(default_factory=list)
    category_scores: dict[str, int] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)
    disclaimer: str = SECURITY_DISCLAIMER


def classify_risk_level(score: int) -> str:
    """Map a 0-100 numeric risk score to Low, Medium, or High Risk."""
    if score >= 65:
        return "High Risk"
    if score >= 30:
        return "Medium Risk"
    return "Low Risk"


def _build_recommendations(
    risk_level: str,
    parsed: URLAnalysisResult,
    features: URLFeatures,
    indicators: list[RiskIndicator],
) -> list[str]:
    """Generate actionable, beginner-friendly security recommendations."""
    recs: list[str] = []
    indicator_names = {ind.name for ind in indicators}

    if risk_level == "High Risk":
        recs.append(
            "Do NOT enter passwords, payment details, or personal information on this URL."
        )
    elif risk_level == "Medium Risk":
        recs.append(
            "Treat this link with caution—verify the sender and destination before interacting."
        )

    if features.brand_impersonation_count > 0:
        brands = ", ".join(features.impersonated_brands)
        recs.append(
            f"Brand name mismatch ({brands}): navigate to the official website manually using a "
            "bookmark or trusted search engine instead of clicking this link."
        )

    if features.has_ip_address:
        recs.append(
            "Avoid logging into websites hosted directly on raw or obfuscated IP addresses."
        )

    if features.at_symbol_count > 0:
        recs.append(
            "URL contains '@' before the real destination host—verify the actual domain after '@'."
        )

    if features.has_punycode:
        recs.append(
            "Domain uses Punycode (xn--), which can mimic familiar letters in homograph attacks."
        )

    if features.is_url_shortener:
        recs.append(
            "This link uses a URL shortener that hides its final destination; expand it via a "
            "trusted preview service before opening."
        )

    if features.has_suspicious_extension:
        recs.append(
            "Path references an executable or archive file—scan downloads with updated antivirus "
            "before opening and watch for deceptive double extensions."
        )

    if not parsed.uses_https:
        recs.append(
            "Connection does not use HTTPS; avoid transmitting sensitive credentials over plain HTTP."
        )
    else:
        recs.append(
            "Remember: HTTPS only encrypts traffic in transit—it does NOT verify that the domain "
            "owner is legitimate or trustworthy."
        )

    if not recs or (risk_level == "Low Risk" and "Missing HTTPS" not in indicator_names):
        recs.append(
            "Double-check the exact spelling of the registered domain and enable Multi-Factor "
            "Authentication (MFA) on important accounts."
        )

    return recs


def evaluate_url_risk(raw_url: str) -> RiskAssessment:
    """
    Validate, extract features, and compute an explainable 0-100 risk score for a URL.

    Beginner-friendly explanation:
    Each suspicious characteristic adds risk points across four categories:
    - Domain & Host Identity (IP address, Punycode, brand impersonation, suspicious TLD)
    - Protocol & Transport (missing HTTPS, non-standard port)
    - URL Structure & Obfuscation (@ symbol, excessive length, deep subdomains, // in path)
    - Content & Lure Patterns (phishing keywords, URL shorteners, risky file extensions)
    Points are summed and capped at 100, then classified into Low, Medium, or High Risk.
    """
    parsed = validate_and_parse_url(raw_url)
    features = extract_features(parsed)

    indicators: list[RiskIndicator] = []
    passed: list[PassedCheck] = []
    category_scores: dict[str, int] = {
        "Domain & Host Identity": 0,
        "Protocol & Transport": 0,
        "Structure & Obfuscation": 0,
        "Keywords & Patterns": 0,
    }

    def add_indicator(
        name: str,
        category: str,
        severity: str,
        points: int,
        evidence: str,
        explanation: str,
    ) -> None:
        indicators.append(
            RiskIndicator(
                name=name,
                category=category,
                severity=severity,
                points=points,
                evidence=evidence,
                explanation=explanation,
            )
        )
        category_scores[category] += points

    # 1. Domain & Host Identity checks
    if features.has_ip_address:
        add_indicator(
            name="IP Address Host Instead of Domain",
            category="Domain & Host Identity",
            severity="High",
            points=35,
            evidence=f"{parsed.ip_type}: {parsed.hostname}",
            explanation=(
                "Legitimate public websites rarely ask users to sign in via a raw or "
                "obfuscated IP address; attackers use IPs to avoid domain registration."
            ),
        )
    else:
        passed.append(
            PassedCheck(
                name="Standard Domain Host",
                category="Domain & Host Identity",
                detail=f"Uses domain '{parsed.registered_domain}' rather than a raw IP address.",
            )
        )

    if features.brand_impersonation_count > 0:
        brands_str = ", ".join(features.impersonated_brands)
        add_indicator(
            name="Possible Brand Impersonation",
            category="Domain & Host Identity",
            severity="High",
            points=30,
            evidence=f"Brand(s) '{brands_str}' found outside official domain '{parsed.registered_domain}'",
            explanation=(
                "Phishing URLs frequently place trusted brand names inside subdomains or "
                "hyphenated domains while hosting the page on an unrelated domain."
            ),
        )
    else:
        passed.append(
            PassedCheck(
                name="No Brand Spoofing Detected",
                category="Domain & Host Identity",
                detail="No mismatched major brand names found in subdomains or domain text.",
            )
        )

    if features.has_punycode:
        add_indicator(
            name="Punycode / IDN Homograph Indicator",
            category="Domain & Host Identity",
            severity="High",
            points=30,
            evidence=f"Hostname contains 'xn--' label: {parsed.hostname}",
            explanation=(
                "Punycode encodes non-ASCII characters and can be abused in homograph attacks "
                "where lookalike characters imitate well-known brands."
            ),
        )

    if features.has_suspicious_tld:
        add_indicator(
            name="High-Abuse Top-Level Domain (TLD)",
            category="Domain & Host Identity",
            severity="Medium",
            points=15,
            evidence=f"TLD '.{parsed.tld}'",
            explanation=(
                "Low-cost or disposable TLDs are disproportionately abused in short-lived "
                "phishing campaigns (though legitimate sites can also use them)."
            ),
        )

    if features.hostname_entropy >= 3.6 and len(parsed.hostname) >= 12 and not features.has_ip_address:
        add_indicator(
            name="High Hostname Randomness (Entropy)",
            category="Domain & Host Identity",
            severity="Medium",
            points=12,
            evidence=f"Hostname entropy = {features.hostname_entropy} bits/char",
            explanation=(
                "Random-looking domain strings often indicate algorithmically generated "
                "or disposable phishing infrastructure."
            ),
        )

    # 2. Protocol & Transport checks
    if not parsed.uses_https:
        evidence = (
            "Explicit 'http://' scheme"
            if parsed.has_explicit_scheme
            else "No explicit HTTPS scheme provided"
        )
        add_indicator(
            name="Missing HTTPS Encryption",
            category="Protocol & Transport",
            severity="Medium",
            points=15,
            evidence=evidence,
            explanation=(
                "Traffic over plain HTTP is unencrypted and can be intercepted or tampered with. "
                "Note: HTTPS protects transit privacy but never guarantees site legitimacy."
            ),
        )
    else:
        passed.append(
            PassedCheck(
                name="HTTPS Scheme Present",
                category="Protocol & Transport",
                detail="Uses HTTPS for transport encryption (note: HTTPS does not guarantee safety).",
            )
        )

    if features.has_non_standard_port:
        add_indicator(
            name="Non-Standard Network Port",
            category="Protocol & Transport",
            severity="Medium",
            points=15,
            evidence=f"Port :{parsed.port}",
            explanation=(
                "Standard web traffic uses port 80 (HTTP) or 443 (HTTPS); unusual ports can "
                "indicate improvised or compromised hosting."
            ),
        )

    # 3. Structure & Obfuscation checks
    if features.at_symbol_count > 0:
        add_indicator(
            name="'@' Symbol Credential/Redirect Trick",
            category="Structure & Obfuscation",
            severity="High",
            points=35,
            evidence=f"Found {features.at_symbol_count} '@' symbol(s) in URL",
            explanation=(
                "Browsers ignore text before '@' in the authority section and connect to the "
                "host after '@', allowing attackers to disguise the real destination."
            ),
        )

    if features.url_length > 100:
        add_indicator(
            name="Excessively Long URL",
            category="Structure & Obfuscation",
            severity="Medium",
            points=15,
            evidence=f"{features.url_length} characters (> 100)",
            explanation=(
                "Very long URLs are commonly used to hide suspicious parameters or obscure "
                "the real domain on mobile and desktop address bars."
            ),
        )
    elif features.url_length > 75:
        add_indicator(
            name="Elevated URL Length",
            category="Structure & Obfuscation",
            severity="Low",
            points=8,
            evidence=f"{features.url_length} characters (> 75)",
            explanation=(
                "Longer-than-average URLs can conceal redirect parameters, though long paths "
                "also occur legitimately in documentation and web apps."
            ),
        )
    else:
        passed.append(
            PassedCheck(
                name="Normal URL Length",
                category="Structure & Obfuscation",
                detail=f"URL length ({features.url_length} chars) is within typical range (<= 75).",
            )
        )

    if features.subdomain_count >= 3:
        add_indicator(
            name="Suspiciously Deep Subdomain Nesting",
            category="Structure & Obfuscation",
            severity="Medium",
            points=18,
            evidence=f"{features.subdomain_count} subdomain levels ({parsed.subdomain})",
            explanation=(
                "Stacking multiple subdomains (e.g., 'secure.login.verify.domain.tld') is a "
                "classic technique to push the real registered domain out of view."
            ),
        )
    elif features.subdomain_count == 2:
        add_indicator(
            name="Multiple Subdomain Levels",
            category="Structure & Obfuscation",
            severity="Low",
            points=6,
            evidence=f"2 subdomain levels ({parsed.subdomain})",
            explanation="Multi-level subdomains warrant verifying the rightmost registered domain.",
        )

    if features.hyphen_count_host >= 3:
        add_indicator(
            name="Excessive Hyphens in Hostname",
            category="Structure & Obfuscation",
            severity="Medium",
            points=14,
            evidence=f"{features.hyphen_count_host} hyphens in '{parsed.hostname}'",
            explanation=(
                "Attackers frequently chain hyphens (e.g., 'secure-bank-login-check.com') "
                "to mimic official services."
            ),
        )
    elif features.hyphen_count_host == 2:
        add_indicator(
            name="Multiple Hyphens in Hostname",
            category="Structure & Obfuscation",
            severity="Low",
            points=6,
            evidence=f"2 hyphens in '{parsed.hostname}'",
            explanation="Multiple hyphens in a domain can indicate lookalike domain registration.",
        )

    if features.double_slash_in_path > 0:
        add_indicator(
            name="Extra '//' Redirect Pattern in Path",
            category="Structure & Obfuscation",
            severity="Medium",
            points=12,
            evidence=f"{features.double_slash_in_path} extra '//' sequence(s) after host",
            explanation=(
                "Double slashes inside the URL path often appear in open-redirect chains or "
                "obfuscated phishing scripts."
            ),
        )

    if features.percent_encoded_count >= 4 or features.special_char_count >= 12:
        add_indicator(
            name="Excessive Special Characters or Encoding",
            category="Structure & Obfuscation",
            severity="Medium",
            points=12,
            evidence=(
                f"{features.special_char_count} special chars, "
                f"{features.percent_encoded_count} percent-encoded sequences"
            ),
            explanation=(
                "Heavy punctuation or URL-encoding ('%2F', '%40') is used to hide embedded "
                "redirect targets and tracking payloads."
            ),
        )

    if features.digit_ratio_host >= 0.30 and not features.has_ip_address:
        add_indicator(
            name="High Numeric Ratio in Hostname",
            category="Structure & Obfuscation",
            severity="Low",
            points=8,
            evidence=f"{features.digit_ratio_host:.0%} digits in hostname",
            explanation="A high proportion of digits in a domain often indicates disposable hosts.",
        )

    # 4. Keywords & Patterns checks
    if features.suspicious_keyword_count >= 3:
        kws = ", ".join(features.matched_keywords[:6])
        add_indicator(
            name="Multiple Phishing Lure Keywords",
            category="Keywords & Patterns",
            severity="High",
            points=22,
            evidence=f"{features.suspicious_keyword_count} keywords matched ({kws})",
            explanation=(
                "Combining urgency, authentication, and account-action words (e.g., 'verify', "
                "'urgent', 'login') is strongly associated with social engineering lures."
            ),
        )
    elif features.suspicious_keyword_count == 2:
        kws = ", ".join(features.matched_keywords)
        add_indicator(
            name="Phishing Lure Keyword Pair",
            category="Keywords & Patterns",
            severity="Medium",
            points=14,
            evidence=f"Keywords matched: {kws}",
            explanation="Multiple sensitive account/action keywords detected in the URL.",
        )
    elif features.suspicious_keyword_count == 1:
        add_indicator(
            name="Sensitive Action Keyword",
            category="Keywords & Patterns",
            severity="Low",
            points=6,
            evidence=f"Keyword matched: {features.matched_keywords[0]}",
            explanation=(
                "Single auth/account keyword detected; harmless on official login pages, "
                "but risky when combined with unfamiliar domains."
            ),
        )

    if features.is_url_shortener:
        add_indicator(
            name="URL Shortener Masks Final Destination",
            category="Keywords & Patterns",
            severity="Medium",
            points=32,
            evidence=f"Shortener domain '{parsed.registered_domain}'",
            explanation=(
                "URL shorteners hide the actual destination domain, making it impossible to "
                "verify safety before clicking without inspecting offline or using a preview tool."
            ),
        )

    if features.has_suspicious_extension:
        exts = ", ".join(features.suspicious_extensions)
        add_indicator(
            name="Potentially Dangerous File Extension",
            category="Keywords & Patterns",
            severity="High",
            points=25,
            evidence=f"Detected extension(s): {exts}",
            explanation=(
                "Executable or archive payloads in URLs (especially disguised double extensions "
                "like '.pdf.exe') are a major malware and credential-theft vector."
            ),
        )

    raw_total = sum(ind.points for ind in indicators)
    final_score = max(0, min(100, raw_total))
    risk_level = classify_risk_level(final_score)

    # Sort indicators from highest point impact to lowest for clear UI presentation.
    indicators.sort(key=lambda item: item.points, reverse=True)
    recommendations = _build_recommendations(risk_level, parsed, features, indicators)

    return RiskAssessment(
        parsed_url=parsed,
        features=features,
        score=final_score,
        risk_level=risk_level,
        indicator_count=len(indicators),
        triggered_indicators=indicators,
        passed_checks=passed,
        category_scores=category_scores,
        recommendations=recommendations,
        disclaimer=SECURITY_DISCLAIMER,
    )
