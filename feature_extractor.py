"""
feature_extractor.py
--------------------
Extracts lexical, structural, and heuristic cybersecurity features from a parsed URL.

These features power both:
1. The transparent rule-based Risk Scoring engine (`risk_scoring.py`).
2. The optional Scikit-learn Machine Learning classifier (`model.py`), ensuring
   zero train/serve feature mismatch.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from url_analyzer import URLAnalysisResult, validate_and_parse_url

# Fixed ordered list of numeric features used by the ML pipeline.
FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "dot_count",
    "hyphen_count_url",
    "hyphen_count_host",
    "at_symbol_count",
    "double_slash_in_path",
    "underscore_count",
    "percent_encoded_count",
    "digit_count_host",
    "digit_ratio_host",
    "special_char_count",
    "query_param_count",
    "subdomain_count",
    "subdomain_length",
    "uses_https",
    "has_explicit_scheme",
    "has_ip_address",
    "has_non_standard_port",
    "has_punycode",
    "suspicious_keyword_count",
    "brand_impersonation_count",
    "is_url_shortener",
    "has_suspicious_tld",
    "has_suspicious_extension",
    "hostname_entropy",
)

# High-value phishing lure keywords commonly seen in credential-harvesting URLs.
SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "login",
    "signin",
    "sign-in",
    "verify",
    "verification",
    "update",
    "secure",
    "account",
    "banking",
    "confirm",
    "wallet",
    "password",
    "suspend",
    "suspended",
    "urgent",
    "webscr",
    "ebayisapi",
    "auth",
    "recover",
    "unlock",
    "billing",
    "invoice",
    "refund",
    "claim",
    "kyc",
    "appeal",
    "checkpoint",
    "seed",
    "airdrop",
    "expire",
    "expired",
)

# Commonly impersonated brands mapped to their legitimate primary domain prefixes.
TARGETED_BRANDS: dict[str, tuple[str, ...]] = {
    "paypal": ("paypal.com", "paypal.me"),
    "google": ("google.com", "accounts.google.com", "gmail.com"),
    "microsoft": ("microsoft.com", "microsoftonline.com", "office.com", "live.com", "outlook.com"),
    "apple": ("apple.com", "icloud.com"),
    "amazon": ("amazon.com", "amazon.in", "amazon.co.uk", "aws.amazon.com"),
    "netflix": ("netflix.com",),
    "chase": ("chase.com",),
    "bankofamerica": ("bankofamerica.com",),
    "wellsfargo": ("wellsfargo.com",),
    "citibank": ("citibank.com", "citi.com"),
    "ebay": ("ebay.com",),
    "instagram": ("instagram.com",),
    "facebook": ("facebook.com", "meta.com"),
    "linkedin": ("linkedin.com",),
    "dropbox": ("dropbox.com",),
    "coinbase": ("coinbase.com",),
    "binance": ("binance.com",),
    "metamask": ("metamask.io",),
    "dhl": ("dhl.com",),
    "fedex": ("fedex.com",),
    "usps": ("usps.com",),
    "github": ("github.com",),
    "docusign": ("docusign.com", "docusign.net"),
    "whatsapp": ("whatsapp.com",),
    "steam": ("steampowered.com", "steamcommunity.com"),
}

# Known URL shortener domains that mask the true destination URL.
URL_SHORTENER_DOMAINS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "cutt.ly",
        "rb.gy",
        "shorturl.at",
        "tiny.cc",
        "rebrand.ly",
        "bl.ink",
    }
)

# TLDs frequently abused in disposable phishing campaigns (weak signal alone; stronger in combination).
SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "xyz",
        "top",
        "click",
        "work",
        "zip",
        "mov",
        "rest",
        "icu",
        "buzz",
        "cam",
        "sbs",
    }
)

# Executable or archive extensions often used for malware delivery disguised as documents.
SUSPICIOUS_EXTENSIONS: tuple[str, ...] = (
    ".exe",
    ".scr",
    ".bat",
    ".cmd",
    ".vbs",
    ".ps1",
    ".apk",
    ".msi",
    ".dll",
    ".zip",
    ".rar",
    ".7z",
)

_PERCENT_ENCODING_RE = re.compile(r"%[0-9a-fA-F]{2}")
_DOUBLE_SLASH_PATH_RE = re.compile(r"//+")


@dataclass
class URLFeatures:
    """Complete feature representation of a parsed URL."""

    url_length: int
    hostname_length: int
    path_length: int
    query_length: int
    dot_count: int
    hyphen_count_url: int
    hyphen_count_host: int
    at_symbol_count: int
    double_slash_in_path: int
    underscore_count: int
    percent_encoded_count: int
    digit_count_host: int
    digit_ratio_host: float
    special_char_count: int
    query_param_count: int
    subdomain_count: int
    subdomain_length: int
    uses_https: int
    has_explicit_scheme: int
    has_ip_address: int
    has_non_standard_port: int
    has_punycode: int
    suspicious_keyword_count: int
    brand_impersonation_count: int
    is_url_shortener: int
    has_suspicious_tld: int
    has_suspicious_extension: int
    hostname_entropy: float
    matched_keywords: list[str] = field(default_factory=list)
    impersonated_brands: list[str] = field(default_factory=list)
    suspicious_extensions: list[str] = field(default_factory=list)

    def to_ml_dict(self) -> dict[str, float]:
        """Return ordered numeric feature mapping aligned with `FEATURE_NAMES`."""
        return {name: float(getattr(self, name)) for name in FEATURE_NAMES}


def calculate_shannon_entropy(text: str) -> float:
    """
    Compute Shannon entropy (bits per character) of a string.

    Beginner-friendly explanation:
    Normal brand names like 'google' or 'wikipedia' have predictable letter patterns,
    whereas randomly generated phishing domains like 'xk92mfa81zq7' look much more
    uniform/random and yield higher entropy.
    """
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    entropy = -sum((count / length) * math.log2(count / length) for count in counts.values())
    return round(entropy, 4)


def _find_suspicious_keywords(parsed: URLAnalysisResult) -> list[str]:
    """Scan hostname, path, and query for phishing-related lure words."""
    # Check outside the scheme so 'https' doesn't match anything.
    searchable = f"{parsed.hostname}{parsed.path}?{parsed.query}".lower()
    found: list[str] = []
    for kw in SUSPICIOUS_KEYWORDS:
        if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", searchable) or kw in parsed.hostname:
            found.append(kw)
    return sorted(set(found))


def _detect_brand_impersonation(parsed: URLAnalysisResult) -> list[str]:
    """
    Detect well-known brand names appearing in subdomains, hyphenated domains,
    or deceptive userinfo/paths when the registered domain is NOT owned by that brand.

    Example:
        'paypal.com.account-verify.tk' -> registered_domain is 'account-verify.tk',
        so 'paypal' in the subdomain is flagged as potential impersonation.
    """
    if parsed.is_ip_address:
        # An IP host containing a brand name in the path (e.g. http://192.168.1.1/paypal/login)
        searchable = f"{parsed.netloc}{parsed.path}".lower()
        return sorted(brand for brand in TARGETED_BRANDS if brand in searchable)

    reg_domain = parsed.registered_domain.lower()
    authority_and_path = f"{parsed.netloc}{parsed.path}".lower()
    flagged: list[str] = []

    for brand, official_domains in TARGETED_BRANDS.items():
        if reg_domain in official_domains or any(
            parsed.hostname == d or parsed.hostname.endswith(f".{d}") for d in official_domains
        ):
            continue

        # Check if brand appears in subdomain, hyphenated registered domain, or userinfo.
        if (
            brand in parsed.subdomain.lower()
            or brand in reg_domain
            or (parsed.has_userinfo and brand in authority_and_path)
        ):
            flagged.append(brand)

    return sorted(set(flagged))


def _find_suspicious_extensions(parsed: URLAnalysisResult) -> list[str]:
    """Identify dangerous executable or archive extensions in path or query filenames."""
    target = f"{parsed.path} {parsed.query}".lower()
    matches = [ext for ext in SUSPICIOUS_EXTENSIONS if ext in target]
    return sorted(set(matches))


def extract_features(parsed: URLAnalysisResult) -> URLFeatures:
    """
    Extract all structural, lexical, and domain features from a parsed URL.

    Beginner-friendly explanation:
    Instead of loading a webpage, we inspect clues inside the URL text itself—
    such as length, punctuation count, IP host usage, brand-name tricks,
    and subdomain depth.
    """
    raw = parsed.raw_url
    host = parsed.hostname
    host_core = host.rsplit(".", 1)[0] if ("." in host and not parsed.is_ip_address) else host

    # Count double slashes after the scheme (e.g., https://evil.com//redirect//login).
    after_scheme = raw.split("://", 1)[1] if "://" in raw else raw
    double_slash_count = len(_DOUBLE_SLASH_PATH_RE.findall(after_scheme.split("/", 1)[1])) if "/" in after_scheme else 0

    digit_count_host = sum(ch.isdigit() for ch in host)
    digit_ratio_host = round(digit_count_host / len(host), 4) if host else 0.0

    special_char_count = sum(
        1 for ch in after_scheme if not ch.isalnum() and ch not in {"/", "."}
    )

    matched_keywords = _find_suspicious_keywords(parsed)
    impersonated_brands = _detect_brand_impersonation(parsed)
    suspicious_extensions = _find_suspicious_extensions(parsed)

    is_shortener = 1 if parsed.registered_domain in URL_SHORTENER_DOMAINS else 0
    has_suspicious_tld = 1 if parsed.tld in SUSPICIOUS_TLDS else 0

    return URLFeatures(
        url_length=len(raw),
        hostname_length=len(host),
        path_length=len(parsed.path),
        query_length=len(parsed.query),
        dot_count=raw.count("."),
        hyphen_count_url=raw.count("-"),
        hyphen_count_host=host.count("-"),
        at_symbol_count=raw.count("@"),
        double_slash_in_path=double_slash_count,
        underscore_count=raw.count("_"),
        percent_encoded_count=len(_PERCENT_ENCODING_RE.findall(raw)),
        digit_count_host=digit_count_host,
        digit_ratio_host=digit_ratio_host,
        special_char_count=special_char_count,
        query_param_count=len(parsed.query_params),
        subdomain_count=len(parsed.subdomain_labels),
        subdomain_length=len(parsed.subdomain),
        uses_https=1 if parsed.uses_https else 0,
        has_explicit_scheme=1 if parsed.has_explicit_scheme else 0,
        has_ip_address=1 if parsed.is_ip_address else 0,
        has_non_standard_port=1 if parsed.has_non_standard_port else 0,
        has_punycode=1 if parsed.is_punycode else 0,
        suspicious_keyword_count=len(matched_keywords),
        brand_impersonation_count=len(impersonated_brands),
        is_url_shortener=is_shortener,
        has_suspicious_tld=has_suspicious_tld,
        has_suspicious_extension=1 if suspicious_extensions else 0,
        hostname_entropy=calculate_shannon_entropy(host_core),
        matched_keywords=matched_keywords,
        impersonated_brands=impersonated_brands,
        suspicious_extensions=suspicious_extensions,
    )


def extract_feature_vector(url: str) -> dict[str, float] | None:
    """Parse a raw URL string and return its ML feature dictionary, or None if invalid."""
    try:
        parsed = validate_and_parse_url(url)
    except (ValueError, TypeError):
        return None
    return extract_features(parsed).to_ml_dict()
