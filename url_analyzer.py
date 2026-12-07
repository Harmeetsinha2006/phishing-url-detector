"""
url_analyzer.py
---------------
Safe, offline URL validation and structural parsing module.

Security Guarantees:
- Performs strictly local string, regex, and standard-library parsing.
- NEVER makes network requests, DNS lookups, or HTTP connections.
- NEVER visits URLs or executes website scripts.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urlsplit

MAX_URL_LENGTH = 2048

# Dangerous or non-web schemes that should be rejected immediately with guidance.
DISALLOWED_SCHEMES = ("javascript:", "data:", "vbscript:", "file:", "blob:")

# Common multi-part public suffixes so we split domains like example.co.uk accurately offline.
MULTI_PART_TLDS = {
    "co.uk",
    "org.uk",
    "ac.uk",
    "gov.uk",
    "net.uk",
    "com.au",
    "net.au",
    "org.au",
    "edu.au",
    "gov.au",
    "co.in",
    "net.in",
    "org.in",
    "gov.in",
    "ac.in",
    "co.jp",
    "ne.jp",
    "or.jp",
    "com.br",
    "com.mx",
    "co.nz",
    "co.za",
    "com.sg",
    "com.hk",
}

_HEX_IPV4_RE = re.compile(r"^(0x[0-9a-f]{1,2}\.){3}0x[0-9a-f]{1,2}$", re.IGNORECASE)
_OCTAL_IPV4_RE = re.compile(r"^(0[0-7]{1,3}\.){3}0[0-7]{1,3}$")
_DOMAIN_LABEL_RE = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$", re.IGNORECASE)


@dataclass
class URLAnalysisResult:
    """Structured breakdown of a validated URL without touching the network."""

    raw_url: str
    normalized_url: str
    scheme: str
    has_explicit_scheme: bool
    uses_https: bool
    netloc: str
    hostname: str
    port: int | None
    has_non_standard_port: bool
    has_userinfo: bool
    is_ip_address: bool
    ip_type: str
    subdomain: str
    registered_domain: str
    tld: str
    subdomain_labels: list[str] = field(default_factory=list)
    path: str = ""
    query: str = ""
    fragment: str = ""
    query_params: dict[str, list[str]] = field(default_factory=dict)
    is_punycode: bool = False
    sanitized_summary: str = ""


def _detect_ip_host(hostname: str) -> tuple[bool, str]:
    """
    Determine whether a hostname is an IPv4, IPv6, or obfuscated IP address.

    Hackers sometimes replace recognizable domain names with raw IP addresses
    (e.g., 192.168.1.45, integer IP 2130706433, or hex 0x7f.0x0.0x0.0x1)
    to hide the destination host.
    """
    if not hostname:
        return False, ""

    # Standard IPv4 or IPv6 check via Python's ipaddress module.
    try:
        ip_obj = ipaddress.ip_address(hostname)
        return True, f"IPv{ip_obj.version}"
    except ValueError:
        pass

    # Purely numeric integer IP (e.g., http://2130706433/login)
    if hostname.isdigit():
        value = int(hostname)
        if 0 <= value <= 0xFFFFFFFF:
            return True, "Obfuscated IPv4 (Decimal)"

    # Hexadecimal dotted IPv4 (e.g., 0x5b.0x86.0xd0.0x37)
    if _HEX_IPV4_RE.match(hostname):
        return True, "Obfuscated IPv4 (Hex)"

    # Octal dotted IPv4 (e.g., 0177.0000.0000.0001)
    if _OCTAL_IPV4_RE.match(hostname):
        return True, "Obfuscated IPv4 (Octal)"

    return False, ""


def _split_domain_parts(hostname: str) -> tuple[str, str, str, list[str]]:
    """
    Split a standard domain name into (subdomain, registered_domain, tld, subdomain_labels).

    Example:
        'login.secure.example.co.uk' ->
        subdomain='login.secure', registered_domain='example.co.uk', tld='co.uk',
        subdomain_labels=['login', 'secure']
    """
    labels = [part for part in hostname.split(".") if part]
    if len(labels) < 2:
        return "", hostname, "", []

    last_two = ".".join(labels[-2:])
    if len(labels) >= 3 and last_two in MULTI_PART_TLDS:
        tld = last_two
        registered_domain = ".".join(labels[-3:])
        sub_labels = labels[:-3]
    else:
        tld = labels[-1]
        registered_domain = ".".join(labels[-2:])
        sub_labels = labels[:-2]

    subdomain = ".".join(sub_labels)
    return subdomain, registered_domain, tld, sub_labels


def _validate_hostname_labels(hostname: str) -> None:
    """Validate that a non-IP hostname looks like a syntactically valid domain name."""
    if "." not in hostname:
        raise ValueError(
            "Invalid URL host: a valid domain name with a top-level domain (e.g., example.com) "
            "or an IP address is required."
        )

    labels = hostname.split(".")
    if any(not label for label in labels):
        raise ValueError("Invalid URL host: empty domain label detected (consecutive dots).")

    for label in labels:
        if not _DOMAIN_LABEL_RE.match(label):
            raise ValueError(
                "Invalid URL host: domain labels may only contain letters, digits, and hyphens."
            )

    # Top-level domain cannot be purely numeric unless it was handled as an IP.
    if labels[-1].isdigit():
        raise ValueError("Invalid URL host: top-level domain cannot be purely numeric.")


def sanitize_url_for_history(
    scheme: str,
    hostname: str,
    port: int | None,
    path: str,
    query_params: dict[str, list[str]],
) -> str:
    """
    Create a privacy-safe summary of a scanned URL for local scan history.

    Why this matters:
    Full URLs can contain session tokens, password-reset keys, email addresses,
    or personal search queries. Before storing anything locally, we strip userinfo,
    fragments, and query parameter values—keeping only the host, path, and query key names.
    """
    scheme_prefix = f"{scheme}://" if scheme else "http(omitted)://"
    host_part = f"[{hostname}]" if ":" in hostname else hostname
    port_part = f":{port}" if port is not None else ""
    safe_path = path if path else "/"
    if len(safe_path) > 60:
        safe_path = safe_path[:57] + "..."

    if query_params:
        keys = sorted(query_params.keys())[:4]
        suffix = "&..." if len(query_params) > 4 else ""
        query_part = "?" + "&".join(f"{k}=<redacted>" for k in keys) + suffix
    else:
        query_part = ""

    return f"{scheme_prefix}{host_part}{port_part}{safe_path}{query_part}"


def validate_and_parse_url(raw_url: str) -> URLAnalysisResult:
    """
    Validate user-supplied URL input and extract structural components safely.

    Beginner-friendly explanation:
    1. Clean whitespace and check basic safety limits (length, control characters).
    2. Reject script/data schemes like 'javascript:' or 'data:'.
    3. Use Python's standard `urlsplit()` to break the URL into scheme, host, port,
       path, and query parameters—without ever connecting to the internet.
    4. Detect whether the host is an IP address or a regular domain name, and split
       the domain into subdomain, registered domain, and TLD.
    """
    if not isinstance(raw_url, str):
        raise TypeError("URL input must be a string.")

    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("Please enter a website URL to analyze.")

    if len(cleaned) > MAX_URL_LENGTH:
        raise ValueError(f"URL exceeds maximum supported length of {MAX_URL_LENGTH} characters.")

    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("Invalid URL format: URLs cannot contain spaces or control characters.")

    lowered = cleaned.lower()
    if lowered.startswith(DISALLOWED_SCHEMES):
        raise ValueError(
            "Unsupported or potentially unsafe non-web URI scheme detected "
            "(only HTTP/HTTPS web URLs are analyzed)."
        )

    has_explicit_scheme = "://" in cleaned
    if has_explicit_scheme:
        scheme_candidate = cleaned.split("://", 1)[0].lower()
        if scheme_candidate not in {"http", "https"}:
            raise ValueError(
                f"Unsupported URL scheme '{scheme_candidate}://'. Please use http:// or https://."
            )
        parse_target = cleaned
    else:
        # Normalize temporarily for parsing so scheme-less inputs like 'example.com/login' work.
        parse_target = f"http://{cleaned}"

    try:
        split_res = urlsplit(parse_target)
    except ValueError as exc:
        raise ValueError("Invalid URL syntax.") from exc

    if not split_res.netloc:
        raise ValueError("Invalid URL format: missing domain name or host.")

    # Extract port safely (urlsplit raises ValueError on malformed ports like :abc or :99999).
    try:
        port = split_res.port
    except ValueError as exc:
        raise ValueError("Invalid URL port number.") from exc

    hostname = (split_res.hostname or "").lower().rstrip(".")
    if not hostname:
        raise ValueError("Invalid URL format: could not extract a valid hostname.")

    has_userinfo = "@" in split_res.netloc
    scheme = split_res.scheme.lower() if has_explicit_scheme else ""
    uses_https = scheme == "https"
    has_non_standard_port = port is not None and port not in {80, 443}

    is_ip_address, ip_type = _detect_ip_host(hostname)
    if is_ip_address:
        subdomain = ""
        registered_domain = hostname
        tld = ""
        subdomain_labels: list[str] = []
    else:
        _validate_hostname_labels(hostname)
        subdomain, registered_domain, tld, subdomain_labels = _split_domain_parts(hostname)

    is_punycode = any(label.startswith("xn--") for label in hostname.split("."))
    query_params = parse_qs(split_res.query, keep_blank_values=True)

    normalized_url = cleaned if has_explicit_scheme else f"http://{cleaned}"
    sanitized_summary = sanitize_url_for_history(
        scheme=scheme,
        hostname=hostname,
        port=port,
        path=split_res.path,
        query_params=query_params,
    )

    return URLAnalysisResult(
        raw_url=cleaned,
        normalized_url=normalized_url,
        scheme=scheme,
        has_explicit_scheme=has_explicit_scheme,
        uses_https=uses_https,
        netloc=split_res.netloc,
        hostname=hostname,
        port=port,
        has_non_standard_port=has_non_standard_port,
        has_userinfo=has_userinfo,
        is_ip_address=is_ip_address,
        ip_type=ip_type,
        subdomain=subdomain,
        registered_domain=registered_domain,
        tld=tld,
        subdomain_labels=subdomain_labels,
        path=split_res.path,
        query=split_res.query,
        fragment=split_res.fragment,
        query_params=query_params,
        is_punycode=is_punycode,
        sanitized_summary=sanitized_summary,
    )
