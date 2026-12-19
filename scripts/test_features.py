"""Reproduce six known FeatureExtraction defects, plus the offline failure mode.

Run from anywhere:
    python scripts/test_features.py

Writes : reports/feature_tests_results.json
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feature import FeatureExtraction  # noqa: E402

warnings.filterwarnings("ignore")
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
out: dict = {}


def bare(url: str, domain: str | None = None, text: str = "") -> FeatureExtraction:
    """Build an instance without running __init__ (no network access)."""
    obj = object.__new__(FeatureExtraction)
    obj.url = url
    obj.domain = domain if domain is not None else ""
    obj.response = type("R", (), {"text": text, "history": []})()
    obj.whois_response = ""
    obj.soup = ""
    return obj


# 1. UsingIp parses the whole URL instead of the host.
out["UsingIp_full_url"] = bare("http://122.166.50.118/x").UsingIp()
out["UsingIp_bare_ip"] = bare("122.166.50.118").UsingIp()

# 2. HTTPSDomainURL checks the netloc, where the scheme never appears.
out["HTTPSDomainURL_https_site"] = bare(
    "https://example.com/", domain="example.com"
).HTTPSDomainURL()
out["HTTPSDomainURL_http_site"] = bare(
    "http://example.com/", domain="example.com"
).HTTPSDomainURL()

# 3. SubDomains counts dots in the whole URL, including path and query.
out["SubDomains_path_dots"] = bare(
    "https://a.com/p.html?x=1.2.3"
).SubDomains()
out["SubDomains_simple"] = bare("https://a.com/").SubDomains()

# 4. The shortUrl regex contains `t\.co`, which also matches `att.com`.
out["shortUrl_att"] = bare("https://www.att.com/").shortUrl()
out["shortUrl_tinyurl"] = bare("https://tinyurl.com/abc").shortUrl()

# 5. InfoEmail's regex is a character class, not a literal email pattern.
out["InfoEmail_plain_text"] = bare(
    "https://example.com/", text="hello world no email"
).InfoEmail()

# 6. AbnormalURL compares an HTML string to a WHOIS object: always unequal.
obj = bare("https://example.com/", text="<html>hello</html>")
obj.whois_response = {"domain_name": "example.com"}
out["AbnormalURL_always"] = obj.AbnormalURL()

# 7. Bonus: IframeRedirection only matches a bare `<iframe>` tag.
out["Iframe_src_attr"] = bare(
    "https://example.com/", text='<iframe src="https://evil.example/"></iframe>'
).IframeRedirection()
out["Iframe_bare"] = bare(
    "https://example.com/", text="<iframe></iframe>"
).IframeRedirection()

# 8. Offline degradation: every outbound lookup fails.
def boom(*args, **kwargs):
    raise RuntimeError("network disabled")


with patch("feature.requests.get", boom), patch(
    "feature.whois.whois", boom
), patch("feature.search", boom):
    offline = FeatureExtraction("https://example.com")
    feats = offline.getFeaturesList()

out["offline_degradation"] = {
    "minus1": feats.count(-1),
    "zero": feats.count(0),
    "plus1": feats.count(1),
    "total": len(feats),
}
out["offline_features"] = feats
out["offline_names"] = list(offline.getFeatureDetails().keys())

print(json.dumps(out, indent=2))
with (REPORTS / "feature_tests_results.json").open(
    "w", encoding="utf-8"
) as fh:
    json.dump(out, fh, indent=2)
