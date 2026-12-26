"""Known-domain matching, including the tricks used to imitate one."""

from __future__ import annotations

import pytest

from phishguard.known import known_domain
from phishguard.models import LogisticModel
from phishguard.pipeline import Pipeline
from phishguard.verdict import RiskLevel


@pytest.mark.parametrize(
    ("url", "owner"),
    [
        ("https://google.com", "google.com"),
        ("https://docs.google.com/document/d/abc", "google.com"),
        ("https://accounts.google.com:443/signin", "google.com"),
        ("https://LOGIN.MicrosoftOnline.com/common", "microsoftonline.com"),
        ("www.paypal.com/signin", "paypal.com"),
    ],
)
def test_real_subdomains_match(url: str, owner: str) -> None:
    assert known_domain(url) == owner


@pytest.mark.parametrize(
    "url",
    [
        "https://google.com.evil.tk",
        "https://docs.google.com.evil.tk/login",
        "https://evilgoogle.com",
        "https://docs-google.com",
        "https://google.com@evil.tk/",
        "https://google.com:pass@evil.tk/",
        "https://evil.tk/google.com",
        "https://evil.tk?next=.google.com",
        "https://evil.tk#.google.com",
        "https://evil.tk\\.google.com",
        "https://evil.tk\\@docs.google.com",
        "https://evil.tk\t\\@docs.google.com",
        "https://evil.tk%2f.google.com",
        "javascript://google.com/%0aalert(1)",
        "evil.tk://docs.google.com",
        "https://gооgle.com",
        "https://xn--ggle-55da.com",
        "https://sites.google.com/view/free-prize",
        "https://script.google.com/macros/s/abc/exec",
        "https://bit.ly/3xYz",
        "https://[broken",
        "",
    ],
)
def test_lookalikes_and_user_sites_do_not_match(url: str) -> None:
    assert known_domain(url) is None


def test_known_domain_changes_the_verdict_but_not_the_score(
    training_urls: list[str], training_labels: list[int]
) -> None:
    pipeline = Pipeline(model=LogisticModel(), threshold=0.0)
    pipeline.fit(training_urls, training_labels)
    known = pipeline.score("https://accounts.google.com")
    assert known.level is RiskLevel.KNOWN_DOMAIN
    assert "google.com" in known.reasons[0]
    expected = pipeline.model.predict_proba(pipeline.transform(["https://accounts.google.com"]))
    assert known.probability == pytest.approx(float(expected[0]))
    fake = pipeline.score("https://accounts.google.com.evil.tk")
    assert fake.level is not RiskLevel.KNOWN_DOMAIN
