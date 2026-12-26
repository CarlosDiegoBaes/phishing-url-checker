"""A short list of domains whose owner is well known.

The training data labels only homepages as legitimate, so the model reads an
ordinary subdomain such as ``docs.google.com`` as a phishing sign. This list
corrects that for a few large sites. A match says who owns the hostname. It
does not say the page is safe, because people can share harmful files, forms,
and redirects on a site they do not own.
"""

from __future__ import annotations

import re

from phishguard.features import hostname_of

KNOWN_DOMAINS: frozenset[str] = frozenset(
    {
        "amazon.com",
        "apple.com",
        "bankofamerica.com",
        "chase.com",
        "github.com",
        "google.com",
        "grossmont.edu",
        "icloud.com",
        "irs.gov",
        "linkedin.com",
        "live.com",
        "microsoft.com",
        "microsoftonline.com",
        "netflix.com",
        "office.com",
        "paypal.com",
        "python.org",
        "wellsfargo.com",
        "wikipedia.org",
    }
)

# Anyone can publish a whole site or app here, so the owner's name means little.
USER_SITES: frozenset[str] = frozenset({"script.google.com", "sites.google.com"})

_AMBIGUOUS = re.compile(r"[\\\s\x00-\x1f\x7f]")
_PLAIN_HOST = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)+")


def known_domain(url: str) -> str | None:
    """Return the known domain that owns this URL's hostname, or ``None``.

    The hostname must equal a listed domain or end with a dot and that domain,
    so ``google.com.evil.tk`` and ``evilgoogle.com`` do not match. A hostname
    with any unusual character is refused. So is a URL with a backslash or a
    control character, because browsers and Python disagree about where the
    hostname ends in ``https://evil.com\\@google.com``. Only web links match.
    """
    if _AMBIGUOUS.search(url):
        return None
    if "://" in url and not url.lower().startswith(("http://", "https://")):
        return None
    try:
        host = hostname_of(url)
    except ValueError:
        return None
    if not _PLAIN_HOST.fullmatch(host):
        return None
    labels = host.split(".")
    suffixes = {".".join(labels[start:]) for start in range(len(labels))}
    if suffixes & USER_SITES:
        return None
    return next(iter(suffixes & KNOWN_DOMAINS), None)
