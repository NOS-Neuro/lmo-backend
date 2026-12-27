"""Checks that a public scan request names a real business and its own website.

The free scan is meant for businesses with their own site. These rules turn
away placeholder company names ("No Company", "test") and links to platforms
that are not a business's own website (YouTube, TikTok, Instagram, itch.io,
link-in-bio pages, marketplaces, URL shorteners and similar).

To block another platform, add its domain to the matching category in
``BLOCKED_DOMAINS``. A domain blocks itself and every subdomain
(``itch.io`` also blocks ``someone.itch.io``). For brands that run one site
per country (google.ca, amazon.co.uk), add the bare name to
``BLOCKED_BRANDS`` instead.

The frontend keeps a copy of these lists in ``src/lib/scan-input-rules.js``
(lmo-frontend) for instant feedback. This module is the source of truth: keep
the two in step when you change either.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Dict, Optional, Tuple
from urllib.parse import urlsplit


# Category label -> domains. The label is used in the visitor-facing message.
BLOCKED_DOMAINS: Dict[str, Tuple[str, ...]] = {
    "social media page": (
        "facebook.com", "fb.com", "fb.me", "instagram.com", "instagr.am",
        "tiktok.com", "x.com", "twitter.com", "linkedin.com", "lnkd.in",
        "pinterest.com", "pin.it", "snapchat.com", "threads.net", "threads.com",
        "reddit.com", "redd.it", "tumblr.com", "bsky.app", "mastodon.social",
        "discord.com", "discord.gg", "t.me", "telegram.me", "telegram.org",
        "whatsapp.com", "wa.me", "quora.com", "vk.com", "weibo.com",
    ),
    "video or streaming page": (
        "youtube.com", "youtu.be", "vimeo.com", "twitch.tv", "dailymotion.com",
        "kick.com", "rumble.com",
    ),
    "link-in-bio page": (
        "linktr.ee", "linktree.com", "beacons.ai", "bio.link", "lnk.bio",
        "taplink.cc", "campsite.bio", "solo.to", "linkin.bio", "about.me",
        "allmylinks.com", "carrd.co", "msha.ke", "hoo.be",
    ),
    "marketplace or directory listing": (
        "etsy.com", "fiverr.com", "upwork.com", "craigslist.org", "kijiji.ca",
        "aliexpress.com", "alibaba.com", "temu.com", "mercadolivre.com.br",
        "mercadolibre.com", "yelp.com", "yelp.ca", "g.page", "goo.gl",
        "maps.app.goo.gl", "yellowpages.com", "yellowpages.ca",
    ),
    "short link": (
        "bit.ly", "tinyurl.com", "t.co", "ow.ly", "buff.ly", "rebrand.ly",
        "cutt.ly", "is.gd", "shorturl.at", "tiny.cc",
    ),
    "game or app store page": (
        "itch.io", "gamejolt.com", "newgrounds.com", "roblox.com",
        "scratch.mit.edu", "steampowered.com", "steamcommunity.com",
        "kongregate.com", "crazygames.com", "poki.com", "apps.apple.com",
    ),
    "file, code or blog platform page": (
        "dropbox.com", "notion.site", "notion.so", "medium.com", "github.com",
        "gitlab.com", "blogspot.com", "neocities.org", "glitch.me", "repl.co",
        "replit.app", "replit.com", "000webhostapp.com",
    ),
}

# Brands blocked on any country domain (google.com, google.ca, amazon.co.uk ...).
BLOCKED_BRANDS: Dict[str, str] = {
    "google": "Google page",
    "bing": "search engine",
    "yahoo": "search engine",
    "duckduckgo": "search engine",
    "baidu": "search engine",
    "amazon": "marketplace or directory listing",
    "ebay": "marketplace or directory listing",
    "tripadvisor": "marketplace or directory listing",
}

# Compared after lower-casing and dropping everything but letters and digits.
PLACEHOLDER_NAMES = frozenset(
    re.sub(r"[^a-z0-9]", "", name)
    for name in (
        "no company", "nocompany", "no business", "no name", "noname", "none",
        "n/a", "na", "nil", "null", "undefined", "unknown", "nothing", "nobody",
        "test", "testing", "test company", "test business", "tester", "demo",
        "sample", "example", "example company", "scratch", "asdf", "asdfgh",
        "qwerty", "abc", "abcd", "xyz", "xxx", "aaa", "blah", "foo", "bar",
        "foobar", "company", "my company", "your company", "the company",
        "business", "my business", "your business", "business name",
        "company name", "name", "me", "myself", "personal", "individual",
        "private", "self", "self employed", "freelancer", "student", "nope",
        "no", "yes", "hi", "hello", "lol", "idk", "dunno", "anonymous", "anon",
    )
)

NAME_MESSAGE = (
    "Please enter your business's real name. The scan looks it up in AI "
    "answers, so a placeholder like \"No Company\" or \"test\" won't work."
)
WEBSITE_FORMAT_MESSAGE = (
    "Please enter your business's website address, for example "
    "https://yourbusiness.com."
)
WEBSITE_PLATFORM_MESSAGE = (
    "That looks like a {label}. The scan needs your business's own website, "
    "for example https://yourbusiness.com. No website yet? Contact us and "
    "we'll help."
)

_TLD_LIKE = {"com", "co", "org", "net", "gov", "edu", "ac"}


def check_business_name(name: Optional[str]) -> Optional[str]:
    """Return a visitor-facing message if the name is not a real business name."""
    value = (name or "").strip()
    if len(value) < 2 or not re.search(r"[^\W\d_]", value):
        return NAME_MESSAGE
    if re.sub(r"[^a-z0-9]", "", value.lower()) in PLACEHOLDER_NAMES:
        return NAME_MESSAGE
    return None


def _domain_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _brand_label(host: str) -> Optional[str]:
    labels = host.split(".")
    for i, label in enumerate(labels[:-1]):
        if label in BLOCKED_BRANDS:
            rest = labels[i + 1:]
            if rest and all(len(part) <= 2 or part in _TLD_LIKE for part in rest):
                return BLOCKED_BRANDS[label]
    return None


def blocked_platform(host: str) -> Optional[str]:
    """Return the category label if the host is a blocked platform, else None."""
    host = (host or "").lower().strip().rstrip(".")
    for label, domains in BLOCKED_DOMAINS.items():
        if any(_domain_matches(host, d) for d in domains):
            return label
    return _brand_label(host)


def check_website(url: Optional[str]) -> Optional[str]:
    """Return a visitor-facing message if the URL is not a business's own site."""
    try:
        parts = urlsplit(str(url or "").strip())
        host = (parts.hostname or "").lower().rstrip(".")
    except ValueError:
        return WEBSITE_FORMAT_MESSAGE

    if parts.scheme not in ("http", "https") or not host:
        return WEBSITE_FORMAT_MESSAGE
    if "." not in host or host == "localhost" or host.endswith(".localhost"):
        return WEBSITE_FORMAT_MESSAGE
    try:
        ipaddress.ip_address(host.strip("[]"))
        return WEBSITE_FORMAT_MESSAGE
    except ValueError:
        pass

    label = blocked_platform(host)
    if label:
        article = "an" if label[0].lower() in "aeiou" else "a"
        return WEBSITE_PLATFORM_MESSAGE.format(label=f"{article} {label}")
    return None


def check_scan_request(business_name: Optional[str], website: Optional[str]) -> Optional[str]:
    """Return the first visitor-facing problem with a scan request, or None."""
    return check_business_name(business_name) or check_website(website)
