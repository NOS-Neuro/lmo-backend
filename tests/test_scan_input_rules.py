import pytest

from scan_input_rules import (
    NAME_MESSAGE,
    WEBSITE_FORMAT_MESSAGE,
    blocked_platform,
    check_business_name,
    check_scan_request,
    check_website,
    social_profile_platform,
)


@pytest.mark.parametrize(
    "name",
    ["No Company", "no company", "NO-COMPANY", "N/A", "na", "test", "Testing", "scratch",
     "asdf", "Company", "My Business", "none", "  ", "", "1234", "--", "x"],
)
def test_placeholder_or_empty_names_are_rejected(name):
    assert check_business_name(name) == NAME_MESSAGE


@pytest.mark.parametrize(
    "name",
    ["Westway Tents", "Wills Transfer Limited", "3M Canada", "Maple Dental", "Thader moveis",
     "Qr sense", "Vizai", "Gulhane Jaipur", "Café Nové", "AB"],
)
def test_real_business_names_pass(name):
    assert check_business_name(name) is None


@pytest.mark.parametrize(
    "url,label",
    [
        ("https://www.youtube.com/@acme", "video or streaming page"),
        ("https://youtu.be/abc123", "video or streaming page"),
        ("https://x.com/acme", "social media page"),
        ("https://twitter.com/acme", "social media page"),
        ("https://www.linkedin.com/company/acme", "social media page"),
        ("https://albertcancode.itch.io/paper-minecraft-121-update", "game or app store page"),
        ("https://linktr.ee/acme", "link-in-bio page"),
        ("https://bit.ly/3abc", "short link"),
        ("https://www.etsy.com/shop/acme", "marketplace or directory listing"),
        ("https://www.amazon.ca/dp/B0001", "marketplace or directory listing"),
        ("https://www.amazon.co.uk/dp/B0001", "marketplace or directory listing"),
        ("https://google.com/", "Google page"),
        ("https://www.google.ca/maps/place/acme", "Google page"),
        ("https://sites.google.com/view/acme", "Google page"),
        ("https://github.com/acme/site", "file, code or blog platform page"),
    ],
)
def test_platform_links_are_rejected(url, label):
    message = check_website(url)
    assert message is not None
    assert label in message
    assert "own website" in message


@pytest.mark.parametrize(
    "url",
    [
        "https://westwaytents.com/",
        "https://www.willstransfer.com/",
        "http://www.qrsense.com.br/",
        "https://academy.realizemore.co.th/",
        "https://www.3mcanada.ca/3M/en_CA/company-ca/",
        "https://mapledentalsf.ca/",
        "https://www.vizai.io/",
        # Lookalike names that only contain a blocked word stay allowed.
        "https://max.com/",
        "https://mygoogleshop.com/",
        "https://youtubers-agency.com/",
        "https://amazonplumbing.ca/",
        "https://google.mybusinessdomain.com/",
    ],
)
def test_business_websites_pass(url):
    assert check_website(url) is None


@pytest.mark.parametrize(
    "url",
    ["ftp://acme.com", "https://localhost:3000", "http://127.0.0.1/", "https://[::1]/",
     "https://intranet/", "not a url", ""],
)
def test_non_public_or_malformed_urls_are_rejected(url):
    assert check_website(url) == WEBSITE_FORMAT_MESSAGE


def test_blocked_platform_matches_subdomains_only_on_dot_boundary():
    assert blocked_platform("someone.itch.io") == "game or app store page"
    assert blocked_platform("switch.io") is None
    assert blocked_platform("mat.co") is None


def test_check_scan_request_reports_name_before_website():
    assert check_scan_request("No Company", "https://www.tiktok.com/") == NAME_MESSAGE
    assert "social media page" in check_scan_request("Acme", "https://www.reddit.com/r/acme")
    assert check_scan_request("Acme", "https://www.tiktok.com/@acme") is None
    assert check_scan_request("Acme Corp", "https://acme.com") is None


@pytest.mark.parametrize(
    "url,platform",
    [
        ("https://www.instagram.com/thadermoveis/", "Instagram"),
        ("https://instagram.com/thadermoveis?igsh=abc123", "Instagram"),
        ("https://www.facebook.com/WestwayTents", "Facebook"),
        ("https://m.facebook.com/westway.tents/", "Facebook"),
        ("https://www.facebook.com/profile.php?id=100012345678", "Facebook"),
        ("https://www.tiktok.com/@thadermoveis", "TikTok"),
        ("https://tiktok.com/@thader.moveis/", "TikTok"),
    ],
)
def test_social_profile_links_are_allowed_and_tagged(url, platform):
    assert check_website(url) is None
    assert social_profile_platform(url) == platform


@pytest.mark.parametrize(
    "url,platform",
    [
        ("https://www.instagram.com/p/C1abcDEF/", "Instagram"),
        ("https://www.instagram.com/reel/C1abcDEF/", "Instagram"),
        ("https://www.instagram.com/reels/C1abcDEF/", "Instagram"),
        ("https://www.instagram.com/thadermoveis/p/C1abc/", "Instagram"),
        ("https://www.instagram.com/stories/thadermoveis/123/", "Instagram"),
        ("https://www.instagram.com/", "Instagram"),
        ("https://www.facebook.com/watch/?v=123", "Facebook"),
        ("https://www.facebook.com/acme/posts/123", "Facebook"),
        ("https://www.facebook.com/acme/videos/123", "Facebook"),
        ("https://www.facebook.com/share/abc123/", "Facebook"),
        ("https://www.facebook.com/groups/somegroup", "Facebook"),
        ("https://www.facebook.com/profile.php", "Facebook"),
        ("https://www.tiktok.com/@acme/video/7234567890", "TikTok"),
        ("https://www.tiktok.com/", "TikTok"),
        ("https://www.tiktok.com/acme", "TikTok"),
        ("https://www.tiktok.com/discover/pizza", "TikTok"),
    ],
)
def test_social_posts_and_non_profile_pages_are_refused(url, platform):
    message = check_website(url)
    assert message is not None
    assert platform in message
    assert "profile link" in message
    assert social_profile_platform(url) is None


def test_other_social_and_video_profiles_stay_blocked():
    assert "video or streaming page" in check_website("https://www.youtube.com/@acme")
    assert "social media page" in check_website("https://x.com/acme")
    assert "social media page" in check_website("https://www.linkedin.com/company/acme")
    assert social_profile_platform("https://www.youtube.com/@acme") is None
    assert social_profile_platform("https://acme.com/") is None
