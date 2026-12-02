"""
Replicates the browser request to https://www.adidas.co.in/black_friday
and extracts the URLs on the page.

Cookies are NOT hard-coded. Provide them in ONE of these ways (checked in order):
  1. cookies.json        {"name": "value", ...} next to this script
  2. env var ADIDAS_COOKIE   "name=value; name2=value2; ..."
  3. adidas_cookie.txt   same format as the env var, next to this script
Copy the cookie header from Chrome DevTools > Network > the request > Request Headers.

By default the short-lived Akamai bot-protection cookies (_abck, bm_*) are dropped
so the server issues fresh ones (kept in a requests Session). Use --keep-bot-cookies
to send them exactly as copied.

Usage:
  python scrape_adidas.py
  python scrape_adidas.py --keep-bot-cookies
  python scrape_adidas.py --impersonate        # needs: pip install curl_cffi
  python scrape_adidas.py --log-file req.log   # where the request log is written
  python scrape_adidas.py --show-secrets       # log full cookie/auth values (careful!)
"""
import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

URL = "https://www.adidas.co.in/black_friday"
HERE = Path(__file__).resolve().parent

# Cookies that expire quickly / are tied to the browser session (Akamai Bot Manager)
BOT_COOKIES = {"_abck", "bm_lso", "bm_so", "bm_s", "bm_sz", "ak_bmsc", "bm_sv"}

HEADERS = {
    "accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/jxl,"
              "image/avif,image/webp,image/apng,*/*;q=0.8,"
              "application/signed-exchange;v=b3;q=0.7",
    "accept-language": "en-US,en;q=0.9",
    "cache-control": "max-age=0",
    "priority": "u=0, i",
    "referer": "https://www.adidas.co.in/",
    "sec-ch-ua": '"Chromium";v="158", "Not.A/Brand";v="24", "Google Chrome";v="158"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"macOS"',
    "sec-fetch-dest": "document",
    "sec-fetch-mode": "navigate",
    "sec-fetch-site": "same-origin",
    "sec-fetch-user": "?1",
    "upgrade-insecure-requests": "1",
    "user-agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36",
}

PRODUCT_RE = re.compile(r'(/[A-Za-z0-9\-_/]+/[A-Z]{2}\d{4}\.html)')


logger = logging.getLogger("adidas")
SHOW_SECRETS = False
SENSITIVE_HEADERS = {"cookie", "set-cookie", "authorization", "proxy-authorization"}


def mask(value: str) -> str:
    """Hide most of a secret value unless --show-secrets is set."""
    if SHOW_SECRETS or len(value) <= 8:
        return value
    return f"{value[:6]}...<{len(value)} chars>"


def mask_cookie_header(header: str) -> str:
    parts = []
    for part in header.split(";"):
        name, sep, value = part.strip().partition("=")
        parts.append(f"{name}={mask(value)}" if sep else name)
    return "; ".join(parts)


def format_headers(headers) -> str:
    lines = []
    for k, v in dict(headers).items():
        if k.lower() == "cookie":
            v = mask_cookie_header(v)
        elif k.lower() in SENSITIVE_HEADERS:
            v = mask(v)
        lines.append(f"    {k}: {v}")
    return "\n".join(lines)


def setup_logging(log_file: str):
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(console)
    logger.addHandler(fh)


def parse_cookie_string(raw: str) -> dict:
    cookies = {}
    for part in raw.strip().strip("'\"").split(";"):
        part = part.strip()
        if not part:
            continue
        name, _, value = part.partition("=")  # split on the FIRST '=' only
        cookies[name.strip()] = value
    return cookies


def load_cookies() -> dict:
    f = HERE / "cookies.json"
    if f.exists():
        return json.loads(f.read_text())
    raw = os.environ.get("ADIDAS_COOKIE", "")
    if not raw:
        f = HERE / "adidas_cookie.txt"
        if f.exists():
            raw = f.read_text()
    return parse_cookie_string(raw) if raw else {}


def fetch(url: str, cookies: dict, impersonate: bool):
    if impersonate:
        from curl_cffi import requests as cffi
        s = cffi.Session(impersonate="chrome")
        client = "curl_cffi (impersonate=chrome)"
    else:
        import requests
        s = requests.Session()
        client = "requests"
    s.headers.update(HEADERS)
    for k, v in cookies.items():
        s.cookies.set(k, v, domain="www.adidas.co.in")

    logger.info("REQUEST  GET %s  [client: %s]", url, client)
    logger.debug("Request headers (configured):\n%s", format_headers(HEADERS))
    logger.debug("Cookies (%d):\n%s", len(cookies),
                 "\n".join(f"    {k}={mask(v)}" for k, v in cookies.items()))

    t0 = time.perf_counter()
    resp = s.get(url, timeout=30)
    elapsed = time.perf_counter() - t0

    # Headers the client actually put on the wire (available for requests; best effort for curl_cffi)
    sent = getattr(getattr(resp, "request", None), "headers", None)
    if sent:
        logger.debug("Request headers (actually sent):\n%s", format_headers(sent))

    for r in getattr(resp, "history", []) or []:
        logger.info("REDIRECT %s %s -> %s", r.status_code, r.url, r.headers.get("location"))

    logger.info("RESPONSE %s %s  (%.2fs, %d bytes)", resp.status_code, resp.url,
                elapsed, len(resp.content))
    logger.debug("Response headers:\n%s", format_headers(resp.headers))
    return resp


def extract_urls(html: str, base: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        links.add(urljoin(base, href))
    products = {urljoin(base, m) for m in PRODUCT_RE.findall(html)}
    images = {urljoin(base, i["src"]) for i in soup.find_all("img", src=True)}
    domain = urlparse(base).netloc
    return {
        "internal": sorted(l for l in links if urlparse(l).netloc == domain),
        "external": sorted(l for l in links if urlparse(l).netloc != domain),
        "products": sorted(products),
        "images": sorted(images),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impersonate", action="store_true",
                    help="mimic Chrome's TLS fingerprint via curl_cffi")
    ap.add_argument("--keep-bot-cookies", action="store_true",
                    help="send _abck / bm_* cookies as copied instead of dropping them")
    ap.add_argument("--save-html", default="black_friday.html")
    ap.add_argument("--log-file", default="adidas_request.log",
                    help="file for the detailed (DEBUG) request/response log")
    ap.add_argument("--show-secrets", action="store_true",
                    help="log full cookie / auth values instead of masking them")
    args = ap.parse_args()

    global SHOW_SECRETS
    SHOW_SECRETS = args.show_secrets
    setup_logging(args.log_file)

    cookies = load_cookies()
    if not cookies:
        print("Warning: no cookies found; Adidas will likely block this request.")
    elif not args.keep_bot_cookies:
        dropped = sorted(set(cookies) & BOT_COOKIES)
        cookies = {k: v for k, v in cookies.items() if k not in BOT_COOKIES}
        print(f"Loaded {len(cookies)} cookies (dropped bot-protection: {', '.join(dropped) or 'none'})")
    else:
        print(f"Loaded {len(cookies)} cookies (bot-protection cookies kept)")

    try:
        resp = fetch(URL, cookies, args.impersonate)
    except Exception as e:
        print(f"Request failed: {e}")
        sys.exit(1)

    print(f"Status: {resp.status_code}  ({len(resp.text)} bytes)")
    if resp.status_code in (403, 429) or "Access Denied" in resp.text[:2000]:
        print("Blocked by bot protection. Try --keep-bot-cookies with freshly copied "
              "cookies, or --impersonate.")
        sys.exit(2)

    Path(args.save_html).write_text(resp.text, encoding="utf-8")
    logger.info("Saved HTML to %s; detailed log in %s", args.save_html, args.log_file)
    data = extract_urls(resp.text, URL)

    print(f"Internal links: {len(data['internal'])}")
    print(f"Product links:  {len(data['products'])}")
    print(f"External links: {len(data['external'])}")
    print(f"Images:         {len(data['images'])}")
    print("\nSample internal links:")
    for u in data["internal"][:30]:
        print(" ", u)
    print("\nSample product links:")
    for u in data["products"][:30]:
        print(" ", u)


if __name__ == "__main__":
    main()
