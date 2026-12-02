"""Make a request through a Bright Data proxy.

Set the Bright Data zone credentials in a local .env file (see .env.example),
then run: python bright_data_proxy_example.py [URL]

Use this only for sites and data you are authorized to access. Bright Data IP
rotation behavior depends on the zone and username settings in your account.
"""

from __future__ import annotations

import os
import sys
from urllib.parse import quote

import requests
from dotenv import load_dotenv


DEFAULT_URL = "https://example.com/"


def get_proxy_config() -> dict[str, str]:
    """Build the HTTP and HTTPS proxy URLs from Bright Data zone credentials."""
    load_dotenv()

    host = os.getenv("BRIGHT_DATA_PROXY_HOST", "brd.superproxy.io")
    port = os.getenv("BRIGHT_DATA_PROXY_PORT", "33335")
    username = os.getenv("BRIGHT_DATA_PROXY_USERNAME")
    password = os.getenv("BRIGHT_DATA_PROXY_PASSWORD")

    if not username or not password:
        raise RuntimeError(
            "Set BRIGHT_DATA_PROXY_USERNAME and BRIGHT_DATA_PROXY_PASSWORD "
            "in your environment or local .env file."
        )

    # Encode credentials so special characters do not break the proxy URL.
    proxy_url = (
        f"http://{quote(username, safe='')}:{quote(password, safe='')}"
        f"@{host}:{port}"
    )
    return {"http": proxy_url, "https": proxy_url}


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL

    try:
        proxies = get_proxy_config()
        response = requests.get(
            url,
            proxies=proxies,
            timeout=(15, 45),
            # Keep certificate verification enabled.
        )
        print(f"HTTP status: {response.status_code}")
        print(f"Final URL: {response.url}")
        response.raise_for_status()
        print("\nResponse preview:")
        print(response.text[:1000])
        return 0
    except requests.RequestException as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
