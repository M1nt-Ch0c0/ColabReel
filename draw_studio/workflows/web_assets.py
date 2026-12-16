"""Public image discovery and bounded downloads for workflow steps."""
from __future__ import annotations

import html
import json
import re
import urllib.parse
from html.parser import HTMLParser

import requests

from ..network.public_fetch import (
    fetch_public_bytes as _fetch_public_bytes,
    validate_public_url as validate_public_url,
)
from ..network.routes import ProxyTransport, RouteSnapshot


MAX_WEB_HTML_BYTES = 2 * 1024 * 1024
MAX_WEB_IMAGE_BYTES = 12 * 1024 * 1024
_REAL_REQUESTS_SESSION = requests.Session


def fetch_public_bytes(
    url: str,
    *,
    max_bytes: int,
    timeout: int = 25,
    accept: str = "*/*",
    transport: ProxyTransport | None = None,
    route: RouteSnapshot | None = None,
) -> tuple[bytes, str, str]:
    factory = None if requests.Session is _REAL_REQUESTS_SESSION else requests.Session
    return _fetch_public_bytes(
        url,
        max_bytes=max_bytes,
        timeout=timeout,
        accept=accept,
        transport=transport,
        route=route,
        session_factory=factory,
    )


def sanitize_url(url: str, *, include_scheme: bool = True) -> str:
    """Strip userinfo, query parameters, and fragments so signed tokens never leak to LLMs or logs."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError:
        return ""
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        return ""
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    default_port = 443 if scheme == "https" else 80
    netloc = f"{host}:{port}" if port is not None and port != default_port else host
    path = parsed.path or "/"
    return f"{scheme}://{netloc}{path}" if include_scheme else f"{netloc}{path}"


_EMBEDDED_URL_RE = re.compile(r"https?://[^\s<>\"`\u3000-\u303f\uff00-\uffef]+", re.IGNORECASE)
_URL_TRAILING_PUNCT = ".,;:!?'\""
_URL_CLOSERS = {")": "(", "]": "[", "}": "{"}


def sanitize_text_urls(text: str) -> str:
    """Strip userinfo, query parameters, and fragments from any http(s):// URL embedded in text."""
    raw = str(text or "")
    if not raw or "://" not in raw:
        return raw

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        end = len(token)
        while end > 0:
            ch = token[end - 1]
            if ch in _URL_TRAILING_PUNCT:
                end -= 1
                continue
            opener = _URL_CLOSERS.get(ch)
            if opener is not None and token[:end].count(ch) > token[:end].count(opener):
                end -= 1
                continue
            break
        core = token[:end]
        suffix = token[end:]
        cleaned = sanitize_url(core, include_scheme=True)
        if not cleaned:
            cleaned = core.split("#", 1)[0].split("?", 1)[0]
            cleaned = re.sub(r"^(https?://)[^/@]+@", r"\1", cleaned, flags=re.IGNORECASE)
        return cleaned + suffix

    return _EMBEDDED_URL_RE.sub(_replace, raw)


def image_extension(data: bytes) -> str | None:
    if len(data) < 32:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8"):
        return ".jpg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    return None


class PageImageExtractor(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.title = ""
        self._in_title = False
        self._skip_depth = 0
        self.text_parts: list[str] = []
        self.images: list[dict[str, str]] = []
        self._seen_urls: set[str] = set()

    def _add_image(self, raw_url: str, alt: str = "", source: str = "img") -> None:
        u = str(raw_url or "").strip()
        if not u or u.startswith(("data:", "javascript:", "blob:")):
            return
        full = urllib.parse.urljoin(self.base_url, u)
        low = full.lower()
        if not low.startswith(("http://", "https://")):
            return
        if any(bad in low for bad in (".svg", ".ico", "favicon", "sprite", "1x1", "pixel.gif", "blank.gif")):
            return
        if full in self._seen_urls:
            return
        self._seen_urls.add(full)
        self.images.append({
            "url": full,
            "display_url": sanitize_url(full, include_scheme=False)[:180],
            "alt": sanitize_text_urls((alt or "").strip())[:160],
            "source": source,
        })

    @staticmethod
    def _best_from_srcset(srcset: str) -> str:
        best_url, best_w = "", -1
        for part in srcset.split(","):
            tokens = part.strip().split()
            if not tokens:
                continue
            u = tokens[0]
            w = 0
            if len(tokens) > 1 and tokens[1].endswith("w"):
                try:
                    w = int(tokens[1][:-1])
                except ValueError:
                    w = 0
            if w >= best_w:
                best_w = w
                best_url = u
        return best_url

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        ad = {k.lower(): (v or "") for k, v in attrs}
        if t in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
            return
        if t == "title":
            self._in_title = True
        elif t == "meta":
            prop = (ad.get("property") or ad.get("name") or "").lower()
            if prop in {"og:image", "twitter:image", "twitter:image:src"} and ad.get("content"):
                self._add_image(ad["content"], alt=self.title or prop, source="meta")
        elif t == "img":
            alt = ad.get("alt") or ad.get("title") or ""
            src = (
                ad.get("data-original")
                or ad.get("data-src")
                or ad.get("data-lazy-src")
                or self._best_from_srcset(ad.get("srcset") or "")
                or ad.get("src")
                or ""
            )
            self._add_image(src, alt=alt, source="img")
        elif t == "a":
            href = ad.get("href") or ""
            if re.search(r"\.(?:png|jpe?g|webp)(?:\?|$)", href, re.I):
                self._add_image(href, alt=ad.get("title") or "", source="link")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript", "svg"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        txt = " ".join(data.split())
        if not txt:
            return
        clean_txt = sanitize_text_urls(txt)
        if self._in_title:
            self.title = sanitize_text_urls((self.title + " " + clean_txt).strip())[:200]
        elif len(self.text_parts) < 120:
            self.text_parts.append(clean_txt[:200])


class WikimediaSearchError(RuntimeError):
    """An error or overload reported within a successful Action API response."""

    def __init__(self, code: str):
        self.code = code
        self.overloaded = code in {"cirrussearch-too-busy-error", "ratelimited", "maxlag"}
        super().__init__(f"Wikimedia Commons 检索失败（{code}）")


def search_wikimedia_images(
    query: str,
    limit: int = 10,
    *,
    transport: ProxyTransport | None = None,
    route: RouteSnapshot | None = None,
) -> list[dict[str, str]]:
    """Query Wikimedia Commons public API (no API key, no CAPTCHA, reliable thumbnails)."""
    q = str(query or "").strip()
    if not q:
        return []
    params = urllib.parse.urlencode({
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": "6",  # File:
        "gsrsearch": f"{q} filetype:bitmap",
        "gsrlimit": str(max(4, min(20, limit))),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "1280",
    })
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    raw, _, _ = fetch_public_bytes(
        url,
        max_bytes=MAX_WEB_HTML_BYTES,
        timeout=25,
        accept="application/json",
        transport=transport,
        route=route,
    )
    data = json.loads(raw.decode("utf-8", errors="replace"))
    if not isinstance(data, dict):
        raise WikimediaSearchError("invalid-response")
    if "error" in data:
        error = data["error"]
        code = str(error.get("code") or "") if isinstance(error, dict) else ""
        # Never put upstream error bodies or user credentials from query URLs in run logs.
        raise WikimediaSearchError(code if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", code) else "unknown-error")
    pages = (data.get("query") or {}).get("pages") or {}
    out: list[dict[str, str]] = []
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        ii = infos[0]
        mime = str(ii.get("mime") or "").lower()
        if mime not in {"image/jpeg", "image/png", "image/webp"}:
            continue
        img_url = str(ii.get("thumburl") or ii.get("url") or "").strip()
        if not img_url:
            continue
        title = str(page.get("title") or "").replace("File:", "").strip()
        desc = ""
        ext = ii.get("extmetadata") or {}
        if isinstance(ext.get("ImageDescription"), dict):
            desc = re.sub(r"<[^>]+>", " ", str(ext["ImageDescription"].get("value") or ""))
            desc = html.unescape(" ".join(desc.split()))[:180]
        out.append({
            "url": img_url,
            "display_url": sanitize_url(img_url, include_scheme=False)[:180],
            "alt": sanitize_text_urls(f"{title} — {desc}".strip(" —"))[:200],
            "page_url": str(ii.get("descriptionurl") or url),
            "source": "wikimedia",
        })
    return out
