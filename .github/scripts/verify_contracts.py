"""Run the same frontend client scenarios against the real ASGI app and Vite mock,
and verify the compiled production and mock web bundles."""
from __future__ import annotations

import http.client
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urljoin, urlparse

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from draw_studio.application import create_app
from tests.harness_fixture import stateful_model
from tests.http_fixture import serving


@dataclass
class HTMLAssets:
    has_root: bool = False
    external_scripts: list[str] = field(default_factory=list)
    inline_scripts: list[tuple[str, str]] = field(default_factory=list)
    stylesheet_links: list[str] = field(default_factory=list)
    modulepreload_links: list[str] = field(default_factory=list)


class _AssetHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.assets = HTMLAssets()
        self._inline_script_type: str | None = None
        self._inline_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_low = tag.lower()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}
        if attr_map.get("id") == "root":
            self.assets.has_root = True
        if tag_low == "script":
            if "src" in attr_map:
                self.assets.external_scripts.append(attr_map["src"].strip())
            else:
                self._inline_script_type = attr_map.get("type", "").strip().lower()
                self._inline_buf = []
        elif tag_low == "link":
            rels = set(attr_map.get("rel", "").lower().split())
            href = attr_map.get("href", "").strip()
            if "stylesheet" in rels:
                self.assets.stylesheet_links.append(href)
            if "modulepreload" in rels:
                self.assets.modulepreload_links.append(href)

    def handle_data(self, data: str) -> None:
        if self._inline_script_type is not None:
            self._inline_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._inline_script_type is not None:
            self.assets.inline_scripts.append((self._inline_script_type, "".join(self._inline_buf)))
            self._inline_script_type = None
            self._inline_buf = []


def parse_html_assets(html_text: str) -> HTMLAssets:
    parser = _AssetHTMLParser()
    parser.feed(html_text)
    parser.close()
    return parser.assets


def verify_mock_bundle_html(mock_html: str) -> None:
    assert mock_html.strip(), "Empty mock bundle HTML"
    mock = parse_html_assets(mock_html)
    assert mock.has_root, "Mock index.html missing #root"
    unresolved = [*mock.external_scripts, *mock.stylesheet_links, *mock.modulepreload_links]
    assert not unresolved, f"Mock single-file bundle has unresolved external asset references: {unresolved}"
    executable_module_scripts = [
        body for script_type, body in mock.inline_scripts if script_type == "module" and body.strip()
    ]
    assert executable_module_scripts, (
        "Mock single-file bundle missing executable inline module application script (<script type='module'>)"
    )


def verify_built_web_assets(url: str, dist: Path | None = None, dist_mock: Path | None = None) -> None:
    dist_dir = dist or (ROOT / "web" / "dist")
    mock_dir = dist_mock or (ROOT / "web" / "dist-mock")

    index_path = dist_dir / "index.html"
    if not index_path.is_file():
        raise RuntimeError(f"Missing built production bundle: {index_path}. Run `npm --prefix web run build`.")

    res = requests.get(url + "/", timeout=5)
    assert res.status_code == 200, f"GET / returned {res.status_code}"
    assert "text/html" in res.headers.get("content-type", ""), res.headers
    assert "no-store" in res.headers.get("cache-control", ""), res.headers

    prod = parse_html_assets(res.text)
    assert prod.has_root, "Production index.html missing #root"

    js_refs = sorted({ref for ref in (*prod.external_scripts, *prod.modulepreload_links) if ref})
    css_refs = sorted({ref for ref in prod.stylesheet_links if ref})
    assert js_refs, f"No local JS assets referenced in {index_path}"
    assert css_refs, f"No local CSS assets referenced in {index_path}"

    for ref in js_refs:
        assert not urlparse(ref).scheme, f"Unexpected external JS URL in production bundle: {ref}"
        asset = requests.get(urljoin(url + "/", ref), timeout=5)
        assert asset.status_code == 200, f"{ref} returned {asset.status_code}"
        assert asset.content, f"{ref} returned empty body"
        ctype = asset.headers.get("content-type", "")
        assert "javascript" in ctype, f"{ref} unexpected content-type: {ctype}"
        assert "immutable" in asset.headers.get("cache-control", ""), f"{ref} missing immutable Cache-Control"

    for ref in css_refs:
        assert not urlparse(ref).scheme, f"Unexpected external CSS URL in production bundle: {ref}"
        asset = requests.get(urljoin(url + "/", ref), timeout=5)
        assert asset.status_code == 200, f"{ref} returned {asset.status_code}"
        assert asset.content, f"{ref} returned empty body"
        ctype = asset.headers.get("content-type", "")
        assert "css" in ctype, f"{ref} unexpected content-type: {ctype}"
        assert "immutable" in asset.headers.get("cache-control", ""), f"{ref} missing immutable Cache-Control"

    assert requests.get(url + "/assets/missing-12345678.js", timeout=5).status_code == 404

    parsed = urlparse(url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    try:
        conn.request("GET", "/assets/../index.html")
        traversal = conn.getresponse()
        traversal.read()
        assert traversal.status == 404, f"Asset path traversal returned {traversal.status}"
    finally:
        conn.close()

    for retired in ("/legacy", "/login", "/logout"):
        retired_res = requests.get(url + retired, timeout=5, allow_redirects=False)
        assert retired_res.status_code == 404, f"Retired route {retired} returned {retired_res.status_code}"

    mock_index = mock_dir / "index.html"
    if not mock_index.is_file():
        raise RuntimeError(f"Missing built mock bundle: {mock_index}. Run `npm --prefix web run build:mock`.")
    verify_mock_bundle_html(mock_index.read_text(encoding="utf-8"))
    print(f"Built web bundles verified ({len(js_refs)} js, {len(css_refs)} css, single-file mock ok)", flush=True)


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        secret = root / "secret.env"
        secret.write_text("password=contract-fixture\ntoken=fixture-only\n", encoding="utf-8")
        app = create_app(root=root)
        with patch.dict(os.environ, {"QP_SECRET": str(secret)}), serving(app) as url, stateful_model(
            root, runtime=app.state.runtime, url=url
        ) as (gateway, _):
            verify_built_web_assets(url)
            app.state.runtime.studio.llm.save(kind="openai", name="fixture", base_url_value=gateway,
                                              api_key="fixture", models=["test"])
            subprocess.run(["node", "scripts/client-contract.mjs", url], cwd=ROOT / "web", check=True, timeout=150)


if __name__ == "__main__":
    main()
