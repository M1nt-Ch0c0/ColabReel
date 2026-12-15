"""Run the same frontend client scenarios against the real ASGI app and Vite mock,
and verify the compiled production and mock web bundles."""
from __future__ import annotations

import http.client
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urljoin, urlparse

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from draw_studio.application import create_app
from tests.harness_fixture import stateful_model
from tests.http_fixture import serving

ASSET_LINK_RE = re.compile(r"""(?:src|href)=["'](\./assets/[^"']+\.(?:js|css))["']""")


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
    assert 'id="root"' in res.text, "Production index.html missing #root"

    refs = sorted(set(ASSET_LINK_RE.findall(res.text)))
    js_refs = [ref for ref in refs if ref.endswith(".js")]
    css_refs = [ref for ref in refs if ref.endswith(".css")]
    assert js_refs, f"No local JS assets referenced in {index_path}"
    assert css_refs, f"No local CSS assets referenced in {index_path}"

    for ref in refs:
        asset = requests.get(urljoin(url + "/", ref), timeout=5)
        assert asset.status_code == 200, f"{ref} returned {asset.status_code}"
        assert asset.content, f"{ref} returned empty body"
        ctype = asset.headers.get("content-type", "")
        if ref.endswith(".js"):
            assert "javascript" in ctype, f"{ref} unexpected content-type: {ctype}"
        else:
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
    mock_html = mock_index.read_text(encoding="utf-8")
    assert mock_html.strip(), f"Empty mock bundle: {mock_index}"
    assert 'id="root"' in mock_html, "Mock index.html missing #root"
    unresolved = ASSET_LINK_RE.findall(mock_html)
    assert not unresolved, f"Mock single-file bundle has unresolved local asset references: {unresolved}"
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
