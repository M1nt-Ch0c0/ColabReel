"""Workflow web assets, source selection, and public fetch boundaries."""
from __future__ import annotations

import json
import struct
from unittest import mock

from draw_studio.workflows import web_assets
from tests.workflow_fixture import WorkflowStudioCase, make_png


class WorkflowWebAssetTests(WorkflowStudioCase):

    def test_ssrf_guard_blocks_internal_and_non_http(self) -> None:
        for bad in (
            "file:///etc/passwd",
            "http://127.0.0.1:8080/v1/models",
            "http://localhost:8787/api/status",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/secret",
            "http://172.16.4.5:8080/",
            "http://192.168.1.1/",
            "http://[::1]/",
            "http://host.docker.internal:8080/",
        ):
            with self.assertRaises(ValueError, msg=f"Expected SSRF block for {bad}"):
                web_assets.validate_public_url(bad, resolve_dns=False)

        self.assertEqual(
            web_assets.validate_public_url("https://example.com/gallery/page.html", resolve_dns=False),
            "https://example.com/gallery/page.html",
        )

    def test_html_image_extractor(self) -> None:
        sample = """
        <html><head><title>White Clay Models</title>
        <meta property="og:image" content="/assets/hero-clay.jpg">
        </head><body>
          <img src="/assets/favicon.ico">
          <img data-src="https://cdn.example.org/clay_pose_1.png" alt="Standing clay figure">
          <img srcset="/small.jpg 200w, /large_pose.webp 1200w" alt="Dynamic pose">
          <a href="/downloads/extra_model.png" title="Extra">Download</a>
        </body></html>
        """
        p = web_assets.PageImageExtractor("https://models.example.org/pack/1")
        p.feed(sample)
        urls = [im["url"] for im in p.images]
        self.assertIn("https://models.example.org/assets/hero-clay.jpg", urls)
        self.assertIn("https://cdn.example.org/clay_pose_1.png", urls)
        self.assertIn("https://models.example.org/large_pose.webp", urls)
        self.assertIn("https://models.example.org/downloads/extra_model.png", urls)
        self.assertFalse(any("favicon" in u for u in urls))

    # ── 9. ISS-001: SOCKS5/SOCKS5H Proxy & Run Log Visibility ─────────

    def test_web_asset_fetch_supports_socks5_and_socks5h_proxies(self) -> None:
        import http.server
        import os
        import select
        import socket
        import threading

        png_bytes = make_png(192, 192, (40, 180, 220))

        class _ImgHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/redirect-safe":
                    self.send_response(302)
                    self.send_header("Location", "/final.png")
                    self.end_headers()
                    return
                if self.path == "/redirect-ssrf":
                    self.send_response(302)
                    self.send_header("Location", "http://127.0.0.1:80/secret")
                    self.end_headers()
                    return
                if self.path == "/too-big":
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.end_headers()
                    self.wfile.write(b"x" * 2048)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png_bytes)))
                self.end_headers()
                self.wfile.write(png_bytes)

            def log_message(self, *args):
                pass

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ImgHandler)
        http_port = httpd.server_address[1]
        http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        http_thread.start()
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)

        socks_requests: list[tuple[int, str, int]] = []
        stop_socks = threading.Event()
        socks_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        socks_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        socks_srv.bind(("127.0.0.1", 0))
        socks_srv.listen(8)
        socks_srv.settimeout(0.2)
        socks_port = socks_srv.getsockname()[1]

        def handle_socks(conn: socket.socket):
            upstream = None
            try:
                head = conn.recv(2)
                if len(head) < 2 or head[0] != 5:
                    return
                nmethods = head[1]
                conn.recv(nmethods)
                conn.sendall(b"\x05\x00")
                req = conn.recv(4)
                if len(req) < 4 or req[1] != 1:
                    return
                atyp = req[3]
                if atyp == 1:
                    host = socket.inet_ntoa(conn.recv(4))
                elif atyp == 3:
                    ln = conn.recv(1)[0]
                    host = conn.recv(ln).decode("utf-8")
                else:
                    return
                port = struct.unpack(">H", conn.recv(2))[0]
                socks_requests.append((atyp, host, port))
                upstream = socket.create_connection(("127.0.0.1", http_port), timeout=5)
                conn.sendall(b"\x05\x00\x00\x01\x7f\x00\x00\x01" + struct.pack(">H", port))
                sockets = [conn, upstream]
                while not stop_socks.is_set():
                    r, _, _ = select.select(sockets, [], [], 0.2)
                    if not r:
                        continue
                    for s in r:
                        data = s.recv(65536)
                        if not data:
                            return
                        (upstream if s is conn else conn).sendall(data)
            except OSError:
                pass
            finally:
                if upstream is not None:
                    upstream.close()
                conn.close()

        def socks_loop():
            while not stop_socks.is_set():
                try:
                    c, _ = socks_srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                threading.Thread(target=handle_socks, args=(c,), daemon=True).start()

        threading.Thread(target=socks_loop, daemon=True).start()
        self.addCleanup(stop_socks.set)
        self.addCleanup(socks_srv.close)

        real_getaddrinfo = socket.getaddrinfo

        def fake_getaddrinfo(host, port, *args, **kwargs):
            if host == "public.example.test":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 80)))]
            return real_getaddrinfo(host, port, *args, **kwargs)

        # 1. socks5:// with local public DNS + redirect following
        with mock.patch.dict(os.environ, {
            "HTTP_PROXY": f"socks5://127.0.0.1:{socks_port}",
            "HTTPS_PROXY": f"socks5://127.0.0.1:{socks_port}",
            "ALL_PROXY": f"socks5://127.0.0.1:{socks_port}",
            "NO_PROXY": "",
            "no_proxy": "",
        }), mock.patch("socket.getaddrinfo", side_effect=fake_getaddrinfo):
            data, ctype, final_url = web_assets.fetch_public_bytes(
                f"http://public.example.test:{http_port}/redirect-safe", max_bytes=1024 * 1024, timeout=5
            )
            self.assertEqual(data, png_bytes)
            self.assertEqual(ctype, "image/png")
            self.assertTrue(final_url.endswith("/final.png"))
            self.assertTrue(any(atyp == 1 and host == "93.184.216.34" for atyp, host, _ in socks_requests))

            with self.assertRaisesRegex(ValueError, "安全拦截"):
                web_assets.fetch_public_bytes(f"http://public.example.test:{http_port}/redirect-ssrf", max_bytes=1024 * 1024)

            with self.assertRaisesRegex(ValueError, "超过限制"):
                web_assets.fetch_public_bytes(f"http://public.example.test:{http_port}/too-big", max_bytes=1024)

        def no_remote_domain_dns(host, port, *args, **kwargs):
            if host == "public.example.test":
                raise socket.gaierror("no local DNS")
            return real_getaddrinfo(host, port, *args, **kwargs)

        # 2. socks5h:// pins the locally verified public IP (ATYP=1) and fails closed on gaierror
        socks_requests.clear()
        with mock.patch.dict(os.environ, {
            "HTTP_PROXY": f"socks5h://127.0.0.1:{socks_port}",
            "HTTPS_PROXY": f"socks5h://127.0.0.1:{socks_port}",
            "ALL_PROXY": f"socks5h://127.0.0.1:{socks_port}",
            "NO_PROXY": "",
            "no_proxy": "",
        }), mock.patch("socket.getaddrinfo", side_effect=fake_getaddrinfo):
            data, ctype, _ = web_assets.fetch_public_bytes(
                f"http://public.example.test:{http_port}/final.png", max_bytes=1024 * 1024, timeout=5
            )
            self.assertEqual(data, png_bytes)
            self.assertEqual(ctype, "image/png")
            self.assertTrue(any(atyp == 1 and host == "93.184.216.34" for atyp, host, _ in socks_requests))
            self.assertFalse(any(atyp == 3 for atyp, _, _ in socks_requests))

        socks_requests.clear()
        with mock.patch.dict(os.environ, {
            "HTTP_PROXY": f"socks5h://127.0.0.1:{socks_port}",
            "HTTPS_PROXY": f"socks5h://127.0.0.1:{socks_port}",
            "ALL_PROXY": f"socks5h://127.0.0.1:{socks_port}",
            "NO_PROXY": "",
            "no_proxy": "",
        }), mock.patch("socket.getaddrinfo", side_effect=no_remote_domain_dns):
            with self.assertRaisesRegex(ValueError, "无法解析域名"):
                web_assets.fetch_public_bytes(
                    f"http://public.example.test:{http_port}/final.png", max_bytes=1024 * 1024, timeout=5
                )
            self.assertEqual(socks_requests, [])

    # ── 10. ISS-001 & ISS-003: Run Logs, Scene Tagging & H3 Header ────

    def test_web_asset_fetch_logs_failures_and_tags_scene_index(self) -> None:
        # Built-in 3-scene template keeps max_images=3 aligned with scene_count=3
        tpl = self.wf.get_workflow("builtin:agent-long-video")
        self.assertIsNotNone(tpl)
        web_step = next(s for s in tpl["steps"] if s["id"] == "web_refs")
        self.assertEqual(web_step["config"]["max_images"], 3)

        # A. Search failures are surfaced in run["logs"] and step error
        err_run = self.wf.create_run({
            "topic": "harbor",
            "workflow": {
                "name": "Search fail log",
                "steps": [
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 2}},
                    {"id": "web_refs", "type": "web_asset_fetch", "config": {"scenes_from": "script", "max_images": 2}},
                ],
            },
        })
        self.wf.update_step_output(err_run["id"], "script", {
            "scenes": [
                {"index": 1, "title": "S1", "search_query": "harbor lantern"},
                {"index": 2, "title": "S2", "search_query": "harbor sunset"},
            ]
        })
        with mock.patch.object(web_assets, "search_wikimedia_images", side_effect=ConnectionError("socks5 proxy reset")):
            self.wf.start_run(err_run["id"])
            failed = self._wait_run_not_running(err_run["id"])
        self.assertEqual(failed["status"], "error")
        self.assertIn("socks5 proxy reset", failed["step_states"]["web_refs"]["error"])
        self.assertTrue(any("socks5 proxy reset" in line for line in failed["logs"]), failed["logs"])

        # B. Per-scene web_asset_fetch tags scene_index so character_assets stays 图2 (ref_count=2, not 3!)
        ok_run = self.wf.create_run({
            "topic": "harbor",
            "workflow": {
                "name": "Per-scene web refs",
                "steps": [
                    {"id": "character_assets", "type": "asset_input", "config": {}},
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 2}},
                    {"id": "web_refs", "type": "web_asset_fetch", "config": {"scenes_from": "script", "max_images": 2}},
                    {"id": "keyframes", "type": "image_gen", "config": {
                        "scenes_from": "script", "ref_sources": ["web_refs", "character_assets"],
                    }},
                ],
            },
        })
        char_png = make_png(256, 256, (10, 200, 120))
        self.wf.upload_asset(ok_run["id"], char_png, step_id="character_assets", label="char")
        self.wf.update_step_output(ok_run["id"], "script", {
            "scenes": [
                {"index": 1, "title": "S1", "search_query": "harbor lantern", "keyframe_prompt": "图1参考图，图2人设"},
                {"index": 2, "title": "S2", "search_query": "harbor sunset", "keyframe_prompt": "图1夕阳，图2人设"},
            ]
        })
        img_s1 = make_png(256, 256, (250, 10, 10))
        img_s2 = make_png(256, 256, (10, 10, 250))

        seen_transports: list[object] = []

        def fake_search(q: str, limit: int = 10, **kwargs):
            seen_transports.append(kwargs.get("transport"))
            if "lantern" in q:
                return [{"url": "https://commons.example/s1_a.png", "alt": "lantern", "page_url": "https://commons.example/1"}]
            return [{"url": "https://commons.example/s2_a.png", "alt": "sunset", "page_url": "https://commons.example/2"}]

        def fake_fetch(url: str, **kwargs):
            seen_transports.append(kwargs.get("transport"))
            return (img_s1 if "s1_" in url else img_s2), "image/png", url

        seen_refs: list[list[bytes]] = []
        orig_enqueue = self.studio.enqueue_with_refs

        def spy_enqueue(payload, ref_blobs=None, last_ref=None, **kwargs):
            seen_refs.append(list(ref_blobs or []))
            return orig_enqueue(payload, ref_blobs=ref_blobs, last_ref=last_ref, **kwargs)

        with mock.patch.object(web_assets, "search_wikimedia_images", side_effect=fake_search), \
             mock.patch.object(web_assets, "fetch_public_bytes", side_effect=fake_fetch), \
             mock.patch.object(self.studio, "enqueue_with_refs", side_effect=spy_enqueue):
            self.wf.start_run(ok_run["id"])
            done = self._wait_run_not_running(ok_run["id"])

        self.assertEqual(done["status"], "done", done["error"])
        imgs = done["step_states"]["web_refs"]["output"]["images"]
        self.assertEqual([im.get("scene_index") for im in imgs], [1, 2])
        self.assertEqual([it["ref_count"] for it in done["step_states"]["keyframes"]["output"]["items"]], [2, 2])
        self.assertEqual(seen_refs[0], [img_s1, char_png])
        self.assertEqual(seen_refs[1], [img_s2, char_png])
        self.assertTrue(seen_transports)
        self.assertTrue(all(t is self.studio.proxies for t in seen_transports))

    def test_web_asset_ssrf_blocks_non_canonical_ipv4_cgnat_and_creds_under_proxy(self) -> None:
        import os

        from draw_studio.workflows import web_assets

        blocked_urls = [
            "http://2130706433/",
            "http://0x7f000001/",
            "http://0177.0.0.1/",
            "http://127.1/",
            "http://0/",
            "http://100.64.0.1/",
            "http://[::ffff:100.64.0.1]/",
            "http://[64:ff9b::169.254.169.254]/",
            "http://[64:ff9b:1::10.0.0.1]/",
            "https://user:pass@example.com/image.png",
        ]
        with mock.patch.dict(os.environ, {"HTTPS_PROXY": "socks5h://127.0.0.1:1080", "HTTP_PROXY": "socks5h://127.0.0.1:1080"}, clear=False):
            for bad_url in blocked_urls:
                with self.subTest(bad_url=bad_url):
                    with self.assertRaises(ValueError):
                        web_assets.validate_public_url(bad_url, resolve_dns=False)
                    with self.assertRaises(ValueError):
                        web_assets.fetch_public_bytes(bad_url, max_bytes=1024)

            # Also verify redirect hops to non-canonical IPv4 are blocked even under active proxy.
            redirect_resp = mock.MagicMock()
            redirect_resp.status_code = 302
            redirect_resp.headers = {"Location": "http://0x7f000001/secret.png"}
            redirect_resp.__enter__.return_value = redirect_resp
            redirect_resp.__exit__.return_value = False

            fake_session = mock.MagicMock()
            fake_session.get.return_value = redirect_resp
            fake_session.__enter__.return_value = fake_session
            fake_session.__exit__.return_value = False

            with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
                with mock.patch.object(web_assets.requests, "Session", return_value=fake_session):
                    with self.assertRaises(ValueError):
                        web_assets.fetch_public_bytes("https://example.com/start.png", max_bytes=1024)
            self.assertEqual(fake_session.get.call_count, 1)

    def test_web_asset_proxy_still_validates_dns_for_private_and_loopback_hosts(self) -> None:
        import os
        import socket

        from draw_studio.workflows import web_assets

        def fake_getaddrinfo(host, port, *args, **kwargs):
            if host == "private-loopback.example":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", int(port or 443)))]
            if host == "private-rfc1918.example":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", int(port or 443)))]
            if host == "public-redirect.example":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 443)))]
            raise socket.gaierror(f"unresolved {host}")

        for proxy_url in ("socks5://127.0.0.1:1080", "http://127.0.0.1:8080", "socks5h://127.0.0.1:1080"):
            with self.subTest(proxy_url=proxy_url):
                env = {
                    "HTTP_PROXY": proxy_url,
                    "HTTPS_PROXY": proxy_url,
                    "ALL_PROXY": proxy_url,
                    "NO_PROXY": "",
                    "no_proxy": "",
                }
                with mock.patch.dict(os.environ, env, clear=False), mock.patch("socket.getaddrinfo", side_effect=fake_getaddrinfo):
                    for target in ("https://private-loopback.example/a.png", "https://private-rfc1918.example/a.png"):
                        fake_session = mock.MagicMock()
                        fake_session.__enter__.return_value = fake_session
                        fake_session.__exit__.return_value = False
                        with mock.patch.object(web_assets.requests, "Session", return_value=fake_session):
                            with self.assertRaisesRegex(ValueError, "安全拦截"):
                                web_assets.fetch_public_bytes(target, max_bytes=1024)
                        fake_session.get.assert_not_called()

                    # Redirect to private/loopback host must also be rejected before opening redirected URL
                    for redirect_target in ("https://private-loopback.example/secret.png", "https://private-rfc1918.example/secret.png"):
                        redirect_resp = mock.MagicMock()
                        redirect_resp.status_code = 302
                        redirect_resp.headers = {"Location": redirect_target}
                        redirect_resp.__enter__.return_value = redirect_resp
                        redirect_resp.__exit__.return_value = False

                        fake_session = mock.MagicMock()
                        fake_session.get.return_value = redirect_resp
                        fake_session.__enter__.return_value = fake_session
                        fake_session.__exit__.return_value = False
                        with mock.patch.object(web_assets.requests, "Session", return_value=fake_session):
                            with self.assertRaisesRegex(ValueError, "安全拦截"):
                                web_assets.fetch_public_bytes("https://public-redirect.example/start.png", max_bytes=1024)
                        self.assertEqual(fake_session.get.call_count, 1)

        # gaierror fails closed across ALL proxy schemes (including socks5h and socks4a)
        for proxy_url in (
            "http://127.0.0.1:8080",
            "socks5://127.0.0.1:1080",
            "socks5h://127.0.0.1:1080",
            "socks4a://127.0.0.1:1080",
        ):
            env = {"HTTP_PROXY": proxy_url, "HTTPS_PROXY": proxy_url, "ALL_PROXY": proxy_url, "NO_PROXY": "", "no_proxy": ""}
            with mock.patch.dict(os.environ, env, clear=False), mock.patch("socket.getaddrinfo", side_effect=fake_getaddrinfo):
                fake_session = mock.MagicMock()
                fake_session.__enter__.return_value = fake_session
                fake_session.__exit__.return_value = False
                with mock.patch.object(web_assets.requests, "Session", return_value=fake_session):
                    with self.assertRaisesRegex(ValueError, "无法解析域名"):
                        web_assets.fetch_public_bytes("https://unresolved-remote.example/img.png", max_bytes=1024)
                fake_session.get.assert_not_called()

    def test_fetch_public_bytes_and_workflow_logs_redact_secrets(self) -> None:
        import requests

        from draw_studio.workflows import web_assets

        raw_err = (
            "SOCKSHTTPConnectionPool failed via socks5h://alice:supersecret@proxy.internal:1080 "
            "for https://cdn.example.com/img.png?token=tok_secret_999&api_key=ak_secret_111 "
            "with hf_secret1234567890"
        )
        fake_session = mock.MagicMock()
        fake_session.get.side_effect = requests.RequestException(raw_err)
        fake_session.__enter__.return_value = fake_session
        fake_session.__exit__.return_value = False

        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
            with mock.patch.object(web_assets.requests, "Session", return_value=fake_session):
                with self.assertRaises(RuntimeError) as ctx:
                    web_assets.fetch_public_bytes("https://cdn.example.com/img.png", max_bytes=1024)

        msg = str(ctx.exception)
        self.assertNotIn("supersecret", msg)
        self.assertNotIn("tok_secret_999", msg)
        self.assertNotIn("ak_secret_111", msg)
        self.assertNotIn("hf_secret1234567890", msg)
        self.assertIn("***", msg)

        run = self.wf.create_run({
            "topic": "redaction",
            "workflow": {
                "name": "Redaction Test",
                "steps": [
                    {"id": "web_refs", "type": "web_asset_fetch", "config": {"queries": ["mountain lake"], "strict": True}},
                ],
            },
        })
        leaked = (
            "fetch failed via socks5://bob:topsecret@127.0.0.1:1080 "
            "https://example.com/a?access_token=secret_acc_42 hf_abcdefghijklmnop"
        )
        with mock.patch("draw_studio.workflows.web_assets.search_wikimedia_images", side_effect=RuntimeError(leaked)):
            self.wf.start_run(run["id"], from_step_id="web_refs", single_step=True)
            after = self._wait_run_not_running(run["id"])

        self.assertEqual(after["status"], "error")
        combined_logs = "\n".join(after["logs"])
        for secret in ("topsecret", "secret_acc_42", "hf_abcdefghijklmnop"):
            self.assertNotIn(secret, combined_logs)
            self.assertNotIn(secret, after["step_states"]["web_refs"]["error"])
            self.assertNotIn(secret, after["error"])
        self.assertIn("***", combined_logs)
        self.assertIn("***", after["step_states"]["web_refs"]["error"])
        self.assertIn("***", after["error"])

    def test_web_assets_search_wikimedia_forwards_transport_and_route(self) -> None:
        """W1-P1-11: search_wikimedia_images forwards transport/route into fetch_public_bytes."""
        from draw_studio.workflows import web_assets

        sentinel_transport = object()
        sentinel_route = object()
        captured: dict[str, object] = {}

        def fake_fetch(url: str, **kwargs):
            captured["url"] = url
            captured["transport"] = kwargs.get("transport")
            captured["route"] = kwargs.get("route")
            return b'{"query":{"pages":{}}}', "application/json", url

        with mock.patch.object(web_assets, "fetch_public_bytes", side_effect=fake_fetch):
            res = web_assets.search_wikimedia_images(
                "white clay statue",
                limit=5,
                transport=sentinel_transport,  # type: ignore[arg-type]
                route=sentinel_route,  # type: ignore[arg-type]
            )
        self.assertEqual(res, [])
        self.assertIs(captured["transport"], sentinel_transport)
        self.assertIs(captured["route"], sentinel_route)

    def test_w2a_p0_09_web_asset_llm_selection_strips_signed_urls_and_keeps_local_download_map(self) -> None:
        """W2A-P0-09: Signed query params and credentials never reach studio.call_llm(), while download keeps full URL."""
        html_doc = (
            b"<html><head><title>Gallery</title></head><body>"
            b'<img src="https://user:pass_secret@cdn.example.com/imgs/first.png?X-Goog-Signature=sig_secret_1&amp;token=tok_a" alt="Warm lantern" />'
            b'<img src="https://cdn.example.com/imgs/second.png?X-Goog-Signature=sig_secret_2&amp;token=tok_b#access_token=frag_c" alt="Night harbor" />'
            b"</body></html>"
        )
        img_png = make_png(256, 256, (20, 140, 220))
        fetched_urls: list[str] = []
        llm_prompts: list[str] = []

        def fake_fetch(url: str, **kwargs):
            fetched_urls.append(url)
            if url.endswith("/page?token=page_secret_9"):
                return html_doc, "text/html; charset=utf-8", url
            return img_png, "image/png", url

        def fake_call_llm(messages, **kwargs):
            llm_prompts.append(json.dumps(messages, ensure_ascii=False))
            return '{"selected": [1], "reason": "Matches harbor"}', "fixture-model"

        run = self.wf.create_run({
            "topic": "Night harbor",
            "workflow": {
                "name": "Signed URL Privacy",
                "steps": [
                    {
                        "id": "web_refs",
                        "type": "web_asset_fetch",
                        "config": {"url": "https://site.example.com/page?token=page_secret_9", "max_images": 1},
                    },
                ],
            },
        })
        with mock.patch.object(web_assets, "fetch_public_bytes", side_effect=fake_fetch), \
             mock.patch.object(self.studio, "call_llm", side_effect=fake_call_llm):
            self.wf.start_run(run["id"])
            done = self._wait_run_not_running(run["id"])

        self.assertEqual(done["status"], "done", done["error"])
        self.assertEqual(len(llm_prompts), 1)
        prompt_text = llm_prompts[0]
        # Opaque index, sanitized host/path, and alt text are sent to LLM.
        self.assertIn("0.", prompt_text)
        self.assertIn("1.", prompt_text)
        self.assertIn("cdn.example.com/imgs/first.png", prompt_text)
        self.assertIn("cdn.example.com/imgs/second.png", prompt_text)
        self.assertIn("Night harbor", prompt_text)
        # Signed query tokens, fragments, and userinfo MUST NOT be sent to LLM!
        for secret in ("X-Goog-Signature", "sig_secret_1", "sig_secret_2", "tok_a", "tok_b", "frag_c", "pass_secret", "page_secret_9"):
            self.assertNotIn(secret, prompt_text)
        # Original signed URL was retained locally for the actual download!
        self.assertIn("https://cdn.example.com/imgs/second.png?X-Goog-Signature=sig_secret_2&token=tok_b#access_token=frag_c", fetched_urls)
        # Persisted step output & logs also strip query secrets.
        out = done["step_states"]["web_refs"]["output"]
        self.assertEqual(out["images"][0]["source_url"], "https://cdn.example.com/imgs/second.png")
        self.assertEqual(out["images"][0]["page_url"], "https://site.example.com/page")
        self.assertEqual(out["source_url"], "https://site.example.com/page")
        serialized_output_and_logs = json.dumps({"step_states": done["step_states"], "logs": done["logs"]}, ensure_ascii=False)
        for secret in ("sig_secret_1", "sig_secret_2", "tok_a", "tok_b", "frag_c", "pass_secret", "page_secret_9"):
            self.assertNotIn(secret, serialized_output_and_logs)

    def test_3a_p1_10_web_asset_strips_embedded_signed_urls_from_page_summary_and_alt(self) -> None:
        """3A-P1-10: Any http(s):// query strings, fragments, and userinfo inside page_summary/alt are stripped before call_llm."""
        # Direct unit checks for sanitize_text_urls edge cases.
        self.assertEqual(
            web_assets.sanitize_text_urls(
                "See (https://cdn.example.com/a.png?md5=abc123&expires=1799999999#frag), "
                "https://en.wikipedia.org/wiki/Cat_(animal)?sig=xyz "
                "and 查看https://user:pw@cdn.example.com/b.jpg?e=1&s=2，高清。"
            ),
            "See (https://cdn.example.com/a.png), "
            "https://en.wikipedia.org/wiki/Cat_(animal) "
            "and 查看https://cdn.example.com/b.jpg，高清。",
        )
        self.assertEqual(web_assets.sanitize_text_urls("plain text without links"), "plain text without links")

        html_doc = (
            b"<html><head><title>Showcase https://cdn.example.com/banner.png?md5=title_md5_secret&amp;expires=1799999990#title_frag</title></head><body>"
            b'<a href="https://cdn.example.com/imgs/a.png?md5=abc123md5&amp;expires=1799999999#h1" '
            b'title="Link https://cdn.example.com/imgs/a.png?md5=title_alt_md5&amp;expires=1800000001">'
            b"https://cdn.example.com/imgs/a.png?md5=abc123md5&amp;expires=1799999999#h1</a>"
            b'<img src="https://cdn.example.com/imgs/b.png?md5=img_md5_2&amp;expires=1799999998" '
            b'alt="Reference (https://user:pw_alt@cdn.example.com/imgs/b.png?md5=alt_md5_2&amp;expires=1799999998#frag2)" />'
            b"<p>\xe6\x9f\xa5\xe7\x9c\x8b https://cdn.example.com/extra.jpg?e=999&amp;s=opaque_sig_99\xef\xbc\x8c\xe9\xab\x98\xe6\xb8\x85\xe5\x8e\x9f\xe5\x9b\xbe\xe3\x80\x82</p>"
            b"</body></html>"
        )
        img_png = make_png(256, 256, (100, 150, 210))
        fetched_urls: list[str] = []
        llm_prompts: list[str] = []

        def fake_fetch(url: str, **kwargs):
            fetched_urls.append(url)
            if url == "https://site.example.com/gallery":
                return html_doc, "text/html; charset=utf-8", url
            return img_png, "image/png", url

        def fake_call_llm(messages, **kwargs):
            llm_prompts.append(json.dumps(messages, ensure_ascii=False))
            return '{"selected": [0], "reason": "Best match"}', "fixture-model"

        run = self.wf.create_run({
            "topic": "Showcase",
            "workflow": {
                "name": "Embedded Signed URL Stripping",
                "steps": [
                    {
                        "id": "web_refs",
                        "type": "web_asset_fetch",
                        "config": {"url": "https://site.example.com/gallery", "max_images": 1},
                    },
                ],
            },
        })
        with mock.patch.object(web_assets, "fetch_public_bytes", side_effect=fake_fetch), \
             mock.patch.object(self.studio, "call_llm", side_effect=fake_call_llm):
            self.wf.start_run(run["id"])
            done = self._wait_run_not_running(run["id"])

        self.assertEqual(done["status"], "done", done["error"])
        self.assertEqual(len(llm_prompts), 1)
        prompt_text = llm_prompts[0]
        # Sanitized URLs remain informative in page_summary and alt text.
        self.assertIn("https://cdn.example.com/banner.png", prompt_text)
        self.assertIn("https://cdn.example.com/imgs/a.png", prompt_text)
        self.assertIn("https://cdn.example.com/imgs/b.png", prompt_text)
        self.assertIn("https://cdn.example.com/extra.jpg", prompt_text)
        # NO query parameters, values, fragments, or credentials may reach call_llm() or step output!
        leaked_tokens = (
            "md5=",
            "abc123md5",
            "expires=",
            "1799999999",
            "1799999998",
            "1799999990",
            "1800000001",
            "title_md5_secret",
            "title_frag",
            "title_alt_md5",
            "img_md5_2",
            "alt_md5_2",
            "pw_alt",
            "frag2",
            "opaque_sig_99",
            "#h1",
        )
        for secret in leaked_tokens:
            self.assertNotIn(secret, prompt_text)
        # Local download still received the full original signed URL.
        self.assertIn("https://cdn.example.com/imgs/a.png?md5=abc123md5&expires=1799999999#h1", fetched_urls)
        out = done["step_states"]["web_refs"]["output"]
        serialized_out = json.dumps(out, ensure_ascii=False)
        for secret in leaked_tokens:
            self.assertNotIn(secret, serialized_out)
