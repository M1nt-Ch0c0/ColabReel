"""Provider and transport failure classification for Colab requests."""
from __future__ import annotations

import re

from oauthlib.oauth2 import OAuth2Error
import requests

from ..logs import redact_secrets
from ..network.transport import is_socks_ruleset_error
from .jupyter_transport import is_ws_connection_lost


def _short_error_body(exc: Exception, limit: int = 160) -> str:
    """Extract a concise, secret-redacted text snippet from a ColabRequestError response."""
    raw = getattr(exc, "response_body", None)
    if not raw:
        resp = getattr(exc, "response", None)
        raw = getattr(resp, "text", None) if resp is not None else None
    if not raw:
        return ""
    s = re.sub(r"<style[^>]*>.*?</style>", " ", str(raw), flags=re.S | re.I)
    s = re.sub(r"<script[^>]*>.*?</script>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    return redact_secrets(s)[:limit]


def _iter_exceptions(exc: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    chain: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return chain


def _is_socks_ruleset_error(exc: BaseException) -> bool:
    return is_socks_ruleset_error(exc)


def _is_transient_network_error(exc: BaseException) -> bool:
    if is_ws_connection_lost(exc):
        return True
    types: list[type[BaseException]] = [
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
    ]
    try:
        import socks

        types.append(socks.ProxyError)
    except ImportError:
        pass
    try:
        import websocket

        types.append(websocket.WebSocketException)
    except ImportError:
        pass
    err_tuple = tuple(types)
    return any(isinstance(err, err_tuple) for err in _iter_exceptions(exc))


def _format_network_error(action: str, exc: Exception) -> str:
    detail = redact_secrets(str(exc))
    if _is_socks_ruleset_error(exc):
        return (
            f"{action}失败：当前 SOCKS5 代理拒绝建立连接（0x02: Connection not allowed by ruleset，"
            f"常见原因为代理并发连接数达上限或规则限制），已重试仍未成功。可稍后重试、切换其他出口线路或改用 HTTP 代理。"
            f"（{detail[:220]}）"
        )
    return detail


def _classify_oauth_error(exc: Exception) -> str:
    chain = _iter_exceptions(exc)
    if any(isinstance(err, requests.exceptions.ProxyError) for err in chain):
        return "无法通过当前代理连接 Google 授权服务器，请检查「出口线路」配置与连通性后重试"
    if any(isinstance(err, requests.exceptions.Timeout) for err in chain):
        return "连接 Google 授权服务器超时，请检查网络或先在下方「出口线路」配置代理后重试"
    if any(isinstance(err, (requests.exceptions.SSLError, requests.exceptions.ConnectionError, OSError)) for err in chain):
        return "无法连接 Google 授权服务器，请检查网络或先在下方「出口线路」配置代理后重试"
    for err in chain:
        if isinstance(err, OAuth2Error):
            if getattr(err, "error", "") == "invalid_grant":
                return "授权码无效、已使用或已过期，请重新获取授权链接并粘贴新的授权码"
            return "Google 拒绝了本次授权请求，请重新获取授权链接后重试"
    return "Colab 授权失败，请重新获取授权链接后重试"
