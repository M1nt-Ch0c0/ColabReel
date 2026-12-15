"""Bounded, non-executing Hugging Face metadata reads for Studio previews and LoRA checks."""
import json
import re
from urllib.parse import quote

import requests
from urllib3.exceptions import HTTPError as TransportError

HUB = "https://huggingface.co"
MAX_JSON = 512 * 1024
MAX_HEADER = 2 * 1024 * 1024


def read(path, token, start=None, end=None):
    """A range-ignoring mirror or an oversized header must not trigger a full download."""
    headers = {"Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    params = None
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
        # Keep differently signed CDN range redirects out of the same HTTP cache entry.
        params = {"range": f"{start}-{end}"}
    try:
        with requests.get(HUB + path, headers=headers, params=params, stream=True, timeout=(2, 4)) as r:
            if start is not None:
                if (r.status_code != 206 or r.headers.get("Content-Encoding", "identity") != "identity"
                        or not re.fullmatch(rf"bytes {start}-{end}/\d+", r.headers.get("Content-Range", ""))):
                    return None
                data = r.raw.read(end - start + 1)
                return data if len(data) == end - start + 1 else None
            if r.status_code != 200:
                return None
            data = r.raw.read(MAX_JSON + 1, decode_content=True)
            return data if len(data) <= MAX_JSON else None
    except (requests.RequestException, TransportError, OSError, EOFError):
        return None


def parse_object(data):
    try:
        value = json.loads(data) if data else None
        return value if isinstance(value, dict) else {}
    except (ValueError, RecursionError, UnicodeError):
        return {}


def file_url(repo, revision, file):
    return f"/{quote(repo, safe='/')}/resolve/{quote(revision, safe='')}/{quote(file, safe='/')}"


def safetensors_header(repo, revision, file, token):
    path = file_url(repo, revision, file)
    prefix = read(path, token, 0, 7)
    size = int.from_bytes(prefix, "little") if prefix else 0
    if 2 <= size <= MAX_HEADER:
        return parse_object(read(path, token, 8, 7 + size))
    return {}
