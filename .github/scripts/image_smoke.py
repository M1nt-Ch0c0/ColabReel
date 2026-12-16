"""Start the locally built release image twice against one isolated data volume."""
import argparse
import subprocess
import uuid
from contextlib import contextmanager

# Requests run on the container loopback, so the image has no external network.
PROBE = """
import os, re, shutil, sys, time
from pathlib import Path
from urllib.parse import urljoin
import requests

base = 'http://127.0.0.1:8787/'
mode, expected_build, expected_version = sys.argv[1:]
for attempt in range(90):
    try:
        health = requests.get(base + 'healthz', timeout=2)
        if health.ok:
            break
    except requests.ConnectionError:
        pass
    time.sleep(0.5)
else:
    raise RuntimeError('Container did not become healthy')
assert health.json()['ok'] and health.json()['build_id'] == expected_build
assert health.json()['version'] == expected_version
assert os.getuid() == 1000
assert shutil.which('node') is None
assert shutil.which('npm') is None
assert shutil.which('pnpm') is None
assert shutil.which('ffmpeg')
assert shutil.which('ffprobe')
unauth = requests.get(base + 'api/config', timeout=3)
assert unauth.status_code == 401
unauth_body = unauth.json()
assert unauth_body['code'] == 'unauthorized' and isinstance(unauth_body['error'], str) and isinstance(unauth_body['details'], dict)
for retired in ('legacy', 'login', 'logout'):
    assert requests.get(base + retired, timeout=3).status_code == 404
login = requests.post(base + 'api/login', json={'password': 'image-fixture'}, timeout=4)
login.raise_for_status()
headers = {'Cookie': login.headers['Set-Cookie'].split(';')[0]}
assert requests.get(base + 'api/workflows/agent/plugins', headers=headers, timeout=3).status_code == 404
html = requests.get(base, timeout=3)
html.raise_for_status()
script = re.search(r'src="(\\./assets/[^"]+\\.js)"', html.text)
assert script
asset = requests.get(urljoin(base, script[1]), timeout=5)
asset.raise_for_status()
assert 'javascript' in asset.headers['content-type'] and asset.content
config = requests.get(base + 'api/config', headers=headers, timeout=4)
config.raise_for_status()
assert config.json()['ffmpeg_available']
assert config.json()['version'] == expected_version
url = base + 'api/presets'
if mode == 'write':
    result = requests.post(url, headers=headers, json={'mode': 'image', 'name': 'volume fixture',
                                                       'model': 'qwen-2.1-bf16'}, timeout=4)
    result.raise_for_status()
    assert result.json()['ok']
else:
    result = requests.get(url, headers=headers, timeout=4)
    result.raise_for_status()
    assert any(preset['name'] == 'volume fixture' for preset in result.json()['custom'])
"""


def docker(*args, script=None):
    return subprocess.run(["docker", *args], input=script, text=True, stdout=subprocess.PIPE,
                          check=True, timeout=90).stdout.strip()


@contextmanager
def running(image, mount):
    container = docker("run", "-d", *mount, image)
    try:
        yield container
    finally:
        docker("rm", "-f", container)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("build_id")
    parser.add_argument("version", nargs="?", default="dev")
    args = parser.parse_args()
    volume = docker("volume", "create", "colabreel-smoke-" + uuid.uuid4().hex)
    mount = ["--network", "none", "--pull", "never", "--volume", volume + ":/data"]
    try:
        fixture = "umask 077; printf 'password=image-fixture\\ntoken=local-fixture\\n' > /data/secret.env"
        docker("run", "--rm", *mount, "--entrypoint", "sh", args.image, "-ec", fixture)
        for mode in ("write", "recover"):
            with running(args.image, mount) as cid:
                docker("exec", "-i", cid, "python3", "-", mode, args.build_id, args.version, script=PROBE)
                print(f"Image {mode} passed", flush=True)
    finally:
        docker("volume", "rm", volume)


if __name__ == "__main__":
    main()
