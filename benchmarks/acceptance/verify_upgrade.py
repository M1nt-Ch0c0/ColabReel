"""Disposable old -> candidate -> old with edits -> candidate on a Docker test host.

Pass --ssh-host and an existing --runtime-image sha256 digest for the prior
release. The Dockerfile runtime, OS and Python requirements must match the
candidate. Build web/dist locally first. No checkout or data from a running
service is used. A fresh volume, loopback binding and SSH tunnel are mandatory.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import re
import secrets
import shlex
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
AGENT = "/api/workflows/agent"
RUNS = "/api/workflows/runs"
LOCAL = "127.0.0.1"
VERSION = "1.0.0-rc.1"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


def snapshot():
    """Ship only tracked application files and built web assets."""
    files = [ROOT / p for p in git("ls-files", "--", "app.py", "draw_studio").splitlines()]
    files.extend(f for f in (ROOT / "web/dist").rglob("*") if f.is_file())
    assert ROOT / "web/dist/index.html" in files
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        for f in sorted(files):
            if f.is_symlink() or not f.is_file():
                raise ValueError(f"Expected a regular file at {f}")
            archive.add(f, arcname=f.relative_to(ROOT).as_posix(), recursive=False)
    return data.getvalue()


class TestHost:
    def __init__(self, args):
        if not re.fullmatch("sha256:[a-f0-9]{64}", args.runtime_image):
            raise ValueError("Use the immutable sha256 image ID, never a floating tag")
        self.image = args.runtime_image
        self.candidate = None
        self.commit = git("rev-parse", "--short=12", "HEAD")
        if git("status", "--porcelain", "--", "app.py", "draw_studio", "web", "Dockerfile", "requirements.txt"):
            raise ValueError("A clean application tree is necessary to identify the tested commit")
        self.ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ExitOnForwardFailure=yes"]
        if args.ssh_host.startswith("-"):
            raise ValueError("Invalid SSH destination")
        self.destination = args.ssh_host
        self.name = "cr-check-" + secrets.token_hex(8)
        self.token = secrets.token_hex(24)
        self.password = secrets.token_hex(18)
        self.bridge = secrets.token_hex(28)

    def command(self, cmd, stdin=None):
        return subprocess.check_output([*self.ssh, self.destination, "set -eu; " + cmd],
                                       input=stdin, timeout=90).decode().strip()

    @contextmanager
    def fixture(self):
        self.command(f"docker image inspect {self.image} --format '{{{{.Id}}}}' | grep -Fx {self.image}")
        root = self.command("mktemp -d /var/tmp/colabreel-candidate.XXXXXXXXXX")
        if not re.fullmatch(r"/var/tmp/colabreel-candidate\.[a-zA-Z0-9]{10}", root):
            raise ValueError("Could not confirm a new scratch directory")
        self.root = root
        try:
            self.command(f"cd {root} && mkdir source data && tar -xzf - -C source && chmod -R a+rX source", snapshot())
            self.command(f"cd {root}; umask 077; printf %s {self.name} >data/.fixture; "
                         "cat >data/secret.env; chown -R 1000:1000 data",
                         f"password={self.password}\ntoken={self.token}\n".encode())
            self.command(f"cd {root}; umask 077; cat >runtime.env",
                         f"QP_DSH_ENABLED=1\nQP_DSH_BRIDGE_TOKEN={self.bridge}\n".encode())
            self.prepare_candidate()
            yield
        finally:
            self.cleanup_container()
            try:
                ids = self.command(f"docker image ls --no-trunc -q --filter 'label=cr-check={self.name}'")
                for image in set(ids.splitlines()):
                    if re.fullmatch(r"sha256:[a-f0-9]{64}", image) and image != self.image:
                        self.command(f"docker image rm --no-prune {image} >/dev/null")
                self.command(f"""test -z "$(docker image ls -q --filter 'label=cr-check={self.name}')" """)
            finally:
                self.command(f"rm -rf -- {root} && test ! -e {root}")

    def cleanup_container(self):
        # Both the random name and the per-fixture label have to match.
        self.command(f"""id=$(docker ps -aq --filter 'name=^/{self.name}$' --filter 'label=cr-check={self.name}')
if test -n "$id"; then
  docker stop -t 12 "$id" >/dev/null
  docker rm -v "$id" >/dev/null
fi
test -z "$(docker ps -aq --filter 'label=cr-check={self.name}')" """)

    def prepare_candidate(self):
        """Replace complete application trees in an offline throwaway layer.

        No mounts from a running service, build cache, registry or dependency
        downloads. Commit only the new staging container, without any env file.
        """
        deps = hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()
        stage = f"""
from pathlib import Path
import hashlib, os, shutil
assert os.getuid() == 1000 and Path.cwd() == Path('/app')
assert hashlib.sha256(Path('requirements.txt').read_bytes()).hexdigest() == '{deps}'
for rel in ('app.py', 'draw_studio', 'web/dist'):
    dst, src = Path(rel), Path('/fixture-src') / rel
    if dst.is_dir():
        shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copyfile(src, dst)
"""
        cmd = ["docker", "run", "--pull=never", "--name", self.name, "--label", f"cr-check={self.name}",
               "--network=none", "--cpus=1", "--memory=384m", "--pids-limit=64",
               "--mount", f"type=bind,src={self.root}/source,dst=/fixture-src,readonly",
               "-e", "QP_BUILD_ID=candidate-" + self.commit, "-e", "QP_RELEASE_VERSION=" + VERSION,
               self.image, "python3", "-c", stage]
        self.command(shlex.join(cmd))
        image = self.command(shlex.join(["docker", "commit", "--change", 'CMD ["python3", "/app/app.py"]', self.name]))
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", image) or image == self.image:
            raise RuntimeError("Could not identify the scratch application layer")
        self.candidate = image
        self.cleanup_container()
        print("Prepared isolated runtime layer", self.commit, flush=True)

    def smoke(self):
        script = ROOT / ".github/scripts/image_smoke.py"
        result = self.command(f"python3 - {self.candidate} candidate-{self.commit} {VERSION}", script.read_bytes())
        assert "Image write passed" in result and "Image recover passed" in result
        print(result, flush=True)

    def interrupt_legacy(self, fixture):
        script = Path(__file__).with_name("interrupt_legacy.py")
        cmd = ["docker", "run", "--pull=never", "--rm", "--network=none", "--cpus=1",
               "--memory=512m", "--pids-limit=128", "--name", self.name, "--label", f"cr-check={self.name}",
               "--mount", f"type=bind,src={self.root}/data,dst=/data", "-i", self.image, "python3", "-",
               self.name, fixture["id"], fixture["source"]]
        output = self.command(shlex.join(cmd), script.read_bytes())
        receipts = json.loads(output.splitlines()[-1])
        assert len(receipts["frames"]) == 3
        print("Interrupted old writer after three publications, two receipts", flush=True)
        return receipts

    def check_lock(self):
        probe = """
from pathlib import Path
import asyncio, sqlite3
from draw_studio.runtime import open_runtime

async def probe():
    try:
        async with open_runtime(Path('/data')):
            raise AssertionError('Two writers on the same volume')
    except RuntimeError as error:
        assert isinstance(error.__cause__, sqlite3.OperationalError)
        assert error.__cause__.sqlite_errorcode in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
        print('exclusive')

asyncio.run(probe())
"""
        assert self.command(f"docker exec -i {self.name} python3 -", probe.encode()) == "exclusive"

    def check_ref(self, receipts):
        jid = receipts["queued"]
        assert re.fullmatch(r"j[a-z0-9]{1,40}", jid)
        path = f"{self.root}/data/out/queue_refs/{jid}_first.bin"
        assert self.command(f"sha256sum {path}").split()[0] == receipts["ref_sha256"]

    @contextmanager
    def run(self, candidate):
        cmd = ["docker", "run", "--pull=never", "--detach", "--name", self.name, "--label", f"cr-check={self.name}",
               "--cpus=1", "--memory=640m", "--pids-limit=192", "--env-file", f"{self.root}/runtime.env",
               "--publish", f"{LOCAL}::8787", "--mount", f"type=bind,src={self.root}/data,dst=/data"]
        cmd.append(self.candidate if candidate else self.image)
        self.command(shlex.join(cmd))
        try:
            target = self.command(f"docker port {self.name} 8787/tcp")
            if not re.fullmatch(r"127\.0\.0\.1:[0-9]+", target):
                raise ValueError("Test port is not private")
            with socket.socket() as sock:
                sock.bind((LOCAL, 0))
                port = sock.getsockname()[1]
            with subprocess.Popen([*self.ssh, "-NT", "-L", f"{LOCAL}:{port}:{target}", self.destination]) as tunnel:
                try:
                    with requests.Session() as http:
                        http.trust_env = False
                        api = Api(http, f"http://{LOCAL}:{port}")
                        for _ in range(125):
                            if tunnel.poll() is not None:
                                raise RuntimeError("SSH forward closed")
                            try:
                                health = api.request("/healthz", timeout=2)
                                if health["ok"]:
                                    break
                            except (requests.ConnectionError, requests.Timeout):
                                pass
                            time.sleep(.25)
                        else:
                            raise TimeoutError("Test server did not start")
                        assert (health["build_id"] == "candidate-" + self.commit) == candidate
                        assert api.request("/api/config", expected=401)["code"] == "unauthorized"
                        http.headers["Authorization"] = "Bearer " + self.token
                        api.request("/api/config")
                        print("Ready", health["version"], health["build_id"], flush=True)
                        yield api
                finally:
                    tunnel.terminate()
        finally:
            self.cleanup_container()


class Api:
    def __init__(self, http, url):
        self.http = http
        self.url = url

    def request(self, path, data=None, *, method=None, expected=None, raw=False, timeout=20):
        content_type = "video/mp4" if "kind=video" in path else "image/png"
        payload = {"data": data, "headers": {"Content-Type": content_type}} if isinstance(data, bytes) else {"json": data}
        response = self.http.request(method or ("GET" if data is None else "POST"), self.url + path,
                                     **payload, timeout=timeout, allow_redirects=False)
        if expected is not None:
            assert expected == response.status_code, (path, response.status_code, response.text[:140])
        else:
            response.raise_for_status()
        return response.content if raw else response.json()


def finished(api, path):
    for _ in range(120):
        run = api.request(path)["run"]
        if run["status"] != "running":
            assert run["status"] in {"done", "paused"}, run["error"]
            return run
        time.sleep(.15)
    raise TimeoutError("Workflow did not settle")


def video_samples(api, media):
    """Import two old-version clips with different colors and audio layouts."""
    result = []
    with tempfile.TemporaryDirectory(prefix="cr-source-") as tmp:
        for i, color in enumerate(("red", "blue")):
            path = Path(tmp) / f"{color}.mp4"
            command = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                       f"color=c={color}:size=320x256:rate=24"]
            if i == 0:
                command.extend(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-c:a", "aac"])
            subprocess.run([*command, "-t", "1.25", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                           check=True, timeout=20)
            rid = api.request("/api/rounds/import?kind=video", path.read_bytes())["id"]
            url = "/api/rounds/" + rid
            media[url] = hashlib.sha256(api.request(url, raw=True)).hexdigest()
            result.append(rid)
    return result


def stitch(api, fixture):
    """Run the image's actual FFmpeg and verify downloaded pixels and decoded audio."""
    run = api.request(RUNS, {"workflow": {"name": "Two clips", "steps": [
        {"id": "cut", "type": "video_stitch", "config": {
            "clips_from": [], "clip_round_ids": fixture["videos"], "transition": "fade", "fade_s": .25,
            "target_width": 320, "target_height": 256, "fps": 24,
        }},
    ]}})["run"]
    path = RUNS + "/" + run["id"]
    api.request(path + "/start", {"if_revision": run["editor_revision"]})
    complete = finished(api, path)
    assert complete["status"] == "done"
    output = complete["step_states"]["cut"]["output"]
    assert output["source_rounds"] == fixture["videos"] and output["clip_count"] == 2
    assert output["transition"] == "fade"
    url = "/api/rounds/" + output["final_round_id"]
    video = api.request(url, raw=True)
    fixture["media"][url] = hashlib.sha256(video).hexdigest()
    with tempfile.TemporaryDirectory(prefix="cr-verify-") as tmp:
        path = Path(tmp) / "result.mp4"
        path.write_bytes(video)
        info = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], timeout=10))
        tracks = {s["codec_type"]: s for s in info["streams"]}
        width, height = (tracks["video"][key] for key in ("width", "height"))
        assert (width, height) == (320, 256) and tracks["audio"]["codec_name"] == "aac"
        duration = float(info["format"]["duration"])
        assert abs(duration - 2.25) <= 2 / 24, duration
        samples = []
        peaks = []
        for when in ("0.25", "1.95"):
            cmd = ["ffmpeg", "-loglevel", "error", "-ss", when, "-i", str(path)]
            rgb = subprocess.check_output([*cmd, "-frames:v", "1", "-vf", "scale=1:1", "-pix_fmt",
                                           "rgb24", "-f", "rawvideo", "pipe:1"], timeout=10)
            samples.append(list(rgb))
            sound = subprocess.check_output([*cmd, "-t", "0.15", "-vn", "-ac", "1", "-ar", "8000",
                                             "-f", "s16le", "pipe:1"], timeout=10)
            peaks.append(max(abs(value) for (value,) in struct.iter_unpack("<h", sound)))
        assert samples[0][0] > 205 and samples[0][2] < 40
        assert samples[1][2] > 205 and samples[1][0] < 40
        assert peaks[0] > 500 and peaks[1] < 50, peaks
    return {"seconds": duration, "pixels": samples, "audio_peaks": peaks, "resolution": [width, height]}


def seed(api):
    media = {}
    images = []
    for i, color in enumerate(("#336677", "#ffaa22")):
        png = io.BytesIO()
        Image.new("RGB", (256, 256), color).save(png, "PNG")
        rid = api.request("/api/rounds/import?kind=image", png.getvalue())["id"]
        images.append(rid)
        path = "/api/rounds/" + rid
        media[path] = hashlib.sha256(api.request(path, raw=True)).hexdigest()
        api.request(path + "/use", {"slot": "first", "append": bool(i)})
    videos = video_samples(api, media)
    refs = api.request("/api/status")["references"]
    run = api.request(RUNS, {"workflow": {"name": "Migration", "steps": [
        {"id": "story", "type": "llm_script", "config": {"instruction": "Draft {{topic}}", "scene_count": 3}},
        {"id": "frames", "type": "image_gen", "config": {"scenes_from": "story"}},
        {"id": "library", "type": "asset_input", "config": {"round_ids": images}},
    ]}, "topic": "before"})["run"]
    path = RUNS + "/" + run["id"]
    rows = [{"index": idx, "title": title, "keyframe_prompt": title}
            for idx, title in enumerate(("station", "train", "mountain"), 1)]
    api.request(path + "/steps/story/output", {"output": {"scenes": rows}})
    api.request(path + "/steps/library/retry", {"single_step": True})
    run = finished(api, path)
    assert run["step_states"]["library"]["output"]["round_ids"] == images
    shots = run["step_states"]["story"]["output"]["scenes"]
    assert len({r["shot_id"] for r in shots}) == 3
    target = {"kind": "workflow_run", "run_id": run["id"]}
    session = api.request(AGENT + "/sessions", {"target": target, "title": "Upgrade fixture"})
    return {"id": run["id"], "session": session["key"], "media": media, "refs": refs,
            "source": images[0], "pick": images[1], "shots": shots, "videos": videos, "untouched": run["step_states"]["library"],
            "revision": run["editor_revision"]}


def check(api, fixture, topic):
    run = api.request(RUNS + "/" + fixture["id"])["run"]
    assert run["topic"] == topic and run["workflow"]["steps"][0]["id"] == "story"
    assert run["editor_revision"] == fixture["revision"]
    assert run["step_states"]["library"] == fixture["untouched"]
    assert run["step_states"]["story"]["output"]["scenes"] == fixture["shots"]
    sessions = api.request(AGENT + "/sessions")["sessions"]
    session = next(row for row in sessions if row["key"] == fixture["session"])
    assert session["target"]["run_id"] == fixture["id"]
    for path, digest in fixture["media"].items():
        assert hashlib.sha256(api.request(path, raw=True)).hexdigest() == digest
    assert api.request("/api/status")["references"] == fixture["refs"]
    return run


def check_queue(api, records, *, legacy=False):
    state = api.request("/api/queue")
    assert not state["running"] and not state["current"]
    job, = state["queue"]
    assert job["id"] == records["queued"] and job["seed"] == 72
    history = {entry["id"]: entry for entry in state["history"]}
    assert len(history) == len(state["history"]) == 4
    for ref in records["frames"]:
        entry = history[ref["job"]]
        assert entry["status"] == "done" and entry["round_id"] == ref["round"]
    interrupted = history[records["unknown"]]
    assert interrupted["status"] == "error" and not interrupted.get("retried_as")
    if not legacy:
        assert interrupted["outcome_unknown"] and interrupted["retryable"]
        for entry in [job, *history.values()]:
            assert entry["task_id"] == entry["id"] and entry["attempt_number"] == 1


def selection_browser(api, host, path):
    """Clear the visible choice and reload through the same loopback SSH tunnel."""
    sys.path.insert(0, str(ROOT))
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import WebDriverWait
    from tests.test_web_browser import chrome

    with chrome() as driver:
        driver.get(api.url + "/healthz")
        driver.add_cookie({"name": "qp_auth", "value": host.token, "path": "/"})
        driver.get(api.url + "/?workflow=" + path.split("/")[-1])
        wait = WebDriverWait(driver, 15)

        def reveal(label):
            card = wait.until(EC.element_to_be_clickable((By.ID, "workflow-step-frames")))
            if card.get_attribute("aria-expanded") != "true":
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", card)
                card.click()
            button = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, f'button[aria-label="{label}"]')))
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
            return button

        reveal("取消第 2 镜的采用").click()
        wait.until(lambda _: api.request(path)["run"]["step_states"]["frames"].get("stale"))
        api.request(path + "/resume", {})
        run = finished(api, path)
        driver.refresh()
        reveal("为第 2 镜选用作品")
        assert not driver.find_elements(By.CSS_SELECTOR, 'button[aria-label="取消第 2 镜的采用"]')
        return run


def rehearse(api, host, fixture, records, result):
    path = RUNS + "/" + fixture["id"]
    frames = path + "/steps/frames"
    review = path + "/steps/story/review"
    original = [entry["round"] for entry in records["frames"]]
    recovered = check(api, fixture, "before")
    assert recovered["status"] == "paused"
    assert len(recovered["step_states"]["frames"]["scene_jobs"]) == 3
    check_queue(api, records)
    host.check_ref(records)
    api.request(path + "/resume", {"if_revision": fixture["revision"]})
    run = finished(api, path)
    state = run["step_states"]["frames"]
    assert state["output"]["round_ids"] == original
    assert [r["source_shot_id"] for r in state["output"]["items"]] == [r["shot_id"] for r in fixture["shots"]]
    result.update(recovered_frames=3, queued_with_ref=1, unknown_retained=1)
    print("Recovered three shots without a new job, plus one queued and one unknown", flush=True)

    fixture["revision"] = run["editor_revision"]
    layout = copy.deepcopy(run["workflow"])
    layout["steps"][0]["position"] = {"x": 121, "y": 48}
    layout["steps"][1]["config"]["gpu_pool"] = ["A100"]
    layout_run = api.request(path, {"workflow": layout, "if_revision": fixture["revision"]}, method="PATCH")["run"]
    assert layout_run["step_states"] == run["step_states"]
    patch = {"topic": "after", "if_revision": layout_run["editor_revision"]}
    changed = api.request(path, patch, method="PATCH")["run"]
    stale = api.request(path, dict(patch, topic="old-overwrite"), method="PATCH", expected=409)
    assert stale["code"] == "revision_conflict" and isinstance(stale["details"], dict)
    fixture["revision"] = changed["editor_revision"]
    assert {key for key, s in changed["step_states"].items() if s.get("stale")} == {"story", "frames"}
    accept = {"if_review_version": changed["step_states"]["story"]["review_version"]}
    api.request(review, accept)
    assert api.request(review, accept, expected=409)["code"] == "revision_conflict"
    api.request(path + "/resume", patch_revision(fixture))
    resumed = finished(api, path)
    assert resumed["step_states"]["frames"]["output"]["round_ids"] == original
    assert resumed["step_states"]["story"]["output_source"] == "adopted"
    fixture["revision"] = resumed["editor_revision"]
    result.update(conflict_rejected=True, review_replay_rejected=True, layout_preserved=True)
    check(api, fixture, "after")
    shot_id = fixture["shots"][1]["shot_id"]

    def choose(run):
        return api.request(frames + "/adoption", {
            "shot_id": shot_id, "round_id": fixture["pick"],
            "if_output_version": run["step_states"]["frames"]["output_version"], **patch_revision(fixture),
        })["run"]

    selected = choose(resumed)
    selected_ids = [original[0], fixture["pick"], original[2]]
    assert selected["step_states"]["frames"]["output"]["round_ids"] == selected_ids
    restored = selection_browser(api, host, path)
    assert restored["step_states"]["frames"]["output"]["round_ids"] == original
    result["browser_restored"] = True
    fixture["selected_ids"] = selected_ids
    check_queue(api, records)
    print("Checked layout, input scope, stale revisions, review, browser undo and reuse", flush=True)


def patch_revision(fixture):
    return {"if_revision": fixture["revision"]}


def verify(args):
    host = TestHost(args)
    result = {"candidate": host.commit, "tree": git("rev-parse", "HEAD^{tree}"),
              "web_index": hashlib.sha256((ROOT / "web/dist/index.html").read_bytes()).hexdigest()}
    with host.fixture():
        host.smoke()
        result["image_smoke"] = True
        with host.run(False) as api:
            fixture = seed(api)
            check(api, fixture, "before")
            result["old"] = api.request("/healthz")["version"]
        records = host.interrupt_legacy(fixture)
        with host.run(True) as api:
            host.check_lock()
            result["second_writer_rejected"] = True
            rehearse(api, host, fixture, records, result)
            result["stitch"] = stitch(api, fixture)
            print("Verified color order, silent tail, audio and duration", result["stitch"], flush=True)
            process = subprocess.run([sys.executable, str(ROOT / "benchmarks/bridge/verify_native.py"),
                                      "--dsh-bin", str(args.dsh_bin), "--plugin", str(args.plugin),
                                      "--fixture-url", api.url], check=True, timeout=150,
                                     input=json.dumps({"token": host.token, "bridge": host.bridge,
                                                       "workflow": {k: fixture[k] for k in ("id", "pick", "session")}}),
                                     text=True, stdout=subprocess.PIPE)
            result["native"] = json.loads(process.stdout.splitlines()[-1])
            assert result["native"]["adoption_writes"] == 1
            check_queue(api, records)
            result["upgraded"] = True
        with host.run(False) as api:
            run = check(api, fixture, "after")
            assert run["step_states"]["frames"]["output"]["round_ids"] == fixture["selected_ids"]
            check_queue(api, records, legacy=True)
            host.check_ref(records)
            sessions = api.request(AGENT + "/sessions")["sessions"]
            native, = [row for row in sessions if row["target"]["kind"] == "image"]
            rows = api.request(f"{AGENT}/conversations/{native['key']}/timeline?sync=false")["exchanges"]
            assert any(t.get("call_id") == result["native"]["tool_id"] for row in rows for t in row["tools"])
            assert len(rows) == 3
            assistant, = api.request(f"{AGENT}/conversations/{fixture['session']}/timeline?sync=false")["exchanges"]
            assert [t["call_id"] for t in assistant["tools"]] == ["call_list", "call_adopt"]
            result.update(rolled_back=True, rollback_turns=len(rows), rollback_workflow_calls=2)
            path = RUNS + "/" + fixture["id"]
            edited = api.request(path, {"topic": "rollback edit", **patch_revision(fixture)}, method="PATCH")["run"]
            assert edited["topic"] == "rollback edit"
            assert not edited["step_states"]["story"].get("stale")
        with host.run(True) as api:
            current = api.request(path)["run"]
            states = current["step_states"]
            assert {sid for sid, state in states.items() if state.get("stale")} == {"story", "frames"}
            assert states["story"]["output"]["scenes"] == fixture["shots"]
            assert states["library"] == fixture["untouched"]
            assert states["frames"]["output"]["round_ids"] == fixture["selected_ids"]
            api.request(path + "/steps/story/review", {"if_review_version": states["story"]["review_version"]})
            api.request(path + "/resume", {"if_revision": current["editor_revision"]})
            resumed = finished(api, path)
            assert resumed["step_states"]["frames"]["output"]["round_ids"] == fixture["selected_ids"]
            fixture["revision"] = resumed["editor_revision"]
            check(api, fixture, "rollback edit")
            check_queue(api, records)
            host.check_ref(records)
            result["reupgraded_after_edit"] = True
    return dict(result, cleaned=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-host", required=True)
    parser.add_argument("--runtime-image", required=True)
    parser.add_argument("--dsh-bin", type=Path, required=True)
    parser.add_argument("--plugin", type=Path, required=True)
    print(json.dumps(verify(parser.parse_args()), ensure_ascii=False))
