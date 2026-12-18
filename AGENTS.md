# ColabReel Engineering Rules (`AGENTS.md`)

Authoritative invariants for contributors and automated agents working in `ColabReel`.

## 1. Single Source of Truth (SSOT) Map

| Domain | Canonical Owner | Rule |
|---|---|---|
| ASGI app, middleware, OpenAPI | `draw_studio/application.py`, `draw_studio/api/core.py` | Keep route handlers thin; never re-add `/legacy`, `/login`, `/logout`, `/api/llm*`, or `/api/workflows/agent/plugins*`. |
| Unified HTTP error contract | `draw_studio/api/error_models.py`, `draw_studio/api/errors.py`, `draw_studio/workflows/harness_errors.py` | Every non-2xx JSON `/api/*` response uses `{error, code, details}` (`ErrorEnvelope`, zero HTTP `422` in OpenAPI). |
| Typed request/response models | `draw_studio/api/requests/{generation,library,workflows}.py`, `draw_studio/api/responses.py` | Zero top-level bare `dict` JSON bodies on `/api/*`. Use `extra="forbid"` and `model_dump(exclude_unset=True)` where omission matters. |
| Real-time SSE event bus | `draw_studio/events.py`, `draw_studio/api/events.py` | Single `GET /api/events` SSE stream with monotonic `seq`, `Last-Event-ID` ring-buffer replay, and `reset` on gap/overflow/restart. Publish strictly outside state locks. |
| Service lifecycle & volume lock | `draw_studio/runtime.py` | Single worker per persistent data volume (`.studio.lock`). Never break on-disk compatibility (`queue.json`, `refs.json`, `run.json`, `state.sqlite3`, `proxies.json`). All LLM/assistant traffic routes exclusively via the connected host bridge (`DshBridge`). |
| Model specs & catalogs | `draw_studio/colab/model_registry.py`, `draw_studio/generation/catalog.py`, `draw_studio/generation/parameters.py` | Derive model tables and arch widths from `model_registry.py`; never duplicate model lists or widths. |
| Hugging Face URL/repo parsing | Backend: `draw_studio/generation/hf_links.py`<br>Frontend: `web/src/lib/hfLinks.ts` | Single parser per language (supporting `huggingface.co`, `hf.co`, `hf-mirror.com` and `.gguf` precedence). Never add inline HF regexes elsewhere. |
| Workflow schema & ports | `draw_studio/workflows/definitions.py`, `draw_studio/workflows/graph.py` | Multi-port defaults must be `list` (`video_stitch.clips_from == []`); `video_gen.offload_mode == "auto"`; `INFRA_CONFIG_FIELDS` includes `auto_fallback`. `STEP_WIRE_KEYS` is generated into `generatedCatalog.ts`. |
| Assistant tool & prompt registry | `draw_studio/workflows/tool_schema.py` (`TOOLS` + `TOOL_META`), `draw_studio/workflows/workbench_prompt.py` | Skills (`draw_studio/workflows/skills/**/*.md`), `dsh_daemon.py`, `agentCopy.ts`, and `docs/harness/tool-catalog.md` must match `TOOLS` exactly. Never reference retired `studio_shot_timing`. |
| Network routing & SSRF fetch | `draw_studio/network/{routes,transport,public_fetch}.py` | Per-request `RouteSnapshot` / `ProxyTransport` only; DNS-pinned public fetch fails closed (no remote DNS bypass). |
| Frontend API & workflow catalog | `web/src/api/client.ts`, `web/src/api/schema.d.ts`, `web/src/api/generatedCatalog.ts` | Never hand-edit generated files. Regenerate via `api:types` and `catalog:gen`. |
| Assistant UI copy & motion | `web/src/features/workflow/agentCopy.ts`, `web/src/ui/motion.ts`, `docs/harness/ui-motion-spec.md` | All visible assistant Chinese copy belongs in `agentCopy.ts`. |

## 2. Strict Lock-Ordering Hierarchy & Concurrency Discipline

Acquire ranked locks strictly in ascending order; **never** invert ranks:

| Rank | Lock | Owns |
|---:|---|---|
| 5 | `Operations._op_lock(op_id)` | Per-operation mutation serialization before any state lock |
| 10 | `Studio._release_lock` | Destructive Colab endpoint/all release HTTP (no lower locks held) |
| 20 | `WorkflowEngine._lock` | Run snapshots, DAG admission, lifecycle, `run.json` commits |
| 30 | `Studio._lock` / `Studio._work` | Queue, running jobs, reference slots, scheduler state |
| 40 | `Store._lock` | Gallery rounds, trash, `latest.*` atomic publication |
| 50 | `HarnessStore.lock` | SQLite connection & transactions (`_..._db(db)` helpers) |
| Isolated | `EventBus._lock`, `HarnessSessions.lock`, `DshBridge._lock`, `ProxyProfiles._lock`, `ToolBridge.lock`, `EditorTools.lock` | Leaf registries; never acquire ranked locks while holding an isolated lock |

**Non-negotiable concurrency rules:**
1. **Zero blocking I/O under state locks**: No HTTP calls (`interrupt_active`, OAuth, HF metadata, proxy probes), `ffprobe`/FFmpeg subprocesses, Pillow decode/thumbnailing, `Thread.join()`, or callbacks while holding state locks. Use the 3-phase pattern: *snapshot under short lock → execute unlocked → reacquire, revalidate & commit*.
2. **Event-loop isolation**: Never call synchronous SQLite (`stage_composer`, `store.transaction`) or blocking WS RPC (`DshBridge._call_ws`, `run_turn`, `stop_turn`) directly in `async def` handlers; offload via `await asyncio.to_thread(fn, ...)` (pass the callable, never `fn(...)`). `DshBridge._call_ws` / `run_turn` fail fast if invoked on a running asyncio loop.
3. **Session & deletion safety**: Register `TurnLease` synchronously before starting worker threads; enforce `HarnessSessions.deletion_guard` (`409 session_busy`) so late worker `finally:` blocks can never resurrect deleted runs/sessions.
4. **Atomic media & structured control flow**: Publish `latest.png` / `latest.mp4` via same-dir temp file + `os.replace()` and serve replaceable files via FD-backed `os.fstat`. Never branch on localized Chinese error/label strings; use typed exceptions (`JobCanceled`, `StepCanceled`) and structured `ErrorCode`s.

## 3. Zero Process Environment Mutation

- Host code under `draw_studio/` **MUST NEVER** mutate `os.environ` (`[]`, `del`, `.pop`, `.update`, `.setdefault`, `.clear`, `os.putenv`, `os.unsetenv`) and **MUST NEVER** call `requests.utils.should_bypass_proxies()` (mutates `os.environ` internally in `requests 2.34+`).
- Pass explicit `RouteSnapshot` / `proxies=` per request (`trust_env=False`).
- Remote Colab kernel scripts (`draw_studio/colab/worker.py`, `draw_studio/colab/worker_*.py`) are the sole exception for remote GPU kernel environment setup—and `ensure_comfy_env` must **never** set `HF_XET_HIGH_PERFORMANCE="1"`.

## 4. Remote Colab Worker Manifest Contract

- Remote GPU modules uploaded to Colab are governed by a single manifest: `draw_studio/colab/__init__.py:worker_modules_for(mode, engine)`.
- Whenever you add, split, or rename a `draw_studio/colab/worker_*.py` or shared remote module (`model_registry.py`, `h3_*.py`, `image_offload.py`, `qwen_image.py`, `memory_planner.py`):
  1. Keep it flat-importable on remote Colab kernels (zero host-only imports).
  2. Register it in `draw_studio/colab/__init__.py:worker_modules_for()`.
  3. Ensure `.github/scripts/ci_scope.py:is_ml_path()` covers it so PR CI runs `ml`.
  4. Verify `compile()` and bundle tests pass; preserve H3 v2 planner & image-offload contracts (do not reintroduce deprecated `v1`/`shadow` planner or `COLABREEL_H3_PLANNER`).

## 5. Frontend, UI Motion & Contract Regeneration

- Follow `docs/harness/ui-motion-spec.md`:
  - Keep `web/src/styles/app.css` `--ease: cubic-bezier(0.32, 0.72, 0, 1)` aligned with `web/src/ui/motion.ts` `EASE`.
  - Use CSS tokens across all new stylesheets under `web/src/**/*.css` (directory-default in A07: zero bare hex/`rgb()`/`hsl()`/`white`/`black` literals, zero `!important`, readable `>= 11.5px` labels; plus spec-allowed `box-shadow` values or `none` under `web/src/features/workflow/**/*.css`).
  - Keep all visible workflow/assistant Chinese copy in `agentCopy.ts` (directory-default across `web/src/features/workflow/**/*.{ts,tsx}`) with zero `BANNED_INTERNAL_TERMS` (`DSH`, `pnpm`, `Harness`, `studio_`, etc.) and zero `dangerouslySetInnerHTML`.
  - Respect `useReducedMotion()` and preserve `AgentSettings` (`auto_confirm`, `auto_confirm_held_only`) in `AgentSettingsPanel.tsx`.
- After changing Python API models, catalogs, or workflow schemas, regenerate and verify:
  ```bash
  PYTHON=.venv/bin/python npm --prefix web run api:types
  PYTHON=.venv/bin/python npm --prefix web run catalog:gen
  PYTHON=.venv/bin/python npm --prefix web run api:check
  PYTHON=.venv/bin/python npm --prefix web run catalog:check
  ```

## 6. Branch Flow, Local Verification & CI Commands

- **Branch model (`main <- dev <- feature/* | fix/*`)**:
  - Default branch is `dev`. Regular changes branch from `dev` as `feature/<slug>` or `fix/<slug>` and merge back into `dev` via PR.
  - `main` only accepts PRs from `dev` (release promotion) or `hotfix/<slug>` (urgent fixes, then back-merge `main -> dev`).
  - Both `dev` and `main` are protected by GitHub Ruleset requiring `PR CI`. Release tags (`v*`) must point to commits on `main`.
- **Architecture guards & linting**:
  - Structural guards cover `A01–A09`, `A11`, and `A13` (concurrency/lock discipline is verified via code review + concurrency regression tests rather than static AST guard; `A13` enforces `draw_studio/` module layer import boundaries; keep modules cohesive by responsibility rather than enforcing a mechanical line-count ceiling).
  - Python static linting uses lightweight `ruff` (`ruff.toml`, rules `E9` + `F`).
  - Core tests run in parallel with `build` and require **no** built `web/dist` bundle. Production runtime Docker images contain Python 3.13 + FFmpeg only (**no** `node`, `npm`, or `pnpm`).

```bash
# Fast Python lint (E9 + Pyflakes)
ruff check app.py draw_studio tests .github/scripts

# Structural architecture guards (A01–A09, A11, A13)
.venv/bin/python -m pytest -q tests/test_architecture_guards.py

# CI scope, branch flow & sharding tests
.venv/bin/python -m pytest -q .github/scripts/test_ci_scope.py

# Core suite (uses requirements-ci-light.txt; no PyTorch or web/dist required)
.venv/bin/python .github/scripts/run_tests.py core

# ML / H3 / offload suite (requires requirements-ci.txt)
.venv/bin/python .github/scripts/run_tests.py ml

# Frontend contract checks, unit tests, production build, and real API + asset contract probe
npm --prefix web ci
PYTHON=.venv/bin/python npm --prefix web run api:check
PYTHON=.venv/bin/python npm --prefix web run catalog:check
npm --prefix web run test:unit
npm --prefix web run build
.venv/bin/python .github/scripts/verify_contracts.py

# Full Selenium browser E2E suite (runs on v* release tags and weekly schedule; requires requirements-ci-browser.txt + fresh web/dist)
.venv/bin/python .github/scripts/run_tests.py browser

# Production Docker image smoke (UID 1000, FFmpeg present, node/npm/pnpm absent, volume persistence)
docker build --build-arg BUILD_ID=local --build-arg RELEASE_VERSION=dev -t colabreel:ci .
python3 .github/scripts/image_smoke.py colabreel:ci local dev
```
