"""Run the same frontend client scenarios against the real ASGI app and Vite mock."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from draw_studio.application import create_app
from tests.harness_fixture import stateful_model
from tests.http_fixture import serving


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        secret = root / "secret.env"
        secret.write_text("password=contract-fixture\ntoken=fixture-only\n", encoding="utf-8")
        app = create_app(root=root)
        with patch.dict(os.environ, {"QP_SECRET": str(secret)}), serving(app) as url, stateful_model(
            root, runtime=app.state.runtime, url=url
        ) as (gateway, _):
            app.state.runtime.studio.llm.save(kind="openai", name="fixture", base_url_value=gateway,
                                              api_key="fixture", models=["test"])
            subprocess.run(["node", "scripts/client-contract.mjs", url], cwd=ROOT / "web", check=True, timeout=150)


if __name__ == "__main__":
    main()
