"""Run with `python -m pytest` from the project folder. No GPU, camera or model is needed."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as web  # noqa: E402

PAGES = ["dashboard", "live", "alerts", "dataset", "statistics", "loading", "about", "manual"]


@pytest.fixture
def client():
    with web.app.test_client() as c:
        yield c


def log_in(client):
    with client.session_transaction() as session:
        session["user"] = "tester"


def test_login_page_opens(client):
    assert client.get("/login").status_code == 200


@pytest.mark.parametrize("page", PAGES)
def test_each_page_opens_after_login(client, page):
    log_in(client)
    assert client.get(f"/{page}").status_code == 200


@pytest.mark.parametrize("page", PAGES)
def test_each_page_needs_a_login(client, page):
    response = client.get(f"/{page}")
    assert response.status_code == 302
    assert response.location.endswith("/login")


def test_data_folder_can_be_changed(tmp_path):
    code = "import paths; print(paths.BASE)"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True, capture_output=True,
                            check=True, env={"SECUREEYE_HOME": str(tmp_path), "SYSTEMROOT": "C:\\Windows"})
    assert result.stdout.strip() == str(tmp_path)


def test_no_file_uses_one_persons_home_folder():
    for source in ROOT.glob("*.py"):
        assert "C:/Users/" not in source.read_text(encoding="utf-8"), source.name
