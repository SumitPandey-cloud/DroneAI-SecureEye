"""Run with `python -m pytest` from the project folder. No GPU, camera or model is needed."""

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as web  # noqa: E402
import auth  # noqa: E402

MESSAGE = "Wrong username or password."


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth, "USERS", {"ann": "right"})
    with web.app.test_client() as c:
        yield c


def test_the_right_password_logs_in(client):
    response = client.post("/login", data={"username": "ann", "password": "right"})
    assert response.status_code == 302
    assert client.get("/dashboard").status_code == 200


@pytest.mark.parametrize("name, password", [("ann", "wrong"), ("bob", "right"), ("", "")])
def test_a_failed_login_says_so_once(client, name, password):
    page = client.post("/login", data={"username": name, "password": password}).get_data(as_text=True)
    assert page.count(MESSAGE) == 1
    assert MESSAGE not in client.get("/login").get_data(as_text=True)
    assert client.get("/dashboard").status_code == 302


def test_each_login_field_has_a_label(client):
    page = client.get("/login").get_data(as_text=True)
    labels = re.findall(r'<label[^>]* for="(\w+)"', page)
    assert labels == re.findall(r'<input[^>]* id="(\w+)"', page) == ["username", "password"]
