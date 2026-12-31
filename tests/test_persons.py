"""Run with `python -m pytest` from the project folder. No GPU, camera or model is needed."""

import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import api  # noqa: E402
import app as web  # noqa: E402

BAD_NAMES = ["..", ".", "../../other", "..\\other", "/tmp/other", "C:other", ".hidden", "name."]


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A data folder with one file outside the dataset that must never be touched."""
    folder = tmp_path / "data"
    (folder / "dataset").mkdir(parents=True)
    (folder / "keep.txt").write_text("keep")
    monkeypatch.setattr(api, "DATASET_DIR", folder / "dataset")
    monkeypatch.setattr(api, "DB_PATH", folder / "face_db.pkl")
    return folder


@pytest.fixture
def client(data):
    with web.app.test_client() as c:
        with c.session_transaction() as session:
            session["user"] = "tester"
        yield c


@pytest.mark.parametrize("name", ["Sumit Pandey", "O'Brien", "सुमित", "J. Doe"])
def test_a_person_can_be_added_and_deleted(client, data, name):
    created = client.post("/api/persons/create", data={"name": name}).get_json()
    assert created["status"] == "created"
    assert (data / "dataset" / created["name"] / "raw").is_dir()
    assert client.post(f"/api/persons/{created['name']}/delete").status_code == 200
    assert list((data / "dataset").iterdir()) == []


@pytest.mark.parametrize("name", BAD_NAMES)
def test_a_name_cannot_create_a_folder_elsewhere(client, data, name):
    response = client.post("/api/persons/create", data={"name": name})
    assert response.status_code == 400
    assert "error" in response.get_json()
    assert list((data / "dataset").iterdir()) == []


def test_deleting_dot_dot_does_not_delete_the_data_folder(client, data):
    assert client.post("/api/persons/%2e%2e/delete").status_code == 400
    assert (data / "keep.txt").read_text() == "keep"


def test_photos_cannot_be_added_outside_the_dataset(client, data):
    files = {"images": (io.BytesIO(b"x"), "a.jpg")}
    assert client.post("/api/persons/%2e%2e/add_images", data=files).status_code == 400
    assert not (data / "raw").exists()
