"""Run with `python -m pytest` from the project folder. No GPU, camera or model is needed."""

import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as web  # noqa: E402
import shared_state  # noqa: E402


def wait_for(condition):
    end = time.time() + 5
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web, "system_state", {"running": False, "thread": None, "stop": None})
    with web.app.test_client() as c:
        with c.session_transaction() as session:
            session["user"] = "tester"
        yield c
        c.post("/api/system/stop")


def use_detector(monkeypatch, run):
    module = ModuleType("combined_run")
    module.run_combined = run
    monkeypatch.setitem(sys.modules, "combined_run", module)


def running(client):
    return client.get("/api/system/status").get_json()["running"]


def test_stop_ends_the_detector_and_it_can_start_again(client, monkeypatch):
    active, most = [], []

    def run(stop):
        active.append(stop)
        most.append(len(active))
        stop.wait(5)
        time.sleep(0.05)  # closing the camera takes a moment
        active.remove(stop)

    use_detector(monkeypatch, run)
    client.post("/api/system/start")
    wait_for(lambda: active)
    assert client.post("/api/system/start").get_json()["status"] == "already_running"
    first = active[0]

    client.post("/api/system/stop")
    assert first.is_set()
    assert not running(client)
    client.post("/api/system/start")  # before the first one has finished closing
    wait_for(lambda: active and active[0] is not first)
    assert running(client)
    assert max(most) == 1  # never two at the same time


def test_a_detector_that_fails_is_not_shown_as_running(client, monkeypatch, capsys):
    def run(stop):
        raise RuntimeError("no GPU")

    use_detector(monkeypatch, run)
    assert client.post("/api/system/start").status_code == 200
    wait_for(lambda: not running(client))


def test_stop_without_start_is_harmless(client):
    assert client.post("/api/system/stop").status_code == 200


def test_the_detection_loop_ends_and_releases_the_camera(monkeypatch):
    """Runs the real loop with a fake camera and fake models."""
    torch = ModuleType("torch")
    torch.backends = SimpleNamespace(cudnn=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delitem(sys.modules, "combined_run", raising=False)
    import combined_run

    class Camera:
        released = False

        def read(self):
            assert not self.released, "read after release"
            time.sleep(0.005)
            return True, np.zeros((480, 640, 3), np.uint8)

        def release(self):
            self.released = True

    camera = Camera()
    vehicles = ModuleType("crowd_vehicle")
    vehicles.CrowdVehicleDetector = lambda: None
    monkeypatch.setitem(sys.modules, "crowd_vehicle", vehicles)
    monkeypatch.setattr(combined_run, "load_face_model", lambda: SimpleNamespace(get=lambda frame: []))
    monkeypatch.setattr(combined_run, "load_weapon_model", lambda: lambda *a, **k: [SimpleNamespace(boxes=[])])
    monkeypatch.setattr(combined_run, "load_face_db", lambda: ({}, None, []))
    monkeypatch.setattr(combined_run, "open_camera", lambda: camera)
    for worker, name in (("alert_worker", "_alert_queue"), ("cv_alert_worker", "_cv_alert_queue")):
        queue = getattr(combined_run, name)
        # Read until None, like the real workers, but without sending anything.
        monkeypatch.setattr(combined_run, worker, lambda queue=queue: list(iter(queue.get, None)))

    before = set(threading.enumerate())
    stop = threading.Event()
    thread = threading.Thread(target=combined_run.run_combined, args=(stop,), daemon=True)
    thread.start()
    wait_for(lambda: shared_state.get_frame() is not None)
    stop.set()
    thread.join(5)
    assert not thread.is_alive()
    assert camera.released
    assert shared_state.get_frame() is None
    wait_for(lambda: set(threading.enumerate()) <= before)
    monkeypatch.delitem(sys.modules, "combined_run")
