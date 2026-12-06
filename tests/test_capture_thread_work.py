"""Camera work stays off the render thread, and the camera goes dark when off.

Regression tests for the webcam audit 2026-11-27 (and 2026-09-30 E5):

- P2-7: every new camera frame cost the render thread 13.8 ms at 720p with
  default settings: a copy out of the worker, a horizontal flip undoing the
  capture thread's own mirror, and (brightness/contrast not 1.0) a float32
  pass over the whole frame.  That work now runs on the capture thread and
  must give the byte-identical picture.
- P2-8: the MIDI "toggle webcam" action stopped drawing but left the camera
  capturing (LED on).
- P2-9 / E5: discovery opened every /dev/video* node on the render thread
  (start, first show, REDISC), including cameras the operator disabled.

Hermetic: cv2's VideoCapture, the device list, the capture worker and the GL
context are stand-ins.  No camera or video device is ever opened.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webcam_overlay as wo  # noqa: E402

cv2 = pytest.importorskip('cv2')


# ------------------------------------------------------------------ fakes

class _FakeTexture:
    filter = None

    def __init__(self, data=None) -> None:
        self.uploads = [] if data is None else [bytes(memoryview(data))]

    def write(self, data, *_a, **_kw) -> None:
        self.uploads.append(bytes(memoryview(data)))

    def use(self, *_a, **_kw) -> None: pass
    def release(self) -> None: pass


class _FakeCtx:
    def __init__(self) -> None:
        self.textures: list[_FakeTexture] = []

    def texture(self, _size, _components, data=None, **_kw):
        tex = _FakeTexture(data)
        self.textures.append(tex)
        return tex

    def program(self, **_kw): return {}
    def buffer(self, *_a, **_kw): return object()
    def vertex_array(self, *_a, **_kw): return object()


class _FakeWorker:
    """Capture worker stand-in: records lifecycle, opens nothing."""

    instances: list['_FakeWorker'] = []

    def __init__(self, device, *_a, **_kw) -> None:
        self.device = device
        self.alive = False
        _FakeWorker.instances.append(self)

    def start(self) -> None: self.alive = True
    def is_alive(self) -> bool: return self.alive
    def stop(self) -> None: self.alive = False
    def join(self, timeout=None) -> None: pass
    def request_device(self, device) -> None: self.device = device
    def set_selfie_seg_mode(self, _mode) -> None: pass
    def set_selfie_seg_tuning(self, *_a) -> None: pass


@pytest.fixture
def hermetic(monkeypatch: pytest.MonkeyPatch):
    _FakeWorker.instances = []
    monkeypatch.setattr(wo, '_CV2', True)
    monkeypatch.setattr(wo, '_CameraWorker', _FakeWorker)
    monkeypatch.setattr(wo, '_scan_camera_identities', lambda: {})
    monkeypatch.setattr(wo, '_camera_model_name', lambda _idx: '')


def _system(**cfg) -> 'wo.WebcamSystem':
    return wo.WebcamSystem(_FakeCtx(), 1920, 1080, {'pip_position': 'bottom_right', **cfg})


# ------------------------------------------------- P2-7: same picture, other thread

def _old_pipeline(bgr: np.ndarray, flip_h: bool, flip_v: bool,
                  brightness: float, contrast: float) -> np.ndarray:
    """What 1.9.0 aired: mirror on the capture thread, then on the render
    thread the configured flips and the float32 brightness/contrast pass."""
    frame = cv2.flip(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 1)
    if flip_h and flip_v:
        frame = np.ascontiguousarray(frame[::-1, ::-1, :])
    elif flip_h:
        frame = np.ascontiguousarray(frame[:, ::-1, :])
    elif flip_v:
        frame = np.ascontiguousarray(frame[::-1, :, :])
    if brightness != 1.0 or contrast != 1.0:
        rgb = frame[..., :3].astype(np.float32) / 255.0
        rgb = (rgb - 0.5) * contrast + 0.5
        rgb *= brightness
        rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        frame = np.dstack((rgb, frame[..., 3])) if frame.shape[2] == 4 else rgb
    return frame


@pytest.mark.parametrize('flip_h', [True, False])
@pytest.mark.parametrize('flip_v', [False, True])
@pytest.mark.parametrize('levels', [(1.0, 1.0), (1.2, 1.0), (0.85, 1.35), (2.0, 0.2)])
def test_capture_thread_gives_the_same_picture_as_before(flip_h, flip_v, levels) -> None:
    bgr = np.random.default_rng(7).integers(0, 256, (36, 64, 3), dtype=np.uint8)
    worker = wo._CameraWorker(0, 64, 36, 30)          # constructed, never started
    worker.set_image_params(flip_h, flip_v, *levels)
    out = worker._process(bgr)
    assert np.array_equal(out, _old_pipeline(bgr, flip_h, flip_v, *levels))


def test_a_segmentation_matte_rides_through_unscaled() -> None:
    bgr = np.random.default_rng(3).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    matte = np.random.default_rng(4).integers(0, 256, (20, 30), dtype=np.uint8)
    worker = wo._CameraWorker(0, 30, 20, 30, selfie_seg_mode='transparent')
    worker._apply_selfie_seg = lambda f: np.dstack((f, matte))
    worker.set_image_params(True, True, 1.3, 0.9)
    # Reference: mirror, matte, then the render-side flips and levels of 1.9.0.
    mirrored = cv2.flip(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 1)
    rgba = np.ascontiguousarray(np.dstack((mirrored, matte))[::-1, ::-1, :])
    rgb = rgba[..., :3].astype(np.float32) / 255.0
    rgb = np.clip((((rgb - 0.5) * 0.9 + 0.5) * 1.3) * 255.0, 0.0, 255.0).astype(np.uint8)
    expected = np.dstack((rgb, rgba[..., 3]))
    assert np.array_equal(worker._process(bgr), expected)


class _FrameWorker:
    """Hands out one finished 720p frame per sequence number."""

    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame
        self.seq = 0
        self.params: tuple | None = None

    def set_image_params(self, *params) -> None:
        self.params = params

    def latest_if_newer(self, seen):
        if seen == self.seq:
            return None, self.seq
        return self.frame, self.seq

    def is_alive(self) -> bool:
        return True


@pytest.mark.parametrize('brightness', [1.0, 1.2])
def test_render_thread_uploads_the_worker_frame_untouched(hermetic, brightness) -> None:
    s = _system()
    assert s._flip_horizontal is True                 # the shipped default
    s._brightness = brightness
    frame = np.random.default_rng(1).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    s._worker = _FrameWorker(frame)
    s._worker.seq = 1
    tex = s._get_camera_texture()
    # No flip, no float pass: the bytes on the GPU are the worker's bytes.
    assert tex.uploads == [frame.tobytes()]
    # ...and the settings went to the worker, which applies them.
    assert s._worker.params == (True, False, brightness, 1.0)


# ------------------------------------------------------- P2-8: MIDI toggle

def test_midi_toggle_off_releases_the_camera_and_on_restarts_it(hermetic, monkeypatch) -> None:
    monkeypatch.setattr(wo, '_run_in_background', lambda job, _name: job(), raising=False)
    monkeypatch.setattr(wo.WebcamSystem, '_enumerate_cameras',
                        staticmethod(lambda _assume=frozenset(): [0]))
    s = _system()
    s.start()
    first = s._worker
    assert first is not None and first.is_alive()

    s._midi_toggle()
    assert s.enabled is False
    assert not first.is_alive() and s._worker is None    # camera released, LED off

    s._midi_toggle()
    assert s.enabled is True
    assert s._worker is not None and s._worker.is_alive()


def test_midi_toggle_on_while_hidden_opens_nothing(hermetic, monkeypatch) -> None:
    monkeypatch.setattr(wo, '_run_in_background', lambda job, _name: job(), raising=False)
    monkeypatch.setattr(wo.WebcamSystem, '_enumerate_cameras',
                        staticmethod(lambda _assume=frozenset(): [0]))
    s = _system(pip_position='hidden')
    s._midi_toggle()                                    # off
    s._midi_toggle()                                    # on, still hidden
    assert s._worker is None


# --------------------------------------------- P2-9 / E5: discovery off-thread

class _Cv2Probe:
    """cv2 stand-in that records every device open and on which thread."""

    CAP_V4L2 = 200

    def __init__(self, capture_nodes: set[int]) -> None:
        self.capture_nodes = capture_nodes
        self.opens: list[tuple[int, int]] = []
        probe = self

        class _Cap:
            def __init__(self, idx, *_a) -> None:
                self.idx = idx
                probe.opens.append((idx, threading.get_ident()))

            def isOpened(self) -> bool:
                return self.idx in probe.capture_nodes

            def release(self) -> None:
                pass

        self.VideoCapture = _Cap


@pytest.fixture
def six_nodes(hermetic, monkeypatch):
    """Three cameras with a metadata node each: /dev/video0..5."""
    if sys.platform == 'win32':
        pytest.skip('the V4L2 node scan is Linux-only')
    probe = _Cv2Probe({0, 2, 4})
    monkeypatch.setattr(wo, 'cv2', probe, raising=False)
    import glob
    monkeypatch.setattr(glob, 'glob', lambda pattern: [f'/dev/video{i}' for i in range(6)]
                        if pattern == '/dev/video*' else [])
    threads: list[threading.Thread] = []

    def _spawn(job, name) -> None:
        t = threading.Thread(target=job, name=name, daemon=True)
        threads.append(t)
        t.start()

    monkeypatch.setattr(wo, '_run_in_background', _spawn, raising=False)
    return SimpleNamespace(probe=probe, threads=threads)


def _finish_discovery(s: 'wo.WebcamSystem', threads: list[threading.Thread]) -> None:
    for t in threads:
        t.join(timeout=10)
    s._apply_discovery_result()                         # what render() does each frame


def test_start_opens_no_device_on_the_calling_thread(six_nodes) -> None:
    main = threading.get_ident()
    s = _system()
    s.start()
    assert [i for i, tid in six_nodes.probe.opens if tid == main] == []
    _finish_discovery(s, six_nodes.threads)
    assert sorted(i for i, _ in six_nodes.probe.opens) == [0, 1, 2, 3, 4, 5]
    assert s._available_cameras == [0, 2, 4]
    # Capture starts once the scan is in, on the first camera.
    assert s._worker is not None and s._worker.is_alive() and s._active_device == 0


def test_capture_starts_whichever_way_the_scan_race_goes(six_nodes, monkeypatch) -> None:
    # The scan finishes before start() looks at the list, rather than after.
    def _spawn_and_finish(job, name) -> None:
        t = threading.Thread(target=job, name=name, daemon=True)
        t.start()
        t.join(timeout=10)

    monkeypatch.setattr(wo, '_run_in_background', _spawn_and_finish)
    s = _system()
    s.start()
    assert s._worker is not None and s._worker.is_alive() and s._active_device == 0


def test_rediscover_while_live_opens_nothing_here_and_skips_the_live_camera(six_nodes) -> None:
    s = _system()
    s.start()
    _finish_discovery(s, six_nodes.threads)
    six_nodes.probe.opens.clear()
    main = threading.get_ident()
    assert s._operator_panel_action('rediscover', None) is not None
    assert [i for i, tid in six_nodes.probe.opens if tid == main] == []
    _finish_discovery(s, six_nodes.threads)
    opened = sorted(i for i, _ in six_nodes.probe.opens)
    assert 0 not in opened                              # on air: never reopened
    assert s._available_cameras == [0, 2, 4]


def test_disabled_cameras_are_never_opened_but_stay_listed(six_nodes) -> None:
    s = _system()
    s.start()
    _finish_discovery(s, six_nodes.threads)
    assert s.set_camera_enabled(2, False)
    six_nodes.probe.opens.clear()
    s.rediscover_cameras()
    _finish_discovery(s, six_nodes.threads)
    assert 2 not in [i for i, _ in six_nodes.probe.opens]
    assert [d['id'] for d in s.list_cameras()] == [0, 2, 4]
    assert s._available_cameras == [0, 4]
