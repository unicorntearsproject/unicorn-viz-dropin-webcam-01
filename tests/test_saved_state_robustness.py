"""A non-numeric value in the saved webcam state keeps the configured value
instead of failing the drop-in load (audit 2026-11-27 P3-11).

Hermetic: the real constructor over a fake GL context, the capture worker
and the udev identity scan replaced; nothing is started, no camera opened.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webcam_overlay as wo  # noqa: E402


class _FakeTexture:
    filter = None

    def write(self, *_a, **_kw) -> None: pass
    def use(self, *_a, **_kw) -> None: pass
    def release(self) -> None: pass


class _FakeCtx:
    def texture(self, *_a, **_kw): return _FakeTexture()
    def program(self, **_kw): return {}
    def buffer(self, *_a, **_kw): return object()
    def vertex_array(self, *_a, **_kw): return object()


class _NoWorker:
    def __init__(self, *_a, **_kw) -> None:
        raise AssertionError('no capture worker may start in this test')


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wo, '_CameraWorker', _NoWorker)
    monkeypatch.setattr(wo, '_scan_camera_identities', lambda: {0: 'id:Cam'})


def _system() -> 'wo.WebcamSystem':
    cfg = {'pip_position': 'hidden', 'pip_scale': 0.4, 'brightness': 1.2, 'contrast': 0.9}
    return wo.WebcamSystem(_FakeCtx(), 1920, 1080, cfg)


def test_non_numeric_pip_scale_keeps_configured(caplog) -> None:
    s = _system()
    with caplog.at_level(logging.WARNING):
        s.apply_persistence_state({'pip_scale': 'big', 'treatment': 'neon'})
    assert s._pip_scale == pytest.approx(0.4)
    assert s.current_treatment == 'neon'          # the rest still applies
    assert any('pip_scale' in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize('key', ['brightness', 'contrast'])
def test_non_numeric_camera_value_keeps_configured_default(key) -> None:
    s = _system()
    s.apply_persistence_state({
        'selected_camera_id': 'id:Cam',
        'per_camera_by_id': {'id:Cam': {key: None, 'flip_vertical': True}},
    })
    assert s._brightness == pytest.approx(1.2)
    assert s._contrast == pytest.approx(0.9)
    assert s._flip_vertical is True


def test_numeric_saved_values_still_apply() -> None:
    s = _system()
    s.apply_persistence_state({
        'pip_scale': '0.5',
        'selected_camera_id': 'id:Cam',
        'per_camera_by_id': {'id:Cam': {'brightness': 1.5, 'contrast': '1.1'}},
    })
    assert s._pip_scale == pytest.approx(0.5)
    assert s._brightness == pytest.approx(1.5)
    assert s._contrast == pytest.approx(1.1)
