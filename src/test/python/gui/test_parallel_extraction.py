"""Opt-in real-media tests of the desktop extraction worker."""

import hashlib
import os
from pathlib import Path
import wave

import pytest
from qtpy.QtCore import QThreadPool, QTimer

from model.ffmpeg import Executor, SIGNAL_CANCELLED, SIGNAL_COMPLETE, SIGNAL_ERROR, ffmpeg_resampler
from model.parallel_extract import ParallelExtractionError


TERMINAL = (SIGNAL_CANCELLED, SIGNAL_COMPLETE, SIGNAL_ERROR)


def _media(key):
    source = os.environ.get(key)
    if not source:
        pytest.skip(f'Set {key} to run this real-media test')
    assert Path(source).is_file()
    return source


def _executor(source, target, parallel, audio_index=0):
    target.mkdir()
    executor = Executor(source, str(target), parallel_extraction=parallel, parallel_workers=10, parallel_chunks=20)
    executor.probe_file()
    executor.update_spec(audio_index, -1, True)
    return executor


def _pcm(path):
    with wave.open(str(path), 'rb') as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (1000, 1, 3)
        digest = hashlib.sha256()
        while data := wav.readframes(262144):
            digest.update(data)
        return wav.getnframes(), digest.hexdigest()


def _run_desktop(qtbot, executor, cancel=False):
    events = []
    last_progress = -10

    def handle_progress(key, value):
        nonlocal last_progress
        events.append((key, value))
        if key == 'out_time_ms' and value and value != 'N/A' and executor.duration_micros:
            percentage = min(100, max(0, int(100 * int(value) / executor.duration_micros)))
            if percentage >= last_progress + 10:
                last_progress = percentage
                print(f'  Extraction progress: {percentage}%', flush=True)

    executor.progress_handler = handle_progress
    executor.execute()
    if cancel:
        print('  Scheduling cancellation after one second', flush=True)
        QTimer.singleShot(1000, executor.cancel)
    qtbot.waitUntil(lambda: any(key in TERMINAL for key, _ in events), timeout=600000)
    assert QThreadPool.globalInstance().waitForDone(5000)
    return next(event for event in events if event[0] in TERMINAL)


def _assert_extraction_matches_serial(qtbot, tmp_path, source, audio_index, codec, fast):
    track = f'Audio track {audio_index + 1} ({codec})'
    trial = _executor(source, tmp_path / 'trial', True, audio_index)
    assert trial.audio_stream_data[audio_index]['codec_name'] == codec
    print(f'  {track}: generating serial PCM reference', flush=True)
    serial = _executor(source, tmp_path / 'serial', False, audio_index)
    kind, details = _run_desktop(qtbot, serial)
    assert kind == SIGNAL_COMPLETE, details

    print(f'  {track}: running opt-in extraction (expect {"parallel" if fast else "serial"})', flush=True)
    kind, details = _run_desktop(qtbot, trial)
    assert kind == SIGNAL_COMPLETE, details
    assert ('Parallel extraction completed (10 workers, 20 fixed chunks).' in details) is fast
    if not fast:
        assert 'Using serial extraction: input or settings outside experimental scope.' in details
    samples, digest = _pcm(trial.get_output_path())
    assert (samples, digest) == _pcm(serial.get_output_path())
    assert not list((tmp_path / 'trial').glob('.beq-extract-*'))
    print(f'  {track}: {samples:,} samples match serial (SHA-256 {digest})', flush=True)


@pytest.mark.requires_ffmpeg
@pytest.mark.parametrize(('key', 'codec', 'fast'), [
    ('BEQ_X_TRUEHD', 'truehd', True),
    ('BEQ_X_DTS', 'dts', True),
    ('BEQ_X_EAC3', 'eac3', False),
])
def test_desktop_extraction_matches_serial(qtbot, tmp_path, key, codec, fast):
    source = _media(key)
    if fast and ffmpeg_resampler() != 'soxr':
        pytest.skip('Parallel extraction requires SoXR')
    _assert_extraction_matches_serial(qtbot, tmp_path, source, 0, codec, fast)


@pytest.mark.requires_ffmpeg
@pytest.mark.parametrize(('audio_index', 'codec', 'fast'), [
    pytest.param(1, 'ac3', False, id='track-2-ac3-serial'),
    pytest.param(4, 'truehd', True, id='track-5-truehd-parallel'),
])
def test_desktop_mixed_tracks_match_serial(qtbot, tmp_path, audio_index, codec, fast):
    source = _media('BEQ_X_MIXED_TRACKS')
    if fast:
        assert ffmpeg_resampler() == 'soxr', 'Mixed-track parallel validation requires SoXR'
    _assert_extraction_matches_serial(qtbot, tmp_path, source, audio_index, codec, fast)


@pytest.mark.requires_ffmpeg
@pytest.mark.parametrize(('target', 'error'), [
    pytest.param('model.parallel_extract._align', ParallelExtractionError('injected unsafe overlap'), id='overlap'),
    pytest.param('model.ffmpeg.extract_parallel', RuntimeError('injected thread startup failure'), id='thread-start'),
    pytest.param('model.ffmpeg.extract_parallel', MemoryError('injected allocation failure'), id='allocation'),
])
def test_desktop_falls_back_when_parallel_fails(qtbot, tmp_path, monkeypatch, target, error):
    source = _media('BEQ_X_DTS')
    if ffmpeg_resampler() != 'soxr':
        pytest.skip('Parallel extraction requires SoXR')

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(target, fail)
    print(f'  Verifying serial recovery after {error}', flush=True)
    trial = _executor(source, tmp_path / 'trial', True)
    kind, details = _run_desktop(qtbot, trial)
    assert kind == SIGNAL_COMPLETE, details
    assert f'Using serial extraction after parallel attempt: {error}' in details
    print('  Generating serial PCM reference for the recovered output', flush=True)
    serial = _executor(source, tmp_path / 'serial', False)
    serial.run_sync()
    assert _pcm(trial.get_output_path()) == _pcm(serial.get_output_path())
    assert not list((tmp_path / 'trial').glob('.beq-extract-*'))


@pytest.mark.requires_ffmpeg
def test_desktop_cancel_does_not_publish_partial_parallel_output(qtbot, tmp_path):
    source = _media('BEQ_X_TRUEHD')
    if ffmpeg_resampler() != 'soxr':
        pytest.skip('Parallel extraction requires SoXR')
    trial = _executor(source, tmp_path / 'trial', True)
    destination = Path(trial.get_output_path())
    destination.write_bytes(b'previous output')
    print('  Starting parallel extraction over an existing destination', flush=True)
    kind, details = _run_desktop(qtbot, trial, cancel=True)
    assert kind == SIGNAL_CANCELLED, details
    assert destination.read_bytes() == b'previous output'
    assert not list((tmp_path / 'trial').glob('.beq-extract-*'))
