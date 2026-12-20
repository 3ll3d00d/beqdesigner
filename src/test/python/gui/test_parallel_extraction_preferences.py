"""Verify that the desktop saves and uses the editable chunk settings."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from unittest.mock import MagicMock

import psutil
import pytest
from qtpy.QtCore import QSettings
from qtpy.QtWidgets import QMessageBox

import ui.beq  # noqa: F401 -- initialise the UI before ExtractAudioDialog imports app

from model.extract import ExtractAudioDialog
from model.ffmpeg import SIGNAL_COMPLETE, ffmpeg_resampler
from model.preferences import COMPRESS_FORMAT_NATIVE, EXTRACTION_CPU_CORES, EXTRACTION_MIX_MONO, EXTRACTION_PARALLEL, \
    EXTRACTION_PARALLEL_CHUNKS, EXTRACTION_PARALLEL_WORKERS, Preferences
from model.preferences_dialog import PreferencesDialog
from test_parallel_extraction import _media, _run_desktop


PARALLEL_COUNT_KEYS = (EXTRACTION_CPU_CORES, EXTRACTION_PARALLEL_WORKERS, EXTRACTION_PARALLEL_CHUNKS)


@pytest.fixture
def settings_dialogs(qtbot, tmp_path, monkeypatch):
    settings_path = str(tmp_path / 'settings.ini')
    style_root = Path(__file__).resolve().parents[3] / 'main' / 'python'

    def unexpected_dialog(_parent, title, text='', *args, **kwargs):
        pytest.fail(f'Unexpected modal dialog: {title}: {text}')

    monkeypatch.setattr(PreferencesDialog, 'alert_on_change', unexpected_dialog)
    monkeypatch.setattr(QMessageBox, 'critical', unexpected_dialog)

    def open_dialog():
        settings = QSettings(settings_path, QSettings.Format.IniFormat)
        preferences = Preferences(settings)
        dialog = PreferencesDialog(preferences, str(style_root), MagicMock())
        qtbot.addWidget(dialog)
        return settings, preferences, dialog

    return open_dialog


def _save_overrides(settings_dialogs, workers=9, chunks=18):
    settings, _, dialog = settings_dialogs()
    dialog.parallelExtraction.setChecked(True)
    dialog.parallelCpuCores.setValue(16)
    dialog.parallelWorkers.setValue(workers)
    dialog.parallelChunks.setValue(chunks)
    dialog.decimate.setChecked(True)
    dialog.monoMix.setChecked(True)
    print('  Saving temporary extraction preferences and reopening the dialog', flush=True)
    dialog.accept()
    settings.sync()
    _, saved, reopened = settings_dialogs()
    assert reopened.parallelExtraction.isChecked()
    assert _dialog_counts(reopened) == (16, workers, chunks)
    return saved, reopened


def _dialog_counts(dialog):
    return dialog.parallelCpuCores.value(), dialog.parallelWorkers.value(), dialog.parallelChunks.value()


@pytest.mark.parametrize(('physical', 'logical_count', 'expected'), [
    pytest.param(12, 24, (12, 10, 20), id='uses-physical-cores'),
    pytest.param(2, 4, (2, 1, 2), id='at-least-one-worker'),
    pytest.param(64, 128, (64, 32, 64), id='caps-workers'),
    pytest.param(None, 24, (8, 6, 12), id='unknown-physical-count'),
    pytest.param(0, 24, (8, 6, 12), id='invalid-physical-count'),
    pytest.param(25, 24, (8, 6, 12), id='inconsistent-counts'),
])
def test_fresh_parallel_defaults_use_physical_cores(settings_dialogs, monkeypatch, physical, logical_count, expected):
    monkeypatch.setattr(psutil, 'cpu_count', lambda *, logical: logical_count if logical else physical)
    settings, preferences, dialog = settings_dialogs()
    assert _dialog_counts(dialog) == expected
    assert (dialog.parallelWorkers.maximum(), dialog.parallelChunks.maximum()) == (32, 128)
    assert tuple(preferences.get(key) for key in PARALLEL_COUNT_KEYS) == expected
    assert not any(settings.contains(key) for key in PARALLEL_COUNT_KEYS)
    assert not dialog.parallelExtraction.isChecked()


def test_fresh_parallel_defaults_when_detection_fails(settings_dialogs, monkeypatch):
    monkeypatch.setattr(psutil, 'cpu_count', MagicMock(side_effect=OSError('CPU topology unavailable')))
    _, _, dialog = settings_dialogs()
    assert _dialog_counts(dialog) == (8, 6, 12)


def test_fresh_parallel_defaults_on_this_machine(settings_dialogs):
    try:
        physical = psutil.cpu_count(logical=False)
        logical = psutil.cpu_count(logical=True)
    except (OSError, RuntimeError, ValueError):
        physical = logical = None
    expected_cores = physical if physical and (logical is None or physical <= logical) else 8
    expected_workers = min(32, max(1, expected_cores - 2))
    _, _, dialog = settings_dialogs()
    assert _dialog_counts(dialog) == (expected_cores, expected_workers, expected_workers * 2)
    print(f'  Detected {physical} physical cores and {logical} logical CPUs. '
          f'Fresh settings show {expected_cores} cores, {expected_workers} workers, and {expected_workers * 2} chunks.',
          flush=True)


def test_partial_saved_parallel_settings_fill_only_missing_values(settings_dialogs):
    _, saved, _ = settings_dialogs()
    saved.set(EXTRACTION_CPU_CORES, 16)
    saved.set(EXTRACTION_PARALLEL_WORKERS, 9)
    _, _, dialog = settings_dialogs()
    assert _dialog_counts(dialog) == (16, 9, 18)


def test_core_count_updates_editable_fields_and_overrides_persist(settings_dialogs, monkeypatch):
    monkeypatch.setattr(psutil, 'cpu_count', lambda *, logical: 24 if logical else 12)
    print('  Opening Preferences with a clean settings file', flush=True)
    _, _, dialog = settings_dialogs()
    assert _dialog_counts(dialog) == (12, 10, 20)
    dialog.parallelCpuCores.setValue(16)
    assert (dialog.parallelWorkers.value(), dialog.parallelChunks.value()) == (14, 28)
    dialog.parallelCpuCores.setValue(2)
    assert (dialog.parallelWorkers.value(), dialog.parallelChunks.value()) == (1, 2)
    _save_overrides(settings_dialogs, workers=9, chunks=17)
    detect_cores = MagicMock(return_value=4)
    monkeypatch.setattr(psutil, 'cpu_count', detect_cores)
    _, saved, reopened = settings_dialogs()
    assert _dialog_counts(reopened) == (16, 9, 17)
    assert tuple(saved.get(key) for key in PARALLEL_COUNT_KEYS) == (16, 9, 17)
    detect_cores.assert_not_called()
    reopened.parallelCpuCores.setValue(8)
    assert (reopened.parallelWorkers.value(), reopened.parallelChunks.value()) == (6, 12)


@pytest.mark.requires_ffmpeg
def test_desktop_extraction_uses_saved_manual_counts(qtbot, tmp_path, monkeypatch, settings_dialogs):
    source = _media('BEQ_X_TRUEHD')
    if ffmpeg_resampler() != 'soxr':
        pytest.skip('Parallel extraction requires SoXR')
    workers, chunks = 9, 18
    if os.environ.get('BEQ_X_VERIFY_SAVED_OVERRIDE') == '1':
        user_settings = QSettings('3ll3d00d', 'beqdesigner')
        workers = user_settings.value(EXTRACTION_PARALLEL_WORKERS, -1, type=int)
        chunks = user_settings.value(EXTRACTION_PARALLEL_CHUNKS, -1, type=int)
        assert (workers, chunks) == (10, 20), (
            f'Saved Preferences show {workers} workers / {chunks} chunks. Save 10 / 20 in the app first.')
        assert user_settings.value(EXTRACTION_PARALLEL, False, type=bool), (
            'Enable and save Experimental parallel audio extraction in the app first.')
        print('  Read the saved 10-worker / 20-chunk override without changing user preferences', flush=True)
    saved, _ = _save_overrides(settings_dialogs, workers, chunks)
    assert saved.get(EXTRACTION_MIX_MONO)
    observed_workers = []
    initial_chunks = []

    class ObservedPool(ThreadPoolExecutor):
        def __init__(self, *, max_workers):
            super().__init__(max_workers=max_workers)
            observed_workers.append(max_workers)

        def submit(self, fn, /, *args, **kwargs):
            if len(args) == 2:
                initial_chunks.append(args[0])
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr('model.parallel_extract.ThreadPoolExecutor', ObservedPool)
    dialog = ExtractAudioDialog(None, saved, MagicMock())
    qtbot.addWidget(dialog)
    dialog.targetDir.setText(str(tmp_path))
    dialog.audioFormat.setCurrentText(COMPRESS_FORMAT_NATIVE)
    dialog.inputFile.setText(source)
    dialog._ExtractAudioDialog__probe_file()
    dialog.audioStreams.setCurrentIndex(0)
    dialog.videoStreams.setCurrentIndex(0)
    dialog.updateFfmpegSpec()
    executor = dialog._ExtractAudioDialog__executor
    print(f'  Running desktop extraction with {workers} workers / {chunks} chunks', flush=True)
    kind, details = _run_desktop(qtbot, executor)
    assert kind == SIGNAL_COMPLETE, details
    assert f'Parallel extraction completed ({workers} workers, {chunks} fixed chunks).' in details
    assert observed_workers == [workers]
    assert initial_chunks == list(range(chunks))
