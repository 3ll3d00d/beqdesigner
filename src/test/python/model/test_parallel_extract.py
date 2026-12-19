from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest

from model.parallel_extract import ParallelExtractionCancelled, ParallelExtractionError, extract_parallel


def test_chunk_failure_stops_active_and_queued_decodes(tmp_path, monkeypatch):
    queued = Event()
    active = Event()
    stopped = Event()
    shutdown_options = []

    class ObservedPool(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            if args[0] == 19:
                queued.set()
            return future

        def shutdown(self, wait=True, *, cancel_futures=False):
            shutdown_options.append(cancel_futures)
            super().shutdown(wait, cancel_futures=cancel_futures)

    def decode(args, cancelled):
        if Path(args[-1]).name == 'chunk-0.wav':
            assert active.wait(5) and queued.wait(5)
            raise ParallelExtractionError('first chunk failed')
        active.set()
        deadline = monotonic() + 5
        while not cancelled():
            assert monotonic() < deadline, 'Active decode was not stopped'
            sleep(0.01)
        stopped.set()
        raise ParallelExtractionCancelled()

    monkeypatch.setattr('model.parallel_extract.ThreadPoolExecutor', ObservedPool)
    monkeypatch.setattr('model.parallel_extract._ffmpeg', decode)
    destination = tmp_path / 'output.wav'
    destination.write_bytes(b'previous output')
    with pytest.raises(ParallelExtractionError, match='first chunk failed'):
        extract_parallel('source.mkv', destination, 'c0', 120, lambda: False, workers=2, chunks=20)
    assert stopped.is_set()
    assert shutdown_options == [True]
    assert destination.read_bytes() == b'previous output'
    assert not list(tmp_path.glob('.beq-extract-*'))
