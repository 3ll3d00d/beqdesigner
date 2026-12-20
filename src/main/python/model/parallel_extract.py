"""Opt-in fixed-chunk mono extraction. The caller retains the serial fallback."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event
import os
import shutil
import struct
import subprocess
import tempfile
import wave

import numpy as np


WORKERS = 6
CHUNKS = 12
RATE = 48000
MIN_CHUNK_SECONDS = 6


class ParallelExtractionError(Exception):
    """The parallel candidate could not establish a safe output."""


class ParallelExtractionCancelled(Exception):
    """The caller cancelled an in-flight parallel extraction."""


class Segment:
    """Read ranges from the mono s32 WAV written by FFmpeg."""

    def __init__(self, path):
        self.path = path
        with path.open('rb') as file:
            if file.read(4) != b'RIFF' or len(file.read(4)) != 4 or file.read(4) != b'WAVE':
                raise ParallelExtractionError('Expected RIFF WAV chunk')
            format_ok = False
            while header := file.read(8):
                if len(header) != 8:
                    break
                chunk, size = struct.unpack('<4sI', header)
                position = file.tell()
                if chunk == b'fmt ' and 16 <= size <= 64:
                    fmt = file.read(size)
                    if len(fmt) < 16:
                        break
                    tag, channels, rate, _, align, bits = struct.unpack_from('<HHIIHH', fmt)
                    integer_pcm = tag == 1 or (
                        tag == 0xfffe and fmt[24:40] == bytes.fromhex('0100000000001000800000aa00389b71'))
                    format_ok = integer_pcm and (channels, rate, align, bits) == (1, RATE, 4, 32)
                if chunk == b'data':
                    if format_ok and size > 0 and size % 4 == 0 and position + size <= path.stat().st_size:
                        self.offset = position
                        self.samples = size // 4
                        return
                    break
                file.seek(position + size + size % 2)
        raise ParallelExtractionError('Invalid mono s32 WAV chunk')

    def read(self, start, end):
        if not 0 <= start <= end <= self.samples:
            raise ParallelExtractionError('Chunk does not cover the requested audio')
        with self.path.open('rb') as file:
            file.seek(self.offset + 4 * start)
            data = file.read(4 * (end - start))
        if len(data) != 4 * (end - start):
            raise ParallelExtractionError('Unexpected end of chunk')
        return data


def _align(previous, previous_origin, current, seek, boundary):
    radius = RATE // 10
    width = RATE // 2
    for offset in (0, -RATE // 2, RATE // 2):
        start = boundary + offset - width // 2
        left, right = start - previous_origin, start - seek - radius
        if left < 0 or left + width > previous.samples or right < 0 or right + width + 2 * radius > current.samples:
            continue
        reference = np.frombuffer(previous.read(left, left + width), dtype='<i4')
        search = np.frombuffer(current.read(right, right + width + 2 * radius), dtype='<i4')
        x = reference.astype(np.float64) / 2**31
        x -= x.mean()
        energy = x @ x
        if energy < 1e-8:
            continue
        y = search.astype(np.float64) / 2**31
        size = 1 << (len(y) + width - 2).bit_length()
        dots = np.fft.irfft(np.fft.rfft(y, size) * np.fft.rfft(x[::-1], size), size)[width-1:len(y)]
        sums = np.r_[0., np.cumsum(y)]
        squares = np.r_[0., np.cumsum(y*y)]
        variance = squares[width:] - squares[:-width] - (sums[width:] - sums[:-width])**2 / width
        corr = dots / np.sqrt(energy * np.maximum(variance, 1e-30))
        best = int(np.argmax(corr))
        if corr[best] < 0.999 or not np.array_equal(reference, search[best:best + width]):
            continue
        runner_up = np.max(np.delete(corr, best))
        if corr[best] - runner_up < 1e-10:
            continue
        origin = start - right - best
        # Verify the samples across the actual cut as well as the identifying window.
        left = boundary - RATE // 4 - previous_origin
        right = boundary - RATE // 4 - origin
        if (0 <= left <= previous.samples - width and 0 <= right <= current.samples - width
                and previous.read(left, left + width) == current.read(right, right + width)):
            return origin
    raise ParallelExtractionError('No exact, unambiguous chunk overlap')


def _check_cancelled(cancelled):
    if cancelled():
        raise ParallelExtractionCancelled()


def _ffmpeg(args, cancelled):
    _check_cancelled(cancelled)
    with subprocess.Popen(['ffmpeg', '-hide_banner', '-nostdin', '-v', 'error', *args],
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
        try:
            while True:
                _check_cancelled(cancelled)
                try:
                    _, stderr = process.communicate(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except ParallelExtractionCancelled:
            process.kill()
            process.communicate()
            raise
        if process.returncode:
            raise ParallelExtractionError(stderr.decode('utf-8', errors='replace').strip() or
                                          f'FFmpeg exited {process.returncode}')
        return stderr


def extract_parallel(source, output, mix, duration_s, cancelled, progress=None, *,
                     workers=WORKERS, chunks=CHUNKS, audio_stream_index=0):
    """Extract the zero-based audio track and publish it after strict overlap and coverage checks."""
    expected_samples = round(duration_s * RATE)
    starts = [expected_samples * i // (chunks * RATE) * RATE for i in range(chunks)]
    seeks = [max(0, start - 2 * RATE) for start in starts]
    target = Path(output)
    # WAV chunk storage plus the joined full-rate WAV and some room for retries.
    if shutil.disk_usage(target.parent).free < expected_samples * 12:
        raise ParallelExtractionError('Insufficient free space for parallel scratch audio')
    with tempfile.TemporaryDirectory(prefix='.beq-extract-', dir=target.parent) as scratch:
        scratch = Path(scratch)
        stop_decoding = Event()

        def decoding_cancelled():
            return stop_decoding.is_set() or cancelled()

        def decode(index, seek, suffix=''):
            path = scratch / f'chunk-{index}{suffix}.wav'
            args = ['-drc_scale', '0']
            if seek:
                args += ['-ss', str(seek // RATE)]
            args += ['-i', str(source)]
            if index + 1 < chunks:
                args += ['-t', str((starts[index + 1] + 2 * RATE - seek) // RATE)]
            args += ['-filter_complex', f'[0:a:{audio_stream_index}]pan=mono|c0={mix}[s0]', '-map', '[s0]',
                     '-map_metadata', '-1', '-map_chapters', '-1', '-c:a', 'pcm_s32le', str(path)]
            _ffmpeg(args, decoding_cancelled)
            return Segment(path)

        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = {pool.submit(decode, i, seek): i for i, seek in enumerate(seeks)}
            segments = [None] * chunks
            for count, future in enumerate(as_completed(futures), 1):
                segments[futures[future]] = future.result()
                if progress:
                    progress('out_time_ms', str(round(duration_s * 1_000_000 * count / chunks * 0.8)))

            retries = {}
            previous = 0
            for i, segment in enumerate(segments[:-1]):
                requested = starts[i + 1] + 2 * RATE - seeks[i]
                if requested - segment.samples <= RATE // 10:
                    previous = seeks[i]
                elif previous < seeks[i]:
                    retries[pool.submit(decode, i, previous, '-retry')] = (i, previous)
            for future in as_completed(retries):
                i, seek = retries[future]
                segments[i] = future.result()
                seeks[i] = seek
        finally:
            stop_decoding.set()
            pool.shutdown(cancel_futures=True)

        joined = scratch / 'joined.wav'
        origin = 0
        with wave.open(str(joined), 'wb') as wav:
            wav.setparams((1, 4, RATE, 0, 'NONE', 'not compressed'))
            for i, segment in enumerate(segments):
                _check_cancelled(cancelled)
                if i:
                    origin = _align(segments[i-1], origin, segment, seeks[i], starts[i])
                lo = starts[i] - origin
                if i + 1 < chunks:
                    hi = starts[i+1] - origin
                else:
                    hi = segment.samples
                    if abs(origin + hi - expected_samples) > RATE // 10:
                        raise ParallelExtractionError('Decoded audio end disagrees with the probed duration')
                if not 0 <= lo < hi <= segment.samples:
                    raise ParallelExtractionError('Chunk does not cover its assigned samples')
                for pos in range(lo, hi, 262144):
                    _check_cancelled(cancelled)
                    wav.writeframesraw(segment.read(pos, min(pos + 262144, hi)))
        candidate = scratch / 'candidate.wav'
        stderr = _ffmpeg(['-i', str(joined), '-af', 'aresample=1000:resampler=soxr',
                          '-c:a', 'pcm_s24le', str(candidate)], cancelled)
        _check_cancelled(cancelled)
        os.replace(candidate, target)
        return f'Parallel extraction completed ({workers} workers, {chunks} fixed chunks).'.encode(), stderr
