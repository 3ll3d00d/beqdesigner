import datetime
import functools
import json
import logging
import math
import os
import platform
import select
import shutil
import socket
import socketserver
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from ffmpeg.nodes import filter_operator, FilterNode

import ffmpeg
from model.iir import Passthrough, FilterType, ComplexHighPass, ComplexLowPass
from model.bdmv import first_clip, is_aacs_encrypted
from model.execution_events import emit_execution_event
from model.parallel_extract import CHUNKS, MIN_CHUNK_SECONDS, WORKERS, ParallelExtractionCancelled, \
    extract_parallel
from model.preferences import COMPRESS_FORMAT_NATIVE, COMPRESS_FORMAT_FLAC, COMPRESS_FORMAT_EAC3, COMPRESS_FORMAT_AC3, \
    MAX_EXTRACTION_WORKERS, MAX_EXTRACTION_CHUNKS

logger = logging.getLogger('progress')

MAIN = str(10 ** (-20.2 / 20.0))
LFE = str(10 ** (-10.2 / 20.0))

SIGNAL_CONNECTED = 'signal_connected'
SIGNAL_ERROR = 'signal_error'
SIGNAL_COMPLETE = 'signal_complete'
SIGNAL_CANCELLED = 'signal_cancel'

# copied from https://trac.ffmpeg.org/wiki/AudioChannelManipulation

CHANNEL_LAYOUTS = {
    'stereo': ['FL', 'FR'],
    '2.1': ['FL', 'FR', 'LFE'],
    '3.0': ['FL', 'FR', 'FC'],
    '3.0(back)': ['FL', 'FR', 'BC'],
    '4.0': ['FL', 'FR', 'FC', 'BC'],
    'quad': ['FL', 'FR', 'BL', 'BR'],
    'quad(side)': ['FL', 'FR', 'SL', 'SR'],
    '3.1': ['FL', 'FR', 'FC', 'LFE'],
    '5.0': ['FL', 'FR', 'FC', 'BL', 'BR'],
    '5.0(side)': ['FL', 'FR', 'FC', 'SL', 'SR'],
    '4.1': ['FL', 'FR', 'FC', 'LFE', 'BC'],
    '5.1': ['FL', 'FR', 'FC', 'LFE', 'BL', 'BR'],
    '5.1(side)': ['FL', 'FR', 'FC', 'LFE', 'SL', 'SR'],
    '6.0': ['FL', 'FR', 'FC', 'BC', 'SL', 'SR'],
    '6.0(front)': ['FL', 'FR', 'FLC', 'FRC', 'SL', 'SR'],
    'hexagonal': ['FL', 'FR', 'FC', 'BL', 'BR', 'BC'],
    '6.1': ['FL', 'FR', 'FC', 'LFE', 'BC', 'SL', 'SR'],
    '6.1(back)': ['FL', 'FR', 'FC', 'LFE', 'BL', 'BR', 'BC'],
    '6.1(front)': ['FL', 'FR', 'LFE', 'FLC', 'FRC', 'SL', 'SR'],
    '7.0': ['FL', 'FR', 'FC', 'BL', 'BR', 'SL', 'SR'],
    '7.0(front)': ['FL', 'FR', 'FC', 'FLC', 'FRC', 'SL', 'SR'],
    '7.1': ['FL', 'FR', 'FC', 'LFE', 'BL', 'BR', 'SL', 'SR'],
    '7.1(wide)': ['FL', 'FR', 'FC', 'LFE', 'BL', 'BR', 'FLC', 'FRC'],
    '7.1(wide-side)': ['FL', 'FR', 'FC', 'LFE', 'FLC', 'FRC', 'SL', 'SR'],
    'octagonal': ['FL', 'FR', 'FC', 'BL', 'BR', 'BC', 'SL', 'SR'],
    'hexadecagonal': ['FL', 'FR', 'FC', 'BL', 'BR', 'BC', 'SL', 'SR', 'TFL', 'TFC', 'TFR', 'TBL', 'TBC', 'TBR', 'WL',
                      'WR'],
    'downmix': ['DL', 'DR']
}

# ffprobe reads 5 s / 5 MB of an input by default. On some UHD discs the audio's first frames come later than that, and
# every audio stream is reported with no channel count; a probe that finds that is run again over this much
LONG_PROBE_OPTIONS = {'analyzeduration': '100M', 'probesize': '200M'}

UNKNOWN_CHANNEL_LAYOUTS = {
    2: CHANNEL_LAYOUTS['stereo'],
    3: CHANNEL_LAYOUTS['2.1'],
    4: CHANNEL_LAYOUTS['3.1'],
    5: CHANNEL_LAYOUTS['4.1'],
    6: CHANNEL_LAYOUTS['5.1(side)'],
    8: CHANNEL_LAYOUTS['7.1']
}


def format_biquad(f):
    return f.format_biquads(False, separator=':')


def layout_channels(channel_layout_name):
    '''
    The channels a layout names, in order: a known layout's, or those spelt out by ffmpeg's description of a custom
    one, "4 channels (FL+FR+LFE+BC)" (or "FL+FR+LFE+BC"). None if the name lists none.
    '''
    if channel_layout_name in CHANNEL_LAYOUTS:
        return CHANNEL_LAYOUTS[channel_layout_name]
    if not channel_layout_name:
        return None
    listed = channel_layout_name
    if '(' in listed and listed.endswith(')'):
        listed = listed[listed.index('(') + 1:-1]
    names = listed.split('+')
    return names if len(names) > 1 and all(name and name.isalnum() and name.isupper() for name in names) else None


def get_channel_name(text, channel, channel_count, channel_layout_name='unknown'):
    '''
    Appends a named channel to the given name.
    :param text: the prefix.
    :param channel: the channel idx (0 based)
    :param channel_count: the channel count.
    :param channel_layout_name: the channel layout.
    :return: the named channel.
    '''
    if channel_count == 1:
        return text
    else:
        prefix = f"{text}_" if text is not None else ''
        if channel_layout_name == 'unknown' and channel_count in UNKNOWN_CHANNEL_LAYOUTS:
            return f"{prefix}{UNKNOWN_CHANNEL_LAYOUTS[channel_count][channel]}"
        elif channel_layout_name in CHANNEL_LAYOUTS:
            return f"{prefix}{CHANNEL_LAYOUTS[channel_layout_name][channel]}"
        elif (listed := layout_channels(channel_layout_name)) is not None and len(listed) == channel_count:
            return f"{prefix}{listed[channel]}"
        else:
            return f"{prefix}c{channel + 1}"


def get_next_port():
    '''
    A UDP port on 127.0.0.1 that nothing is bound to now, for ffmpeg's progress reports. The operating system picks it, so two
    processes on one machine (two app windows, the app and the pipeline service, parallel test workers) never both pick the same
    one, as they did counting up from a fixed start.
    '''
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def find_missing_ffmpeg_tools():
    '''
    Checks whether the ffmpeg and ffprobe executables are reachable on the PATH.
    :return: the names of any tools that could not be found (empty if both are available).
    '''
    exe = '.exe' if platform.system() == 'Windows' else ''
    return [t for t in ['ffmpeg', 'ffprobe'] if shutil.which(f"{t}{exe}") is None]


@functools.lru_cache(maxsize=None)
def ffmpeg_resampler() -> str:
    '''
    The aresample engine to decimate with: soxr where this ffmpeg was built with libsoxr (Debian's and Ubuntu's are), otherwise
    swr, ffmpeg's own -- Homebrew's and gyan.dev's Windows builds have no soxr, and asking for it failed every extraction there
    ("Requested resampling engine is unavailable").
    '''
    exe = '.exe' if platform.system() == 'Windows' else ''
    try:
        version = subprocess.run([f"ffmpeg{exe}", '-hide_banner', '-version'], capture_output=True, text=True,
                                 timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return 'soxr'   # no usable ffmpeg: the extraction reports that itself
    if '--enable-libsoxr' in version:
        return 'soxr'
    logger.warning('This ffmpeg has no libsoxr: decimating with its own resampler (swr) instead')
    return 'swr'


def describe_missing_binary(e: FileNotFoundError):
    '''
    Formats a FileNotFoundError raised while trying to invoke ffmpeg/ffprobe into a clear, actionable message.
    :param e: the underlying error.
    :return: a user friendly message.
    '''
    binary = e.filename if e.filename else 'ffmpeg/ffprobe'
    return (f"Unable to find {binary}. Install ffmpeg (which includes ffprobe) and set the install location "
            f"via Preferences > Binaries.")


class Executor:
    '''
    Deals with calculating an ffmpeg command for extracting audio from some input file.
    '''

    def __init__(self, file, target_dir, mono_mix=True, decimate_audio=True, audio_format=COMPRESS_FORMAT_NATIVE,
                 audio_bitrate=1500, include_original=False, include_subtitles=False, bass_manage=False,
                 signal_model=None, decimate_fs=1000, bm_fs=80, display_name=None, duration_override_s=None,
                 input_options=None, parallel_extraction=False, parallel_workers=WORKERS, parallel_chunks=CHUNKS):
        '''
        :param display_name: overrides the stem used to derive the default output filename. Required when file
        is not a plain filesystem path (e.g. a ffmpeg `concat:a|b` spec resolved from a BD disc rip) since
        Path(file).resolve().stem would otherwise be meaningless or raise on such inputs.
        :param duration_override_s: overrides the probed format duration. ffprobe reports only the first
        segment's duration for a `concat:` input, which is wrong once real extraction reads through every
        segment, so callers that resolve a multi-clip BD title must supply the true duration here.
        :param input_options: ffmpeg options that go before `-i` for the probe and every command, for an input a
        plain path cannot describe -- a DVD title is `{'f': 'dvdvideo', 'title': 3}` against the disc folder.
        '''
        self.file = file
        self.__input_options = dict(input_options or {})
        self.__parallel_extraction = parallel_extraction
        self.__parallel_workers = parallel_workers
        self.__parallel_chunks = parallel_chunks
        self.__target_dir = target_dir
        self.__display_name = display_name
        self.__duration_override_s = duration_override_s
        self.__probe = None
        self.__audio_stream_data = []
        self.__video_stream_data = []
        self.__channel_to_filter = {}
        self.__channel_count = 0
        self.__lfe_idx = 0
        self.__channel_layout_name = None
        self.__mono_mix = mono_mix
        self.__decimate_audio = decimate_audio
        self.__bass_manage = bass_manage
        self.__bm_fs = bm_fs
        self.__audio_format = audio_format
        self.__audio_bitrate = audio_bitrate
        self.__include_original_audio = include_original
        self.__original_audio_offset = 0.0
        self.__filtered_audio_offset = 0.0
        self.__include_subtitles = include_subtitles
        self.__mono_mix_spec = None
        self.__selected_audio_stream_idx = -1
        self.__selected_video_stream_idx = -1
        self.__output_file_name = None
        self.__output_file_name_overridden = False
        self.__ffmpeg_cmd = None
        self.__ffmpeg_cli = None
        self.__filter_complex_script_content = None
        self.__progress_handler = None
        self.__progress_port = get_next_port()
        self.__extractor = None
        self.__cancel = False
        self.__sample_rate = None
        self.__source_bit_rate_kbps = None
        self.__filter_complex_filter = None
        self.__is_remux = signal_model is not None
        self.__signal_model = signal_model
        self.__decimate_fs = int(decimate_fs)
        self.__start_time_ms = 0
        self.__end_time_ms = 0

    @property
    def filter_complex_script_content(self):
        return self.__filter_complex_script_content

    @property
    def start_time_ms(self):
        return self.__start_time_ms

    @start_time_ms.setter
    def start_time_ms(self, start_time_ms):
        self.__start_time_ms = start_time_ms
        self.__calculate_output()

    @property
    def end_time_ms(self):
        return self.__end_time_ms

    @end_time_ms.setter
    def end_time_ms(self, end_time_ms):
        self.__end_time_ms = end_time_ms
        self.__calculate_output()

    @property
    def channel_to_filter(self):
        return self.__channel_to_filter

    @property
    def target_dir(self):
        return self.__target_dir

    @target_dir.setter
    def target_dir(self, target_dir):
        self.__target_dir = target_dir
        self.__calculate_ffmpeg_cmd()

    @property
    def progress_handler(self):
        return self.__progress_handler

    @progress_handler.setter
    def progress_handler(self, progress_handler):
        '''
        Sets the progress handler, should be a callable which accepts 2 parameters (key, value)
        :param progress_handler: the handler.
        '''
        self.__progress_handler = progress_handler

    @property
    def probe(self):
        return self.__probe

    @property
    def audio_stream_data(self):
        return self.__audio_stream_data

    @property
    def video_stream_data(self):
        return self.__video_stream_data

    @property
    def channel_count(self):
        return self.__channel_count

    @property
    def lfe_idx(self):
        return self.__lfe_idx

    @property
    def channel_layout_name(self):
        return self.__channel_layout_name

    @property
    def duration_micros(self):
        '''The selected audio stream's duration in ffmpeg's ``out_time_ms`` units, or zero when it is unknown.'''
        if self.__probe is None or not (0 <= self.__selected_audio_stream_idx < len(self.__audio_stream_data)):
            return 0
        return int(get_duration(self.__probe, self.__audio_stream_data[self.__selected_audio_stream_idx])[1] or 0)

    @property
    def decimate_audio(self):
        return self.__decimate_audio

    @decimate_audio.setter
    def decimate_audio(self, decimate_audio):
        self.__decimate_audio = decimate_audio
        self.__calculate_output()

    @property
    def bass_manage(self):
        return self.__bass_manage

    @bass_manage.setter
    def bass_manage(self, bass_manage):
        self.__bass_manage = bass_manage
        self.__calculate_output()

    @property
    def audio_format(self):
        return self.__audio_format

    @audio_format.setter
    def audio_format(self, audio_format):
        self.__audio_format = audio_format
        self.__calculate_output()

    @property
    def source_bit_rate_kbps(self):
        ''' the bit rate, in kbps, reported by ffprobe for the currently selected audio stream (or None if unknown) '''
        return self.__source_bit_rate_kbps

    @property
    def audio_bitrate(self):
        return self.__audio_bitrate

    @audio_bitrate.setter
    def audio_bitrate(self, audio_bitrate):
        self.__audio_bitrate = audio_bitrate
        self.__calculate_output()

    @property
    def include_original_audio(self):
        return self.__include_original_audio

    @include_original_audio.setter
    def include_original_audio(self, include_original_audio):
        self.__include_original_audio = include_original_audio
        self.__calculate_output()

    @property
    def original_audio_offset(self):
        return self.__original_audio_offset

    @original_audio_offset.setter
    def original_audio_offset(self, original_audio_offset):
        self.__original_audio_offset = original_audio_offset
        self.__calculate_output()

    @property
    def filtered_audio_offset(self):
        return self.__filtered_audio_offset

    @filtered_audio_offset.setter
    def filtered_audio_offset(self, filtered_audio_offset):
        self.__filtered_audio_offset = filtered_audio_offset
        self.__calculate_output()

    @property
    def include_subtitles(self):
        return self.__include_subtitles

    @include_subtitles.setter
    def include_subtitles(self, include_subtitles):
        self.__include_subtitles = include_subtitles
        self.__calculate_output()

    @property
    def mono_mix(self):
        return self.__mono_mix

    @mono_mix.setter
    def mono_mix(self, mono_mix):
        self.__mono_mix = mono_mix
        self.__calculate_output()

    @property
    def mono_mix_spec(self):
        return self.__mono_mix_spec

    @property
    def selected_stream_idx(self):
        return self.__selected_audio_stream_idx

    @property
    def output_file_name(self):
        return self.__output_file_name

    @output_file_name.setter
    def output_file_name(self, output_file_name):
        self.__output_file_name = output_file_name
        self.__output_file_name_overridden = True
        self.__calculate_ffmpeg_cmd()

    @property
    def ffmpeg_cli(self):
        return self.__ffmpeg_cli

    @property
    def ffmpeg_cmd(self):
        '''
        The built command, ready to run -- either an ffmpeg-python output
        stream (the extract path) or a raw arg list (the remux path, run via
        subprocess.Popen). None until the extractor is configured enough to
        calculate one. Prefer run_sync() unless the caller specifically needs
        to inspect or hand off the command itself.
        '''
        return self.__ffmpeg_cmd

    def map_filter_to_channel(self, channel_idx, signal):
        ''' updates the mapping of the given signal to the specified channel idx '''
        self.__channel_to_filter[channel_idx] = signal
        self.__calculate_ffmpeg_cmd()

    def probe_file(self):
        '''
        Calls ffprobe.
        '''
        logger.info(f"Probing {self.file}")
        start = time.time()
        self.__probe = self.__run_probe()
        if self.__duration_override_s is not None:
            self.__probe.setdefault('format', {})['duration'] = str(self.__duration_override_s)
        streams = self.__probe.get('streams', [])
        if any(s.get('codec_type') == 'audio' and not s.get('channels') for s in streams) and \
                not all(key in self.__input_options for key in LONG_PROBE_OPTIONS):
            # kept for the extraction too: ffmpeg opens the input with the same window, and needs the same answer
            logger.info(f"ffprobe found an audio stream with no channel count in {self.file}; probing it for longer")
            self.__input_options = {**LONG_PROBE_OPTIONS, **self.__input_options}
            return self.probe_file()
        # a stream ffprobe cannot identify (a disc's data stream) can come with no codec_type at all
        self.__audio_stream_data = [s for s in streams if s.get('codec_type') == 'audio']
        self.__video_stream_data = [s for s in streams if s.get('codec_type') == 'video']
        end = time.time()
        logger.info(f"Probed {self.file} in {round(end - start, 3)}s")

    def __run_probe(self):
        probe_args = ['ffprobe', '-show_format', '-show_streams', '-of', 'json']
        for key in sorted(self.__input_options):
            value = self.__input_options[key]
            values = value if isinstance(value, (list, tuple)) else [value]
            for option_value in values:
                probe_args.extend((f'-{key}', str(option_value)))
        probe_args.append(str(self.file))
        emit_execution_event('command_started', message='ffprobe', command=probe_args)
        try:
            probe = ffmpeg.probe(self.file, **self.__input_options)
        except FileNotFoundError as e:
            emit_execution_event('command_finished', message='ffprobe could not start', command=probe_args,
                                 stderr=str(e))
            logger.error(f"Unable to probe {self.file}, {e.filename} not found")
            raise FileNotFoundError(describe_missing_binary(e)) from e
        except ffmpeg.Error as e:
            emit_execution_event('command_finished', message='ffprobe failed', command=probe_args,
                                 stdout=(e.stdout or b'').decode('utf-8', errors='replace'),
                                 stderr=(e.stderr or b'').decode('utf-8', errors='replace'))
            if self.__input_options.get('f') == 'dvdvideo' and b'Unknown input format' in (e.stderr or b''):
                raise ValueError('This ffmpeg cannot read DVDs: it was built without the dvdvideo demuxer '
                                 '(libdvdread/libdvdnav). Install an ffmpeg build that includes it.') from e
            clip = first_clip(str(self.file))
            if is_aacs_encrypted(clip):
                raise ValueError(f"{clip} is AACS-encrypted (a disc backup that was copied, not decrypted), so ffmpeg "
                                 f"cannot read it: decrypt the rip first") from e
            raise
        emit_execution_event('command_finished', message='ffprobe completed', command=probe_args,
                             stdout=json.dumps(probe, ensure_ascii=False), exit_code=0)
        return probe

    def has_audio(self):
        '''
        :return: True if we have one or more audio streams in the file.
        '''
        return len(self.__audio_stream_data) > 0

    def has_video(self):
        '''
        :return: True if we have one or more video streams in the file.
        '''
        return len(self.__video_stream_data) > 0

    def override(self, channel_layout, channel_count, lfe_idx):
        '''
        Overrides the channel layout, count and lfe position. Overrides do not survive an update_spec call.
        :param channel_layout: the specified channel layout.
        :param channel_count: the channel count.
        :param lfe_idx: the lfe channel index.
        '''
        self.__channel_layout_name = channel_layout
        if lfe_idx > 0:
            self.__mono_mix_spec = self.__get_lfe_mono_mix(channel_count, lfe_idx - 1)
        else:
            self.__mono_mix_spec = self.__get_no_lfe_mono_mix(channel_count)
        self.__calculate_output()

    def update_spec(self, audio_stream_idx, video_stream_idx, mono_mix):
        '''
        Creates a new ffmpeg command for the specified channel layout.
        :param audio_stream_idx: the stream idx we want to extract.
        :param video_stream_idx: the video idx we want to extract, if -1 no video is extracted.
        :param mono_mix: whether to mix to mono
        '''
        recalc_signal_mapping = self.__selected_audio_stream_idx != audio_stream_idx and self.__is_remux is True
        self.__selected_audio_stream_idx = audio_stream_idx
        self.__selected_video_stream_idx = video_stream_idx
        selected_audio_stream = self.__audio_stream_data[audio_stream_idx]
        self.__mono_mix = mono_mix
        self.__sample_rate = selected_audio_stream['sample_rate'] if 'sample_rate' in selected_audio_stream else 48000
        raw_bit_rate = selected_audio_stream.get('bit_rate')
        self.__source_bit_rate_kbps = int(round(int(raw_bit_rate) / 1000)) if raw_bit_rate else None
        channel_layout = None
        channel_layout_name = None
        mono_mix = None
        channel_count = 0
        lfe_idx = 0
        if 'channel_layout' in selected_audio_stream:
            channel_layout = selected_audio_stream['channel_layout']
        else:
            channel_count = self.__probed_channel_count(selected_audio_stream, audio_stream_idx)
            if channel_count == 1:
                channel_layout = 'mono'
            elif channel_count == 2:
                channel_layout = 'stereo'
            elif channel_count == 3:
                channel_layout = '2.1'
            elif channel_count == 4:
                channel_layout = '3.1'
            elif channel_count == 5:
                channel_layout = '4.1'
            elif channel_count == 6:
                channel_layout = '5.1'
            elif channel_count == 8:
                channel_layout = '7.1'
            else:
                channel_layout_name = f"{channel_count} channels"
                mono_mix = self.__get_no_lfe_mono_mix(channel_count)
        if channel_layout is not None:
            if channel_layout == 'mono':
                # a bare channel expression, like every other spec here -- it is spliced in after "c0=", so a
                # full 'pan=mono|c0=c0' produced an invalid filter and failed every mono-source extraction
                mono_mix = 'c0'
                channel_count = 1
            elif channel_layout == 'stereo':
                mono_mix = self.__get_no_lfe_mono_mix(2)
                channel_count = 2
            elif channel_layout.startswith('3.0'):
                mono_mix = self.__get_no_lfe_mono_mix(3)
                channel_count = 3
            elif channel_layout == '4.0':
                mono_mix = self.__get_no_lfe_mono_mix(4)
                channel_count = 4
            elif channel_layout.startswith('quad'):
                mono_mix = self.__get_no_lfe_mono_mix(4)
                channel_count = 4
            elif channel_layout.startswith('5.0'):
                mono_mix = self.__get_no_lfe_mono_mix(5)
                channel_count = 5
            elif channel_layout.startswith('6.0'):
                mono_mix = self.__get_no_lfe_mono_mix(6)
                channel_count = 6
            elif channel_layout == 'hexagonal':
                mono_mix = self.__get_no_lfe_mono_mix(6)
                channel_count = 6
            elif channel_layout.startswith('7.0'):
                mono_mix = self.__get_no_lfe_mono_mix(7)
                channel_count = 7
            elif channel_layout == 'octagonal':
                mono_mix = self.__get_no_lfe_mono_mix(8)
                channel_count = 8
            elif channel_layout == 'downmix':
                mono_mix = self.__get_no_lfe_mono_mix(2)
                channel_count = 2
            elif channel_layout == '2.1':
                mono_mix = self.__get_lfe_mono_mix(3, 2)
                channel_count = 3
                lfe_idx = 3
            elif channel_layout == '3.1':
                mono_mix = self.__get_lfe_mono_mix(4, 3)
                channel_count = 4
                lfe_idx = 4
            elif channel_layout == '4.1':
                mono_mix = self.__get_lfe_mono_mix(5, 3)
                channel_count = 5
                lfe_idx = 4
            elif channel_layout.startswith('5.1'):
                mono_mix = self.__get_lfe_mono_mix(6, 3)
                channel_count = 6
                lfe_idx = 4
            elif channel_layout == '6.1':
                mono_mix = self.__get_lfe_mono_mix(7, 3)
                channel_count = 7
                lfe_idx = 4
            elif channel_layout == '6.1(front)':
                mono_mix = self.__get_lfe_mono_mix(7, 2)
                channel_count = 7
                lfe_idx = 4
            elif channel_layout.startswith('7.1'):
                mono_mix = self.__get_lfe_mono_mix(8, 3)
                channel_count = 8
                lfe_idx = 4
            elif channel_layout == 'hexadecagonal':
                mono_mix = self.__get_no_lfe_mono_mix(16)
                channel_count = 16
            elif (listed := layout_channels(channel_layout)) is not None:
                # a layout this list does not name, which ffprobe describes by its channels: "4 channels (FL+FR+LFE+BC)"
                channel_count = len(listed)
                if 'LFE' in listed:
                    mono_mix = self.__get_lfe_mono_mix(channel_count, listed.index('LFE'))
                    lfe_idx = listed.index('LFE') + 1
                else:
                    mono_mix = self.__get_no_lfe_mono_mix(channel_count)
            if mono_mix is None:
                # a layout that names no channels: mix what the stream says it has, equally, as with no layout at all
                channel_count = self.__probed_channel_count(selected_audio_stream, audio_stream_idx)
                mono_mix = self.__get_no_lfe_mono_mix(channel_count)
            channel_layout_name = channel_layout
        else:
            if channel_layout_name is None:
                channel_layout_name = 'unknown'
        self.__channel_count = channel_count
        self.__lfe_idx = lfe_idx
        self.__channel_layout_name = channel_layout_name
        self.__mono_mix_spec = mono_mix
        if recalc_signal_mapping:
            self.__channel_to_filter = {}
            for channel_idx in range(0, self.channel_count):
                c_name = get_channel_name(None, channel_idx, self.channel_count, self.channel_layout_name)
                sig = next((x for x in self.__signal_model if x.name.endswith(f"_{c_name}")), None)
                self.__channel_to_filter[channel_idx] = sig
        self.__calculate_output()

    def __calculate_output(self):
        '''
        Translates the current configuration into the output commands.
        '''
        start = time.time()
        self.__calculate_output_file_name()
        self.__calculate_ffmpeg_cmd()
        end = time.time()
        logger.debug(f"Recalculated output in {round(end - start, 3)}s")

    def __calculate_output_file_name(self):
        '''
        Creates a new output file name based on the currently selected stream
        '''
        if self.__output_file_name_overridden is False:
            stream_idx = str(self.__selected_audio_stream_idx + 1)
            channel_layout = self.__channel_layout_name
            stem = self.__display_name if self.__display_name else Path(self.file).resolve().stem
            output_file_name = f"{stem}_s{stream_idx}_{channel_layout}"
            if self.__mono_mix is True:
                output_file_name += '_to_mono'
            self.__output_file_name = output_file_name

    def __write_filter_complex(self):
        filts = []
        ch_outs = []
        bm_ch_ins = []
        audio_input = f"[a:{self.selected_stream_idx}]"
        for channel_idx in range(0, self.channel_count):
            c_name = get_channel_name(None, channel_idx, self.channel_count, self.channel_layout_name)
            sig = self.__channel_to_filter[channel_idx]
            filt = self.__convert_to_ffmpeg_filter_complex(audio_input, c_name, channel_idx, sig)
            if channel_idx == (self.lfe_idx-1) and self.bass_manage is True and not self.mono_mix:
                output_name = f"{c_name}BMin"
                bm_ch_ins.append(f"[{output_name}]")
            else:
                output_name = f"{c_name}out"
            filt += f":channel_layouts=mono[{output_name}]"
            filts.append(filt)
            ch_outs.append(f"[{c_name}out]")

        if self.bass_manage is True and not self.mono_mix:
            # create low passed copies of all main channels
            # amix the low pass copies with the lfe channel into a new sw channel
            for channel_idx in range(0, self.channel_count):
                if channel_idx != (self.lfe_idx-1):
                    c_name = get_channel_name(None, channel_idx, self.channel_count, self.channel_layout_name)
                    sig = self.__channel_to_filter[channel_idx]
                    filt = self.__convert_to_ffmpeg_filter_complex(audio_input, c_name, channel_idx, sig,
                                                                   low_pass_main_bm=True)
                    filt += f":channel_layouts=mono[{c_name}BMin]"
                    filts.append(filt)
                    bm_ch_ins.append(f"[{c_name}BMin]")

        if self.mono_mix:
            # merge the filtered mono streams down into a single mono mix at the usual sample rate
            merge_filt = "".join(ch_outs)
            merge_filt += f"amerge=inputs={len(ch_outs)},pan=mono|c0={self.__mono_mix_spec}"
        else:
            merge_filt = ""
            if bm_ch_ins:
                # merge the bm in channels to produce the SW channel
                merge_filt = "".join(bm_ch_ins)
                merge_filt += f"amerge=inputs={len(bm_ch_ins)},pan=1c|c0="
                for idx, ch in enumerate(bm_ch_ins):
                    attenuate = 10 ** ((-10.0 if idx == 0 else -15.0) / 20.0)
                    if idx > 0:
                        merge_filt += '+'
                    merge_filt += f"{attenuate}*c{idx}"
                merge_filt += '[LFEout];'

            # merge the filtered mono streams back into a single multichannel stream
            # [Lout][Rin]amerge=inputs=2,pan=stereo|c0=c0|c1=c1[Wout]
            merge_filt += "".join(ch_outs)
            merge_filt += f"amerge=inputs={len(ch_outs)},pan={len(ch_outs)}c"
            merge_filt += ''.join([f"|c{idx}=c{idx}" for idx, x in enumerate(ch_outs)])

        if self.decimate_audio is True:
            merge_filt += f"[m0];[m0]aresample={self.__decimate_fs}:resampler={ffmpeg_resampler()}[s0]"
        else:
            merge_filt += '[s0]'

        new_filt = f"{';'.join(filts)};{merge_filt}"

        if self.include_original_audio and not math.isclose(self.original_audio_offset, 0.0):
            new_filt += f";{audio_input}volume=volume={self.original_audio_offset:+g}dB[s1]"

        if self.__filter_complex_script_content is None or self.__filter_complex_script_content != new_filt:
            self.__filter_complex_script_content = new_filt

            if self.__filter_complex_filter is not None:
                os.remove(self.__filter_complex_filter.name)
            self.__filter_complex_filter = tempfile.NamedTemporaryFile(delete=False, suffix='.filt', mode='w')

            print(self.__filter_complex_script_content, file=self.__filter_complex_filter)
            self.__filter_complex_filter.close()
        return self.__filter_complex_filter.name.replace('\\', '/')

    def __convert_to_ffmpeg_filter_complex(self, audio_input, c_name, channel_idx, sig, low_pass_main_bm=False):
        '''
        Formats a channel to a ffmpeg filter chain.
        :param audio_input:the ffmpeg input channel that contains the audio track.
        :param c_name: the channel name we're processing (FL, FR etc)
        :param channel_idx: the channel idx, 0 based.
        :param sig: the signal containing the filter.
        :return: a formatted filter string.
        '''
        f_idx = 0
        # extract a single channel, convert it to dbl sample format
        # pipe it through each biquad in the matching signal
        # convert back to 32bit into the original fs and place in a named mono stream
        #   [0:a]pan=1c|c0=c<channel_num>[<c_name>];[L]aformat=sample_fmts=dbl[Lin];[Lin]biquad=b0=1.00080054343984:b1=-1.99150225042309:b2=0.990752403334702:a0=1.0:a1=-1.99150965346467:a2=0.991545543732965[L1];[L1]biquad=b0=0.999200096917323:b1=-1.98991663875369:b2=0.990752403395918:a0=1.0:a1=-1.98990924163382:a2=0.989959897433105[L2];[L2]aformat=sample_fmts=s32:sample_rates=48000:channel_layouts=mono[Lout];
        if low_pass_main_bm:
            c_name = f"BM{c_name}"
        filt = f"{audio_input}pan=1c|c0=c{channel_idx}[{c_name}];"
        filt += f"[{c_name}]aformat=sample_fmts=dbl[{c_name}_{f_idx}];"
        if sig is not None:
            sig_filter = sig.active_filter.resample(int(self.__sample_rate), copy_listener=False)
            for f in sig_filter.filters:
                for bq in format_biquad(f):
                    filt += f"[{c_name}_{f_idx}]biquad={bq}[{c_name}_{f_idx + 1}];"
                    f_idx += 1

        # apply BM high or low pass filter after the filters are applied
        bmpf = None
        if low_pass_main_bm:
            bmpf = ComplexLowPass(FilterType.LINKWITZ_RILEY, 4, int(self.__sample_rate), self.__bm_fs)
        elif self.bass_manage is True and (self.lfe_idx-1) != channel_idx:
            bmpf = ComplexHighPass(FilterType.LINKWITZ_RILEY, 4, int(self.__sample_rate), self.__bm_fs)
        if bmpf:
            for bq in format_biquad(bmpf):
                filt += f"[{c_name}_{f_idx}]biquad={bq}[{c_name}_{f_idx + 1}];"
                f_idx += 1

        # add a passthrough filter if we have no other filters to add
        if f_idx == 0:
            filt += f"[{c_name}_{f_idx}]biquad={format_biquad(Passthrough())[0]}[{c_name}_{f_idx + 1}];"
            f_idx += 1

        # gain adjustment
        if not math.isclose(self.filtered_audio_offset, 0.0):
            filt += f"[{c_name}_{f_idx}]volume=volume={self.filtered_audio_offset:+g}dB[{c_name}_{f_idx + 1}];"
            f_idx += 1

        # enforce sample format
        filt += f"[{c_name}_{f_idx}]aformat=sample_fmts=s32:sample_rates={self.__sample_rate}"

        return filt

    def __calculate_ffmpeg_cmd(self):
        output_file = self.get_output_path()
        if self.__is_remux:
            self.__calculate_remux_cmd(output_file)
        else:
            self.__calculate_extract_command(output_file)

    def __calculate_input_kwargs(self):
        args = {'drc_scale': 0}
        if self.start_time_ms > 0:
            args['ss'] = round(self.start_time_ms / 1000, 3)
        if self.end_time_ms > 0:
            args['t'] = round((self.end_time_ms - self.start_time_ms) / 1000, 3)
        return args

    def __calculate_extract_command(self, output_file):
        ''' calculates the command required to extract the audio to the specified output file '''
        input_stream = ffmpeg.input(self.file, **{**self.__input_options, **self.__calculate_input_kwargs()})
        acodec = self.__get_acodec()
        if self.__mono_mix:
            self.__ffmpeg_cmd = self.__calculate_extract_mono_cmd(acodec, input_stream, output_file)
        else:
            self.__ffmpeg_cmd = self.__calculate_extract_multi_cmd(acodec, input_stream, output_file)
        if self.progress_handler is not None:
            self.__ffmpeg_cmd = self.__ffmpeg_cmd.global_args('-progress',
                                                              f"udp://127.0.0.1:{self.__progress_port}")
        command_args = self.__ffmpeg_cmd.compile(overwrite_output=True)
        self.__ffmpeg_cli = ' '.join(
            [s if s == 'ffmpeg' or s.startswith('-') else f"\"{s}\"" for s in command_args])

    def __get_acodec(self):
        if self.audio_format == COMPRESS_FORMAT_NATIVE:
            return 'pcm_s24le'
        elif self.audio_format == COMPRESS_FORMAT_FLAC:
            return 'flac'
        elif self.audio_format == COMPRESS_FORMAT_EAC3:
            return 'eac3'
        elif self.audio_format == COMPRESS_FORMAT_AC3:
            return 'ac3'
        else:
            raise ValueError(f"Unknown audio format {self.audio_format}")

    def __get_audio_ext(self):
        if self.audio_format == COMPRESS_FORMAT_NATIVE:
            return 'wav'
        elif self.audio_format == COMPRESS_FORMAT_FLAC:
            return 'flac'
        elif self.audio_format == COMPRESS_FORMAT_EAC3 or self.audio_format == COMPRESS_FORMAT_AC3:
            return 'mkv'
        else:
            raise ValueError(f"Unknown audio format {self.audio_format}")

    def __calculate_extract_multi_cmd(self, acodec, input_stream, output_file):
        ''' Calculates an ffmpeg-python cmd for extracting multichannel audio from an input stream. '''
        audio_filter = input_stream[f"a:{self.__selected_audio_stream_idx}"]
        if self.decimate_audio is True:
            audio_filter = audio_filter.filter('aresample', str(self.__decimate_fs), resampler=ffmpeg_resampler())
        if self.__selected_video_stream_idx != -1:
            return ffmpeg.output(input_stream[f"v:{self.__selected_video_stream_idx}"], audio_filter, output_file,
                                 acodec=acodec, vcodec='copy')
        else:
            return audio_filter.output(output_file, acodec=acodec)

    def __calculate_extract_mono_cmd(self, acodec, input_stream, output_file):
        ''' Calculates an ffmpeg-python cmd for extracting mono (bass managed) audio from an input stream. '''
        if self.__selected_video_stream_idx != -1:
            audio_filter = input_stream[f"a:{self.__selected_audio_stream_idx}"].filter('pan', **{'mono|c0': self.__mono_mix_spec})
            if self.decimate_audio is True:
                audio_filter = audio_filter.filter('aresample', str(self.__decimate_fs), resampler=ffmpeg_resampler())
            return ffmpeg.output(input_stream[f"v:{self.__selected_video_stream_idx}"], audio_filter, output_file,
                                 acodec=acodec, vcodec='copy')
        else:
            mix = input_stream[f"a:{self.__selected_audio_stream_idx}"].filter('pan', **{'mono|c0': self.__mono_mix_spec})
            if self.decimate_audio is True:
                mix = mix.filter('aresample', str(self.__decimate_fs), resampler=ffmpeg_resampler())
            return mix.output(output_file, acodec=acodec)

    def __calculate_remux_cmd(self, output_file):
        ''' calculates the command filter the audio and remux it back into the output file '''
        filename = self.file.replace('\\', '/')
        # TODO only write the filter file when it actually changes
        exe = ".exe" if platform.system() == 'Windows' else ""
        self.__ffmpeg_cmd = [f"ffmpeg{exe}"]
        for key, value in {**self.__input_options, **self.__calculate_input_kwargs()}.items():
            self.__ffmpeg_cmd += [f"-{key}", str(value)]
        self.__ffmpeg_cmd += [
            '-i', filename,
            '-/filter_complex', self.__write_filter_complex()
        ]
        if self.__selected_video_stream_idx != -1:
            self.__ffmpeg_cmd += ['-map', f"0:v:{self.__selected_video_stream_idx}" , '-c:v', 'copy']
        if self.include_subtitles:
            self.__ffmpeg_cmd += ['-map', '0:s?', '-c:s', 'copy']
        acodec = self.__get_acodec()
        if self.include_original_audio:
            if math.isclose(self.original_audio_offset, 0.0):
                self.__ffmpeg_cmd += [
                    '-map',
                    f"0:a:{self.__selected_audio_stream_idx}",
                    f"-c:a:{self.__selected_audio_stream_idx}",
                    'copy'
                ]
            else:
                self.__ffmpeg_cmd += ['-map', '[s1]']
        self.__ffmpeg_cmd += ['-map', '[s0]', '-acodec',  acodec]
        if self.audio_format == COMPRESS_FORMAT_EAC3 or self.audio_format == COMPRESS_FORMAT_AC3:
            self.__ffmpeg_cmd += ['-ab', f"{self.audio_bitrate}k"]
        self.__ffmpeg_cmd += [output_file]
        if self.progress_handler is not None:
            self.__ffmpeg_cmd += ['-progress', f"udp://127.0.0.1:{self.__progress_port}"]
        self.__ffmpeg_cmd += ['-y']
        self.__ffmpeg_cli = ' '.join(self.__ffmpeg_cmd)

    def get_output_path(self):
        '''
        :return: the path to the output file.
        '''
        if len(self.__target_dir) > 0:
            output_file = os.path.join(self.__target_dir, self.__output_file_name)
        else:
            output_file = self.__output_file_name
        if self.__selected_video_stream_idx != -1:
            return f"{output_file}{os.path.splitext(self.file)[1]}"
        else:
            return f"{output_file}.{self.__get_audio_ext()}"

    def __get_lfe_mono_mix(self, channels, lfe_idx):
        '''
        Gets a pan filter spec that will mix to mono while respecting bass management requirements.
        :param channels: the no of channels.
        :param lfe_idx: the channel index for the LFE channel.
        :return: the spec.
        '''
        chan_gain = {lfe_idx: LFE}
        gains = '+'.join([f"{chan_gain.get(a, MAIN)}*c{a}" for a in range(0, channels)])
        return gains

    @staticmethod
    def __probed_channel_count(stream, audio_stream_idx):
        ''' The stream's channel count; a stream ffprobe could not count cannot be mixed or split, so is refused. '''
        channel_count = stream.get('channels') or 0
        if channel_count <= 0:
            raise ValueError(f"ffprobe found no channel count for audio stream {audio_stream_idx}, even reading the "
                             f"first {LONG_PROBE_OPTIONS['probesize']}B of the input, so it cannot be extracted")
        return channel_count

    def __get_no_lfe_mono_mix(self, channels):
        '''
        Gets a pan filter spec that will mix to mono giving equal weight to each channel.
        :param channels: the no of channels.
        :return: the spec.
        '''
        ratio = 1 / channels
        gains = '+'.join([f"{ratio}*c{a}" for a in range(0, channels)])
        return gains

    def execute(self):
        '''
        Executes the command.
        '''
        if self.__ffmpeg_cmd is not None:
            # the GUI's path: Qt is imported here, not at the top, so the headless pipeline (run_sync) never needs it
            from qtpy.QtCore import QThreadPool
            from model.ffmpeg_qt import AudioExtractor
            self.__extractor = AudioExtractor(self, port=self.__progress_port, cancel=self.__cancel,
                                              progress_handler=self.progress_handler)
            QThreadPool.globalInstance().start(self.__extractor)

    def __parallel_duration(self):
        if (not 2 <= self.__parallel_workers <= MAX_EXTRACTION_WORKERS
                or not self.__parallel_workers <= self.__parallel_chunks <= MAX_EXTRACTION_CHUNKS
                or self.__is_remux or self.__input_options or self.__duration_override_s is not None
                or not (0 <= self.__selected_audio_stream_idx < len(self.__audio_stream_data))
                or self.__selected_video_stream_idx != -1 or self.start_time_ms or self.end_time_ms
                or not self.mono_mix or not self.decimate_audio or self.__decimate_fs != 1000
                or self.audio_format != COMPRESS_FORMAT_NATIVE):
            return None
        stream = self.__audio_stream_data[self.__selected_audio_stream_idx]
        codec = stream.get('codec_name')
        if (codec not in ('truehd', 'dts')
                or (codec == 'dts' and not str(stream.get('profile')).startswith('DTS-HD MA'))
                or stream.get('sample_fmt') not in ('s16', 's16p', 's32', 's32p')
                or str(stream.get('sample_rate')) != '48000'
                or stream.get('channel_layout') not in ('5.1', '5.1(side)', '7.1')):
            return None
        source = Path(self.file)
        if source.suffix.lower() not in ('.mkv', '.mka') or not source.is_file():
            return None
        try:
            start = float(stream['start_time'])
            duration = stream.get('duration')
            if duration is not None:
                seconds = float(duration)
            else:
                hours, minutes, seconds = stream.get('tags', {})['DURATION'].split(':')
                seconds = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        except (KeyError, TypeError, ValueError):
            return None
        if not (0 <= start <= 0.002 and math.isfinite(seconds)
                and self.__parallel_chunks * MIN_CHUNK_SECONDS <= seconds
                and seconds * 48000 * 4 < 0xffffffff - 64 and ffmpeg_resampler() == 'soxr'):
            return None
        return seconds

    def run_sync(self, start_progress_bridge=True, parallel_progress=None):
        '''
        Runs the built command synchronously, on the calling thread, with no
        Qt involved -- no QRunnable, no QThreadPool, no progress signal. For
        headless/API callers; execute() uses the same dispatcher via QThreadPool.
        :return: (stdout, stderr) bytes from the ffmpeg process.
        :raises: ffmpeg.Error, or FileNotFoundError if the binary is missing.
        '''
        if self.__ffmpeg_cmd is None:
            raise ValueError("No command to run -- extractor is not configured yet")
        bridge = FfmpegProgressBridge(self.progress_handler, port=self.__progress_port, auto=True) \
            if start_progress_bridge and self.progress_handler is not None else None
        command = None
        try:
            serial_note = b''
            if self.__parallel_extraction:
                if self.__cancel:
                    raise ParallelExtractionCancelled()
                duration = self.__parallel_duration()
                serial_note = b'Using serial extraction: input or settings outside experimental scope.\n'
                if duration is not None:
                    emit_execution_event('parallel_extraction_started',
                                         message=f'{self.__parallel_workers} workers, {self.__parallel_chunks} fixed chunks')
                    try:
                        progress = parallel_progress if parallel_progress is not None else (
                            self.progress_handler if start_progress_bridge else None)
                        out, err = extract_parallel(self.file, self.get_output_path(), self.mono_mix_spec, duration,
                                                    lambda: self.__cancel, progress, workers=self.__parallel_workers,
                                                    chunks=self.__parallel_chunks,
                                                    audio_stream_index=self.__selected_audio_stream_idx)
                    except ParallelExtractionCancelled:
                        raise
                    except Exception as error:
                        if self.__cancel:
                            raise ParallelExtractionCancelled() from error
                        reason = f'Using serial extraction after parallel attempt: {error}'
                        logger.warning(reason, exc_info=True)
                        emit_execution_event('parallel_extraction_fallback', message=reason)
                        serial_note = (reason + '\n').encode('utf-8')
                    else:
                        emit_execution_event('parallel_extraction_finished', message='Parallel extraction completed',
                                             exit_code=0)
                        return out, err
            try:
                command = self.__ffmpeg_cmd if self.__is_remux else \
                    self.__ffmpeg_cmd.compile(overwrite_output=True)
            except Exception as error:
                emit_execution_event('command_preparation_failed',
                                     message=f'Could not prepare ffmpeg command: {type(error).__name__}: {error}')
                raise
            emit_execution_event('command_started', message='ffmpeg', command=command)
            if self.__is_remux:
                p = subprocess.Popen(self.__ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE)
                out, err = p.communicate()
                if p.poll():
                    raise ffmpeg.Error('ffmpeg', out, err)
                emit_execution_event('command_finished', message='ffmpeg completed', command=command,
                                     stdout=(out or b'').decode('utf-8', errors='replace'),
                                     stderr=(err or b'').decode('utf-8', errors='replace'), exit_code=0)
                return out, serial_note + (err or b'') if serial_note else err
            out, err = self.__ffmpeg_cmd.run(overwrite_output=True, quiet=True)
            emit_execution_event('command_finished', message='ffmpeg completed', command=command,
                                 stdout=(out or b'').decode('utf-8', errors='replace'),
                                 stderr=(err or b'').decode('utf-8', errors='replace'), exit_code=0)
            return out, serial_note + (err or b'') if serial_note else err
        except ffmpeg.Error as error:
            if command is None:
                raise
            stderr = (error.stderr or b'').decode('utf-8', errors='replace')
            # ffmpeg.Error says only "see stderr output for detail": a headless run has nowhere else to show why
            logger.error(f"ffmpeg failed: {' '.join(command)}\n{stderr}")
            emit_execution_event('command_finished', message='ffmpeg failed', command=command,
                                 stdout=(error.stdout or b'').decode('utf-8', errors='replace'), stderr=stderr)
            raise
        except OSError as error:
            if command is None:
                raise
            emit_execution_event('command_finished', message='ffmpeg could not start', command=command,
                                 stderr=str(error))
            raise
        finally:
            if bridge is not None:
                bridge.stop()

    def cancel(self):
        '''
        Attempts to cancel the extractor.
        '''
        self.__cancel = True
        if self.__extractor is not None:
            self.__extractor.cancel()

    def enable(self):
        '''
        Revokes a previously issued cancel.
        '''
        self.__cancel = False
        if self.__extractor is not None:
            self.__extractor.enable()


class ThreadedUDPServer(socketserver.ThreadingMixIn, socketserver.UDPServer):
    pass


class FfmpegProgressBridge:
    '''
    A socket server which bridges progress reports from ffmpeg to the given handler.
    '''

    def __init__(self, handler, host='127.0.0.1', port=8000, auto=False):
        self.__host = host
        self.__port = port
        self.__handler = handler
        self.__server = None
        if auto is True:
            self.start()

    def start(self):
        '''
        Starts the server and connects the handler to it.
        '''
        if self.__server is None:
            logger.info(f"Starting progress bridge on {self.__host}:{self.__port}")
            request_handler = self.__handler

            class SocketHandler(socketserver.BaseRequestHandler):
                '''
                a socket request handler which breaks the content into key-value pairs to pass to the handler.
                '''

                def handle(self):
                    data = self.request[0].strip()
                    decode = data.decode("utf-8")
                    for line in decode.splitlines():
                        parts = line.split('=')
                        key = parts[0] if len(parts) > 0 else None
                        value = parts[1] if len(parts) > 1 else None
                        request_handler(key, value)

            self.__server = socketserver.UDPServer((self.__host, self.__port), SocketHandler)

            def serve_forever():
                logger.info('Server loop running')
                self.__server.serve_forever(poll_interval=0.25)

            server_thread = threading.Thread(target=serve_forever)
            server_thread.daemon = True
            server_thread.start()
            # give the thread a bit of time to start before we kick off
            time.sleep(0.25)

    def __drain(self):
        '''
        Handles the reports already waiting on the socket: serve_forever stops without reading them, and ffmpeg's last one
        (the final out_time, progress=end) is sent as it exits, just before the caller stops the bridge.
        '''
        self.__server.timeout = 0
        while select.select([self.__server.socket], [], [], 0)[0]:
            self.__server.handle_request()

    def stop(self):
        '''
        Stops the server if it is running.
        '''
        if self.__server is not None:
            logger.info(f"Stopping progress bridge on {self.__host}:{self.__port}")
            self.__server.shutdown()
            self.__drain()
            self.__server.server_close()
            self.__server = None
            logger.info(f"Stopped progress bridge on {self.__host}:{self.__port}")


@filter_operator()
def join(*streams, **kwargs):
    '''
    implementation of the ffmpeg join filter for merging multiple input streams, e.g.

    i1 = ffmpeg.input(file)
    s1 = i1['1:0'].join(i1['1:1'], inputs=2, channel_layout='stereo', map='0.0-FL|1.0-FR')
    s1.output('d:/junk/test_join.wav', acodec='pcm_s24le').run()

    :param streams: the streams to join.
    :param kwargs: args to pass to join.
    :return: the resulting stream.
    '''
    return FilterNode(streams, join.__name__, kwargs=kwargs, max_inputs=None).stream()


@filter_operator()
def amerge(*streams, **kwargs):
    '''
    implementation of the ffmpeg amerge filter for merging multiple input streams, e.g.

    i1 = ffmpeg.input(file)
    s1 = i1['1:0'].amerge(i1['1:1'], inputs=6)
    s1.output('d:/junk/test_join.wav', acodec='pcm_s24le').run()

    :param streams: the streams to join.
    :param kwargs: args to pass to join.
    :return: the resulting stream.
    '''
    return FilterNode(streams, amerge.__name__, kwargs=kwargs, max_inputs=None).stream()


def parse_video_stream(probe, video_stream):
    '''
    Parses key details from the specified audio stream.
    :param probe: the probe data.
    :param video_stream: the stream data.
    :return: friendly description of the stream
    '''
    desc = f"{video_stream['index']}: {video_stream['codec_name']}"
    if 'height' in video_stream and 'width' in video_stream:
        desc += f" ({video_stream['width']}x{video_stream['height']})"
    return desc


def parse_audio_stream(probe, audio_stream):
    '''
    Parses key details from the specified audio stream.
    :param probe: the probe data.
    :param audio_stream: the stream data.
    :return: friendly description of the stream, duration_micros
    '''
    duration, duration_ms = get_duration(probe, audio_stream)
    if duration is None:
        duration = ''
    if 'codec_name' in audio_stream and audio_stream['codec_name'] == 'dts' and 'profile' in audio_stream:
        codec = audio_stream['profile']
    else:
        codec = audio_stream['codec_long_name']
    if 'tags' in audio_stream and 'language' in audio_stream['tags']:
        lang = f"{audio_stream['tags']['language']} - "
    else:
        lang = ''
    text = f"{audio_stream['index']}: {codec} - {lang}{audio_stream['sample_rate']}Hz"
    if 'channel_layout' in audio_stream:
        text += f" {audio_stream['channel_layout']} "
    elif 'channels' in audio_stream:
        text += f" {audio_stream['channels']} channels "
    text += f"{duration}"
    return text, duration_ms


def get_duration(probe, audio_stream):
    '''
    Looks for a duration field and formats it into hh:mm:ss.zzz format.
    :param probe: the probe data.
    :param audio_stream: the stream data.
    :return: the duration, if any.
    '''
    # default to an hour is a complete hack but I have no idea what turn up in that DURATION tag
    duration_micros = 60 * 60 * 1000
    duration = None
    duration_secs = None
    if 'format' in probe:
        if 'duration' in probe['format']:
            duration_secs = probe['format']['duration']
    if duration_secs is None:
        duration_secs = audio_stream.get('duration', None)
    if duration_secs is not None:
        duration = str(datetime.timedelta(seconds=float(duration_secs)))
        duration_micros = float(duration_secs) * 1000000
    else:
        tags = audio_stream.get('tags', None)
        if tags is not None:
            duration = tags.get('DURATION', None)
    if duration is not None:
        tmp = extract_duration_micros(duration)
        if tmp is not None:
            duration_micros = tmp
        duration = ' - ' + duration
    return duration, duration_micros


def extract_duration_micros(duration):
    '''
    Attempts to convert a duration string of unknown format into a millisecond value.
    :param duration: the duration str.
    :return: duration in millis if we could convert.
    '''
    duration_millis = None
    try:
        subsecond_pos = duration.rfind('.')
        duration_str = duration
        if subsecond_pos > 0:
            subsecond_len = len(duration) - subsecond_pos
            if subsecond_len > 6:
                duration_str = duration[:6 - subsecond_len]
            elif subsecond_len == -1:
                duration_str += '.000000'
            elif subsecond_len < 6:
                duration_str += ('0' * subsecond_len)
            x = datetime.datetime.strptime(duration_str, '%H:%M:%S.%f')
            duration_millis = datetime.timedelta(hours=x.hour, minutes=x.minute, seconds=x.second,
                                                 microseconds=x.microsecond).total_seconds() * 1000000
    except Exception as e:
        logger.exception(f"Unable to extract duration_millis from {duration}", e)
    return duration_millis

