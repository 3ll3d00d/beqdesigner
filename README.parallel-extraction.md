# Experimental parallel audio extraction

This PR adds an opt-in fast path to **Tools → Extract Audio**. In four comparisons on the test machine, eligible tracks extracted **2.76× to 4.18× faster** and produced bit-identical PCM at both 48 kHz and 1 kHz. Users can enable the feature in Preferences and use the automatically suggested worker and chunk counts. Serial extraction remains the default and handles unsupported inputs and failed parallel attempts.

## Try it in BEQDesigner

Build the executable from this checkout using the [app bundle instructions](readme.md#building-the-app-bundle), or launch the desktop app directly from the repository root in PowerShell. Use an FFmpeg build with SoXR support.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src/main/python'
uv run --locked python src/main/python/app.py
```

1. In **Preferences → Analysis**, set **Target Fs** to **1000 Hz**. In **Preferences → Extraction**, enable **Experimental parallel audio extraction**.
2. Check **Physical CPU cores** and use the suggested **Parallel workers** and **Total chunks**, or edit them before clicking **OK**. Changing the core count updates both suggestions.
3. Open an eligible file in **Extract Audio**, choose the audio track you want, select **No Video** and the **Native** audio format, enable **Mix to Mono?** and **Decimate Audio?**, and extract the full track.
4. Check the output panel for **Parallel extraction completed** and the worker and chunk counts. To check selection on a multi-audio MKV, choose an eligible TrueHD or DTS-HD MA track after the first audio track. With the option still enabled, select an E-AC-3 track in the same file or another local file and check that the panel reports serial extraction.

### How automatic core detection appears

On fresh settings, BEQDesigner prefills **Physical CPU cores** with the detected physical core count. It suggests `max(1, cores - 2)` workers, capped at 32, and twice as many chunks. The manual limits are 32 workers and 128 chunks. If detection is unavailable or inconsistent, the fallback is **8 cores / 6 workers / 12 chunks**. On the development machine, 12 physical cores give **10 workers / 20 chunks**, the configuration used for validation. The suggested counts can be used as-is.

After saving Preferences, the saved values appear when you reopen the dialog. Use the [physical-core defaults test](#physical-core-defaults) to check detection with fresh settings while keeping your current preferences. One worker selects serial extraction.

## Eligibility and fallback

The fast path supports full-length extraction of any eligible selected audio track from a regular MKV or MKA file to **mono 24-bit native WAV at 1 kHz**, with SoXR available. The selected track must be **48 kHz TrueHD or DTS-HD MA**, with a supported integer sample format and a 5.1, 5.1(side), or 7.1 layout. It needs duration metadata, a start between 0 and 2 ms, and at least six seconds of duration per configured chunk. The joined PCM must fit within the RIFF WAV size limit, and the destination drive must have enough space for scratch files. Selecting AC-3 or E-AC-3 uses serial even when the file also contains an eligible TrueHD or DTS-HD MA track. Trimmed ranges, video output and remux workflows also use serial.

The desktop preference is passed into `Executor` by [the extraction dialog](src/main/python/model/extract.py). Both the desktop worker and synchronous callers use [`Executor.run_sync()`](src/main/python/model/ffmpeg.py) for dispatch. Synchronous callers can explicitly opt in through the executor constructor. Batch and API callers that use the default constructor continue to use serial extraction.

## How it works

The [parallel extractor](src/main/python/model/parallel_extract.py) uses the selected audio track and the application’s existing mono mix coefficients. The executor checks eligibility and duration using that track’s metadata. Every worker and seek retry uses the same audio-only stream index as the serial command. A bounded worker pool decodes fixed, time-based intervals to 48 kHz s32 PCM with overlap. It screens chunks that are more than 100 ms shorter than their requested decode duration. Suspect chunks can be retried together from earlier seek points while keeping their original output boundaries.

During assembly the extractor requires an exact, unambiguous overlap match and checks coverage of each assigned interval. It writes the resulting spans in source order. One continuous SoXR pass produces the final 1 kHz WAV. Resampling each chunk independently was rejected because fractional timing offsets changed the output.

If a decode fails, the extractor cancels queued jobs, stops active FFmpeg processes and removes scratch files before starting serial extraction. An unverified join, insufficient coverage or scratch-space failure also falls back to serial. Scratch files are kept in a temporary directory next to the destination. The final candidate replaces the destination only after successful assembly and resampling. User cancellation stops extraction and preserves any previous destination.

### Why the codec gate matters

- In a DTS-HD MA seek test, several seeks landed beyond their assigned boundaries. The PCM matched exactly once located, and earlier seeks restored the missing coverage. Batched retries recovered all five affected chunks in the research run.
- In the E-AC-3 diagnostics, decoded sample values differed after a seek even when the audio aligned. Float staging fixed a separate SoXR input-format discrepancy. Enabling consistent decoder noise changed the serial PCM, and the parallel candidate still differed from its own serial control. E-AC-3 uses the existing serial path.

## Validation and timing

These are individual research comparisons on Windows 11 with a Ryzen 9 5900X, a Samsung 990 PRO and FFmpeg 9.1 Gyan full build. The parallel rows used **10 workers / 20 chunks**. Timings cover extraction, join and resample, with reference preparation and PCM verification outside the timing. All four outputs passed the native-rate and production 1 kHz PCM comparisons.

| Input                                                                  |    Serial | Parallel | Speedup |
| ---------------------------------------------------------------------- | --------: | -------: | ------: |
| Resident Evil, TrueHD Atmos 7.1 MKV                                    |  90.238 s | 21.594 s |   4.18× |
| Ex Machina, DTS-HD MA + DTS:X 7.1 MKV                                  |  66.274 s | 20.001 s |   3.31× |
| Blade Runner 2049, TrueHD Atmos 7.1 audio-only MKA                     | 114.787 s | 37.052 s |   3.10× |
| The Clone Wars, DTS-HD MA 5.1 MKV, including automatic batched retries |   9.712 s |  3.524 s |   2.76× |

Each row is one comparison against the app’s serial extractor on the stated host. The separate desktop media regressions verify dispatch and PCM identity. Their reported times include setup and reference extraction.

## Optional automated regression tests

Use these tests for repeatable checks of PCM identity, dispatch, cancellation, and saved preferences. The desktop workflow above is sufficient to try the feature and see which path an extraction used.

From the repository root in PowerShell, with `ffmpeg` and `ffprobe` on PATH, point the three environment variables at your local fixtures. These regression cases select track 1 in each fixture. Supply a full-length TrueHD and DTS-HD MA fixture that meet the eligibility rules above, and an E-AC-3 fixture for the serial case. The TrueHD movie should be long enough that extraction is still in progress when the cancellation test fires. Set `BEQ_X_MIXED_TRACKS` as shown below to include the additional selected-track cases.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src/main/python'
$env:QT_QPA_PLATFORM = 'offscreen'
$env:BEQ_X_TRUEHD = 'D:\Media\truehd.mkv'
$env:BEQ_X_DTS = 'D:\Media\dts-hd-ma.mkv'
$env:BEQ_X_EAC3 = 'D:\Media\eac3.mkv'
uv run python -m pytest -vv -o log_cli=true --log-cli-level=INFO --junitxml pytest-parallel.xml src/test/python/gui/test_parallel_extraction_preferences.py src/test/python/gui/test_parallel_extraction.py src/test/python/gui/test_ffmpeg_execute.py src/test/python/model/test_ffmpeg_run_sync.py
```

The Qt tests run offscreen. Tests that require a media path skip when its environment variable is unset. The media extraction checks compare the 1 kHz PCM sample count and SHA-256 against serial extraction of the same selected track.

The original desktop and FFmpeg regression run passed all 12 tests, including forced serial fallback, cancellation, and scratch cleanup. Separate runs verified a saved **10/20** scheduler override, passed all nine physical-core defaults checks, and passed all three mixed-track checks.

### Physical-core defaults

With `PYTHONPATH` and `QT_QPA_PLATFORM` set as above, this focused run checks the current machine, simulates missing and inconsistent counts, and verifies that saved values take precedence. It uses temporary settings and needs no media files.

```powershell
uv run python -m pytest -vv --capture=tee-sys -k 'fresh_parallel_defaults or partial_saved_parallel_settings or core_count_updates_editable_fields' src/test/python/gui/test_parallel_extraction_preferences.py
```

### Mixed-track regression

The optional automated mixed-track test expects **AC-3 as audio track 2** and **eligible TrueHD as audio track 5**. Set `BEQ_X_MIXED_TRACKS` to a local MKV with that layout. The test checks serial dispatch for track 2 and parallel dispatch with 10 workers and 20 chunks for track 5. The same command checks E-AC-3 serial dispatch using `BEQ_X_EAC3` from the setup above. Each case compares the 1 kHz PCM sample count and SHA-256 against a serial extraction of the same selected track.

```powershell
$env:BEQ_X_MIXED_TRACKS = 'D:\Media\mixed-tracks.mkv'
uv run python -m pytest -vv --capture=tee-sys --junitxml pytest-mixed-tracks.xml -k 'mixed_tracks or BEQ_X_EAC3' src/test/python/gui/test_parallel_extraction.py
```
