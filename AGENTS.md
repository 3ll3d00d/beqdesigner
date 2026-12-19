# BEQDesigner — codebase orientation

A PyQt6 desktop app for designing, analysing and applying **Bass EQ (BEQ)**
filters for movie soundtracks. BEQ recovers low frequency content that is 
discernably present in the track but rolled off; BEQDesigner is where those 
filters get designed, verified against the actual audio, and pushed out to 
whatever DSP platform will apply them.

This file is the map. Read it before making a change that crosses module
boundaries — the app is a single process with a lot of shared mutable model
state wired together by Qt signals, and the seams are not always where you'd
expect.

- Developer setup, build and Qt Designer workflow: `readme.md`.
- End-user documentation (what BEQ is, how each dialog is meant to be used):
  `docs/`, published at <https://beqdesigner.readthedocs.io/>.
- The JRiver Media Center integration has its own, much deeper guide:
  **`src/main/python/model/jriver/AGENTS.md`** — read that before touching
  anything under `model/jriver`.

## The mental model: signals and filters

Two domain objects account for most of the app.

- A **signal** is a mono audio track — one channel of a multichannel movie
  soundtrack, or a bass-managed mixdown of all of them. It is analysed into
  frequency-domain curves (average, peak, median).
- A **filter** is a change in frequency response, expressed as IIR biquads of
  the types real DSP hardware supports.

Everything else is either a way of *getting* signals (extraction from movie
files), a way of *seeing* what a filter does to a signal (the charts,
spectrum, waveform), or a way of *getting the filter out* to a device
(minidsp XML, JRiver `.dsp`, HTP-1 JSON, Equalizer APO, raw biquads).

The main window is a live overlay of both: signal curves and filter response
on one magnitude chart, so you can see the corrected response as you design.

## Layout and layering

Source root is **`src/main/python`** — not the repo root. Run everything with
`PYTHONPATH=./src/main/python`.

| Path | Contents |
|---|---|
| `app.py` | `BeqDesigner` main window: menu wiring, the main magnitude chart, signal/filter tables, presets, and every "open tool X" entry point. Also `SaveChartDialog` and `ExportBiquadDialog`. |
| `model/` | All non-trivial logic. Despite the name it contains dialogs too (see below). |
| `model/jriver/` | Self-contained JRiver MC DSP integration; has its own `AGENTS.md`. |
| `acoustics/` | Vendored DSP helpers — fractional-octave band definitions (IEC 61260) and nominal centre frequencies (IEC 61672). Third-party, own LICENSE; don't restyle it. |
| `ui/` | Qt Designer `.ui` files **and their generated `.py`**. Generated files are checked in and must never be hand-edited. `ui/delegates.py` and `ui/drop.py` are hand-written helpers that happen to live here. |
| `mpl.py`, `svg.py`, `style/mpl/` | Matplotlib canvas widget embedded in Qt, clickable SVG view (used for the JRiver filter-pipeline graph), and the `beq_dark` mpl themes. |
| `src/test/python/` | pytest suite. `scratch/` and `mds/` are exploratory scripts, not tests. |
| `src/main/xml/` | Bundled defaults — per-MC-version JRiver configs, a flat 24HD minidsp config. |
| `src/main/web/` | The pipeline service's browser app (React + TypeScript + Vite, Node 24), served at `/ui`; its own `README.md`, design in `design/web-app.md`. Its API types (`src/api/schema.d.ts`) are generated from `docs/schema/service.openapi.json`: regenerate both when the service's interface changes. |

**`model/` is not a pure domain layer.** Most feature dialogs live in
`model/*.py` alongside their logic (`model/extract.py` holds
`ExtractAudioDialog`, `model/merge.py` holds `MergeFiltersDialog`, and so
on), while `ui/*.py` holds only the generated form classes they inherit
from. So `model.report.SaveReportDialog` is the report *feature*; the
`ui.report.Ui_saveReportDialog` it mixes in is just the widget tree. The
genuinely UI-free modules are `iir.py`, `xy.py`, `codec.py`, `minidsp.py`,
`limits.py`, `preferences.py`, `ffmpeg.py`, `signal.py`, `dsp_type.py`,
`acoustics/`, and most of `model/jriver/`; the Qt halves of the ones the
pipeline uses sit beside them (see "Qt-free modules" below).

## Core objects

### Filters — `model/iir.py`

The filter hierarchy, all built on `SOS` → `Biquad`. Coefficients follow the
RBJ Audio EQ Cookbook. Everything is computed in float64 regardless of what
the target hardware does.

- Atomic: `PeakingEQ`, `LowShelf`/`HighShelf`, `FirstOrder_`/`SecondOrder_`
  `LowPass`/`HighPass`, `AllPass`, `Gain`, `LinkwitzTransform`,
  `Passthrough`.
- `ComplexFilter` — a filter made of other filters; `CompoundPassFilter`
  (`ComplexLowPass`/`ComplexHighPass`) synthesises Butterworth/Linkwitz-Riley
  pass filters of arbitrary order out of cascaded biquads.
- `CompleteFilter` — the "filter set applied to one signal"; this is what a
  signal owns and what gets serialised.
- Shelf filters carry both Q and S conventions; `q_to_s`/`s_to_q` convert
  between them and several export targets care which one they get.
- `as_equalizer_apo`/`from_equalizer_apo` are the Equalizer APO text format.

### Signals — `model/signal.py` (Qt-free) and `model/signal_qt.py`

- `Signal` — the raw samples plus lazily computed `avg`, `peak`, `median`
  curves (Welch / spectrogram-max, per `docs/concepts.md`). Long signals are
  sliced into segments internally.
- `SignalData` → `SingleChannelSignalData` (one channel + its
  `CompleteFilter` + cached magnitude curves per smoothing level) and
  `BassManagedSignalData` (a composite of channels summed with LFE gain and
  a bass-management LPF).
- `SignalModel` (`signal_qt.py`) — the collection the main window binds to; also owns
  **master/slave linking** (`model/link.py`), where one signal owns a filter
  and others reuse it.
- Loaders: `AutoWavLoader` (wav/flac, Qt-free: the pipeline uses it) and,
  in `signal_qt.py` with the add-signal dialog, `DialogWavLoaderBridge`,
  `FrdLoader` (text frequency-response files) and `PulseLoader` (synthetic).

### Charts — `model/magnitude.py`, `model/limits.py`, `model/xy.py`

`MagnitudeModel` is the shared chart abstraction, used by the main window and
by nearly every dialog with a preview. You give it a matplotlib canvas and a
**data provider callable** returning a list of `MagnitudeData`; it manages
curves, an optional secondary (twinned) y-axis, the legend, normalisation
against a reference curve, and delegates axis ranges to `Limits`. If you are
adding a chart, use it rather than driving matplotlib directly.

`model/xy.py` holds the value objects (`MagnitudeData`, `ComplexData`) and
the smoothing implementations (fractional-octave via `acoustics/`, and
Savitzky-Golay).

## What the app does

### Main window (`app.py`)

Signal table, filter table, magnitude chart, and a linked waveform view.
Beyond add/edit/delete of signals and filters:

- **Visibility controls** — which signal curves (avg/peak/median, filtered
  and/or unfiltered) and which filters (individual/combined/none) are drawn.
- **Smoothing** — 1/1 to 1/48 octave, applied per signal and cached.
- **Normalisation** — pick any curve as a reference and plot everything
  relative to it; plus a "tilt" toggle.
- **Filter presets** — three slots persisted in `QSettings`
  (`FILTERS_PRESET_x`) for stashing and reapplying a filter set.
- **Projects** — the whole signal model (signals, filters, links, cached
  curves) round-tripped through `model/codec.py` as gzipped JSON, saved as
  `.beq`. Signals (`.signal`) and filters (`.filter`) can also be saved
  individually.
- **Waveform** (`model/waveform.py`) — time-domain view under the chart,
  linked to the spectrum, with per-region stats.

### Getting audio in — ffmpeg (`model/ffmpeg.py`, `model/extract.py`, `model/batch.py`)

`ffmpeg`/`ffprobe` are **external binaries located on `PATH` or via
Preferences**; they are not bundled. `find_missing_ffmpeg_tools` and
`describe_missing_binary` produce the user-facing "can't find ffmpeg" error,
and `BeqDesigner.__check_ffmpeg_available` gates the tools that need them.

`Executor` builds the ffmpeg command line (channel splitting, mono mixdown
with LFE offset, decimation to a low `fs` for analysis, optional bass
management, compression format). `AudioExtractor` runs it off the UI thread
and `FfmpegProgressBridge` reads ffmpeg's progress reports over a local UDP
socket to drive the progress bar.

Three entry points share this machinery:

- **Extract Audio** — pull channels out of one movie file as wavs to analyse.
  Also has an optional "Design filters?" step (reuses `model/batch.py`'s
  `DesignJob`), for going straight from one file to a queued design without
  the batch dialog.
- **Remux Audio** (`ExtractAudioDialog(is_remux=True)`) — same dialog, but
  applies the designed filters and writes a new video file with the BEQ'ed
  audio track, optionally alongside the original. No design step here --
  remux applies a filter someone already designed/reviewed.
- **Batch Extract / Design** (`model/batch.py`) — glob for files, probe them
  in the thread pool, extract en masse; optionally also designs each one
  (`pipeline.review.design_and_queue()`), then opens the **Review folder**
  window (`model/worklist_review.py`, below) on the queue directory -- see
  `pipeline/README.md`'s "Batch design + review". The old embedded Review tab
  and its own XML-only Publish button are gone (chunk 27c).
- **Review Folder** (Tools > *Review Folder...*, `model/worklist_review.py`
  `ReviewFolderWindow`) — the work list's title page over a chosen queue
  directory (no discovery index): a list of the entries, the same page, and
  *Publish accepted* / *Commit published*, which call the work list's own
  `publish_library`/`commit_library` with the library profile's repositories.

### Library work list (`model/worklist*.py`)

Tools > **Library Work List** (the only library entry; the old Library Sync dialog was deleted in chunk 27c): a top-level `QMainWindow` over the library-sync discovery index (`pipeline/library/index.py`) --
the pipeline strip with a count per kind of work, a searchable table of every title and what it needs next, a Rescan
that lists the sources again on a `QRunnable`, and (chunk 26b) the actions. Everything it shows is read from the index
rows, not derived again. Files: `worklist.py` (`WorkListWindow`: widgets, filters, scan), `worklist_actions.py`
(`WorkListActions` mixin: selection, the action/Publish/Commit/Retry buttons -- Retry works on the failed titles selected in
the table, else every failed title listed; there is no separate failures panel -- and following a run), `worklist_run.py` (`RunJob`, a `QRunnable` around `pipeline.library.stages.run_stages` with its own index
connection and a cooperative cancel; the words a run is described in), `worklist_confirm.py` (the confirmations that name
the repositories), `worklist_model.py` (table model/proxy; `set_running()` is the running-row marker),
`worklist_profile.py`. The buttons work on the selected rows, or on everything the filters list if none is selected;
nothing is accepted without a person (deciding is the title page, chunk 27; the one bulk shortcut, *Accept top pick*, asks first,
chunk 27c). The profile is the file named by `LIBRARY_PROFILE_PATH`
(`worklist_profile.load_setup`), built from the Library Sync preferences only until the first setting is saved. **Settings**
(chunk 26c) is a drawer (a dock on the right, *Settings...* or the incomplete-setup banner) that edits that file:
`worklist_settings.py` (`SettingsDrawer`: locations, options, the debounced atomic write, first-save), `worklist_sources.py`
(sources in priority order, drag to reorder; the dialog reuses `library_sources.SourcePage`), `worklist_ignore.py` (ignore rules
with a live "would ignore N titles" count, per-title ignores), `worklist_edit.py` (the no-widget logic: config edits, folder
and repository checks, the preview). Tests: `gui/test_worklist_settings.py`, `gui/test_worklist_ignore.py` (dialogs are driven
through the `run_dialog` hook), `test_worklist_edit.py`. **Title page** (chunk 27a): double-click, Enter or *Open* on a row
stacks `worklist_title.py`'s `TitlePage` (candidates, commentary, chart; Previous / Next / Skip -- movement, Skip writes nothing -- at the top, Revise / Reject / Accept & next at the bottom)
in place of the table, via the `worklist_titles.py` mixin; the index is read again once, on a worker, when the page is left
(`ui/worklisttitle.ui`; tests `gui/test_worklist_title.py`). **Metadata and artwork** (chunk 27b, a *Metadata* tab beside the chart): `worklist_metadata.py`
(`MetadataPanel`: Essentials / More, TMDB Reload and an artwork download on the thread pool, autosave on focus-out and `flush()` before the page moves;
the header badge and Accept being held back while `validate()` fails), `worklist_artwork.py` (image checks, the `_art_cache`, the download job), `worklist_title_text.py` (the title page's pure words and chart data),
`ui/worklistmetadata.ui`; tests `gui/test_worklist_metadata.py` and `gui/test_worklist_metadata_fixes.py` (the independent review's fixes: a late TMDB
answer dropped after Back, the API key redacted from error text, a refused Accept not moving the keyboard, a blank field unsetting its key). **Project, revise, bulk** (chunk 27c): `pipeline/library/projects.py` (moved from `worklist_projects.py`, shared with the service: a title's mono/multichannel `.beq` projects and whether each was
*modified since design*, read with `read_project_filter()`), `worklist_old_designs.py` (*Revise > Old designs...*: delete some or all of a title's earlier design runs, over
`pipeline.library.variants.discard_variants()`), `worklist_title_actions.py` (the page's *Open project* buttons and badge -- opened through the
`open_project` callable `BeqDesigner` hands the window, since `model/` may not import `app` -- and *Reopen / Revise...*), `worklist_revise.py` (the question
and the work, over `pipeline.library.revise`), `worklist_bulk.py` (the `WorkListBulk` mixin: *Accept top pick* over `pipeline.library.bulk` with the
`WORKLIST_ACCEPT_THRESHOLD` preference, *Revise...* on the selected rows, and the "settings changed since N titles were designed" banner over
`pipeline/library/drift.py`), `worklist_design_filter.py` (the *Design* filter -- Any / Declined / Out of date, the designer's identity asked on a worker -- and the banner's out-of-date count), `worklist_review.py` (the Review folder window: it holds the work list's interlocks while its own Publish or Commit runs, and reads the library profile again on activation and at each decision), `worklist_folder_state.py` (what it works out with no widgets: the made-up row, where a published title's files stand in git, and which accepted entries can be published from their projects), `worklist_title_decide.py` (Accept / Skip / Reject and "next", a mixin of the page; the rules and the write are `pipeline/library/decide.py`'s, shared with the pipeline service, and the chart's curves `pipeline/library/review_chart.py`'s). Tests `gui/test_worklist_projects.py`, `test_worklist_revise.py`,
`test_worklist_bulk.py`, `test_worklist_design_filter.py`, `test_worklist_review.py`, `test_worklist_review_fixes.py`, `test_pipeline_library_drift.py`. `gui/conftest.py` answers the title page's "Discard what you typed?" question without a dialog in every gui test (a stray modal at teardown hangs the suite); a test about the question takes `real_ask_discard`.
Current architecture is in `design/implemented.md`; all unfinished work is in
`design/TODO.md`, indexed by
`design/README.md`; historical chunk specifications are in `design/archive/`. Tests:
`src/test/python/gui/test_worklist_*.py`, over a fixture index (`worklist_fixture.py`, and real queue entries from `review_entry_fixture.py`) and a fake `run_stages`; `test_worklist_real_pipeline.py` drives
Publish then Commit through the real `run_stages`, index and temp git repos.

**Extraction/design parity is a contract.** The Library Work List is an
end-to-end route through the same extraction and design behavior as Batch
Extract / Design. Keep their selected stream, mono downmix, analysis sample
rate, multichannel channel arrays, and request validation consistent. In
particular, both mono and diagnostic multichannel extractions use the analysis
sample rate; do not restore a full-rate multichannel intermediate on the
assumption that the project needs it. When changing either path, add or update
a regression test that extracts a short synthetic multichannel source through
the library path and verifies the mono and per-channel arrays have the same
sample rate and frame count. Keep that check lightweight and fixture-based.

### Analysis (`model/analysis.py`)

Standalone spectrum/waveform analyser over a wav: `MaxSpectrumByTime`
(where the heavy hits are, in time × frequency — point, ellipse or
spectrogram rendering) and `Waveform`.

### Getting filters out

| Target | Where | Format |
|---|---|---|
| minidsp 2x4 / 2x4HD / 10x10 / SHD / 88BM / HTx | `model/minidsp.py` (`XmlParser` subclasses) | device XML |
| minidsp, live | `model/minidsp_qt.py` `FilterPublisher` | shells out to `minidsp-rs` |
| Monoprice HTP-1 | `model/sync.py` (`SyncHTP1Dialog`, `HTP1Parser`) | JSON over a WebSocket to the device |
| JRiver Media Center | `model/jriver/` | `.dsp` file or MCWS HTTP push |
| Equalizer APO | `model/iir.py` | config text |
| Raw biquads | `app.py` `ExportBiquadDialog` | float or hex (32-bit IEEE / Q5.23), per-device slot limits |
| FRD / wav | `model/export.py` | text response / audio |
| Report image | `model/report.py` | composed chart + filter table + artwork |

`model/merge.py` batch-converts a directory of BEQ filter files into device
configs; `DspType` (`model/dsp_type.py`, re-exported by `model/merge.py`) is
the single source of truth for each device's sample rate, biquad slot count,
channel names and fixed-point-ness.

### BEQ catalogue (`model/catalogue.py`)

Downloads and caches the community BEQ database (`database.json`), presents
a searchable browser with artwork and metadata, and can load an entry's
filters straight into the current signal or push them to a connected minidsp.
`CatalogueEntry` tolerates messy upstream data by design — bad `year`/
`runtime` values are logged and defaulted, not raised.

### AVS post builder (`model/postbuilder.py`)

Generates the forum post + XML attachment used to share a BEQ on avsforum.

### Version checking (`model/checker.py`)

`VersionChecker` polls GitHub releases in the background on startup (opt-in
via preferences, with a separate beta channel) and `ReleaseNotesDialog`
renders the notes.

## Cross-cutting conventions

- **Qt via `qtpy`.** `app.py` sets `QT_API=pyqt6` before any Qt import.
  Import from `qtpy.*`, never `PyQt6.*`.
- **Lazy imports are deliberate.** Roughly two thirds of `app.py`'s
  `model`/`ui` imports sit inside the method that needs them, to keep cold
  start acceptable. Don't hoist them to the top of the file.
- **Background work is `QRunnable` on `QThreadPool.globalInstance()`**, with
  a paired `QObject` signals class (`FileSearchSignals`, `ProbeJobSignals`,
  `JobSignals`, `VersionSignals`, …) to marshal results back. That pairing
  is the pattern — follow it rather than inventing new threading.
  The app waits for that pool after the event loop ends, while Python is still
  alive (`model/shutdown.py`): Qt's own wait in `~QCoreApplication` comes
  after finalisation and hung for ever on a runnable that was still running.
- **Qt-free modules.** The headless pipeline (and its Docker image, which
  has no Qt installed) imports some of `model/`. Those modules must not
  import `qtpy`, `PyQt6`, `qtawesome`, `pyqtgraph` or `ui.*`, even
  indirectly; their dialogs and Qt models live in a sibling module
  (`model/preferences_dialog.py`, `model/limits_dialog.py`, `model/minidsp_qt.py`, `model/ffmpeg_qt.py`,
  `model/signal_qt.py`).
  `test_qt_free_modules.py` imports each one with Qt blocked and lists them;
  add a module there when the pipeline starts to use it.
- **Preferences** are a thin typed wrapper over `QSettings`
  (`model/preferences.py`). Every key is a module-level `GROUP/name`
  constant; add new settings as constants there with a default, and to
  `PreferencesDialog` (`model/preferences_dialog.py`) if the user should see
  them. Window geometry is persisted the same way. `model/preferences.py`
  must stay Qt-free (the headless pipeline imports it; see "Qt-free modules"
  below).
- **Logging** goes to an in-memory `RollingLogger` (`model/log.py`) exposed
  via *Help → Logs*. There is no log file — run from a terminal to see
  tracebacks.
- **Generated UI.** `.ui` → `.py` with `pyuic6` (`ui/convert.sh`). Edit the
  `.ui`, regenerate, commit both.
- **Version** comes from `src/main/python/VERSION`, which CI writes from the
  release tag; from source there is none and `model/version.py` uses the
  checkout's `git describe --tags --always --dirty` (e.g.
  `2.2.0-alpha.35-3-gd770e80`), or `0.0.0-alpha.1` without git (the app and
  the service both read it there). `pyproject.toml`
  declares the version `dynamic` and keeps no number of its own (the app is
  never built as a package), so nothing has to be bumped by hand.
- Optional external tools: `ffmpeg`/`ffprobe` (extraction, remux, analysis),
  `graphviz` (JRiver filter pipeline rendering), `minidsp-rs` (pushing to a
  connected minidsp). All are degraded-gracefully, not hard dependencies.

## Committing

**Commit after every distinct feature, fix or task** -- and, within a larger
feature, after each distinct task in it -- once its tests are written and
pass. Don't let unrelated changes pile up in the working tree: two pieces of
work are two commits, each with its own tests and plan/doc updates, so each
can be reviewed and reverted on its own.

## Working from a plan

Multi-commit work is tracked in `design/TODO.md`; `design/README.md`
indexes current architecture and contract references. Keep unfinished work only
in TODO, in priority order with status and completion criteria. Keep active
documents under ~500 lines and split reference documents rather than append
implementation plans to them. Completed plans and evidence belong in
`design/archive/`.

- **After every commit, update TODO with the new status** before starting
  the next piece of work. Archive completed items with the implementation
  commit and evidence; remove them from TODO. Record lasting behavior in the
  appropriate architecture or contract reference, including deviations.
- Put the documentation update **in the same commit** when possible (amend
  before pushing); otherwise commit it straight after. Never leave a commit
  whose effect the current documents still describe as unbuilt.
- The plan is descriptive of the code at `HEAD`, not aspirational: when the
  code and the plan disagree, verify against the code and correct the plan.
  Agreed forward design is allowed, but it lives in its own file, is labelled
  "design, not built", and is marked "Not started" in the chunk table, so the
  status of built code stays trustworthy.
- If a task isn't covered by a plan, there is nothing to update -- don't
  create one just for a small fix.

## Testing

### Hard rule: every change has test coverage

Every change to application code, UI, configuration, or build behavior **must
include or update automated tests** that exercise the changed behavior or
contract. This applies to features, bug fixes, refactors, and small changes;
there are no scope-based exceptions. A bug fix must include a regression test
that would fail without the fix. Do not consider an implementation complete
or commit it until its tests are written and the relevant tests have been run.

Run the focused tests for the changed behavior, then the broader relevant
suite when practical. Report the exact commands and results. If the environment
prevents running tests, still write the tests, state the blocker and exact
failure, and do not describe the change as verified. A test may be omitted only
when the change is strictly non-behavioral documentation or policy text; validate
such changes with the appropriate documentation or formatting check where one
exists.

```sh
PYTHONPATH=./src/main/python uv run pytest --cov=./src/main/python
```

Coverage is concentrated where the formats are: `test_iir.py` (filter
maths), `test_minidsp.py` (device XML round trips, with real
`MiniDSP-*.xml` fixtures and `expected_output_*.xml` goldens),
`test_codec.py` (project JSON), `test_ffmpeg.py` (command construction),
`test_link.py`, and the JRiver suite (`test_dsp_roundtrip.py`,
`test_xo.py`, `test_mcws.py`). The dialogs were largely untested — if you
change behaviour, prefer pushing it down into a testable model class over
leaving it in the dialog, but a real dialog can now be tested directly too
(see below).

`src/main/python/pipeline/` (tested by `src/test/python/test_pipeline_*.py`)
is a separate, Qt-free headless pipeline mirroring parts of the app for
API/scripted use — see `src/main/python/pipeline/README.md` for the
architecture, `design/implemented.md` for the delivered design,
`design/TODO.md` for remaining work, and `design/designer-interface.md`
for the external contract. Historical rationale is in `design/archive/`.

**Testing real dialogs — `pytest-qt`.** `src/test/python/gui/` constructs
actual `QDialog`/`QWidget` subclasses under `pytest-qt`'s `qtbot` fixture
and drives them like a user would (`qtbot.mouseClick`, `.setText(...)`,
etc.) — see `test_postbuilder_dialog.py`, `test_filter_dialog.py`,
`test_report_dialog.py`, `test_ffmpeg_execute.py` (that last one drives
the `QThreadPool`-backed async path via `qtbot.waitUntil` on a progress
signal, not a widget). This needs a real Qt platform plugin; set
`QT_QPA_PLATFORM=offscreen` to run without any display server (CI,
containers) — no Xvfb needed. CI's pytest step already sets it
(`.github/workflows/test.yaml`); locally:

```sh
PYTHONPATH=./src/main/python QT_QPA_PLATFORM=offscreen uv run pytest src/test/python

# in parallel (about 5x faster; the gui tests are independent, each in its own process with its own QApplication)
PYTHONPATH=./src/main/python uv run pytest src/test/python -n auto
```

Four gotchas hit writing these, all worth knowing before adding more:

1. `qtbot` constructs a real, process-wide `QApplication` that then
   persists for the rest of the test process. Any test elsewhere in the
   suite that asserts `QApplication.instance() is None` (the pipeline's
   Qt-boundary tests) must run in a subprocess, not in-process, or it
   breaks depending on test order/selection — see
   `test_pipeline_qt_boundary.py`'s docstring for why, and
   `test_pipeline_publish_report.py`/`test_pipeline_acceptance.py`'s
   `*_constructs_no_qapplication` tests for the pattern.
2. Use a real `Preferences` backed by a temp-file `QSettings(path,
   QSettings.Format.IniFormat)` in these tests, never the app's real
   `QSettings("3ll3d00d", "beqdesigner")` — see
   `test_postbuilder_dialog.py::_make_preferences`.
3. `ui/beq.py` and `app.py` have a genuine, pre-existing mid-file circular
   import (`ui/beq.py` does `from app import PlotWidgetWithDateAxis` at
   module top level partway through the generated file; `app.py` does
   `from ui.beq import Ui_MainWindow` near its own top). It only resolves
   if `ui.beq`'s own `Ui_MainWindow` — defined earlier in that same file —
   is already cached in `sys.modules` by the time `app.py`'s import runs,
   which is true when the real app launches `app.py` as `__main__` first,
   but *not* true if a test does `from model.filter import ...` or
   `from model.report import ...` cold. Fix: `import ui.beq` (not
   `import app`) as the first import in any test file that transitively
   needs `model.filter` or `model.report` — see `test_filter_dialog.py`/
   `test_report_dialog.py`'s top-of-file comment.
4. `setupUi` ends with `QMetaObject.connectSlotsByName`, which reads **every property** of the
   widget. A property that raises there (it reads state `__init__` sets only after `setupUi`)
   leaks coverage's data lock, and under `--cov` -- as CI runs -- the next traced call hangs
   forever; without `--cov` nothing shows. Set what properties read *before* `setupUi` -- see
   `WorkListWindow.__init__` and
   `test_worklist_window.py::test_every_property_can_be_read_when_setup_ui_connects_the_slots`.

CI (`.github/workflows/test.yaml`) runs the suite on Linux, macOS and
Windows and builds the PyInstaller bundle;
`create-app.yaml` produces release binaries.
Its *Required checks* job is the one status `main` requires, which dependabot auto-merge waits for: it
reports on every pull request, and the `changes` job (`.github/scripts/needs_tests.py`) skips the rest when
no path needs them. A new job there must be added to its `needs` (`test_ci_workflows.py`).
