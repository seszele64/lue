# Spec v3 — Gapless Persistent-Sink Audio Architecture

- **Status:** Proposed (v3) — supersedes v2; addresses reviewer gaps **G1–G4 (must-fix for Approve)** plus the G5 nits.
- **Change:** `gapless-persistent-sink`
- **Depends on:** `add-openai-tts` (provider capability reporting), existing `timing_calculator`.
- **Scope:** Replace the per-sentence `ffplay <file>` process with **one long-lived
  ffplay sink** fed raw PCM over stdin by a paced writer, with decode-side `atempo`,
  an authoritative audio clock, and a generation-token restart protocol.
- **Non-goals:** real-time pitch-preserving timestretch beyond `atempo`; gapless
  *streaming* TTS (synthesis latency is unchanged); audio crossfading (removed — see ADR-1).

This document is implementable on its own: it fixes exact FFmpeg/ffplay command lines,
clock equations, config constants, CLI validation, state inventory, file-level
migration, a restart state machine, and a verification harness with real fixtures.

### Changes introduced in v3

| Gap | What changed |
|-----|--------------|
| **G1** | New **§3.1** fixes the exact sink `ffplay` argv, the exact `create_subprocess_exec` call, `stdin=PIPE` / `stdout=stderr=DEVNULL`, the **no `-af` / no `-nostdin`** rule, fd-passing semantics, and the single **StreamWriter owner** (`writer_task`). |
| **G2** | **§4.2 / §4.5 / §5.6** disambiguate `SINK_PRIME_MS` (a buffering watermark with **no sleep**) from the `SINK_LEAD` anchor (`t_first_write + 250 ms`, which stays pinned at first-write + LEAD). |
| **G3** | **§5.4 / §9.2** make `_kill_audio_immediately` safe for the synchronous stdin reader callback (which runs on the event-loop thread, not a separate input thread): it **only** bumps the token and kills by PID; fd close/reaping stay in the 10-step teardown under `audio_restart_lock`. Because both run on the same thread, `loop.call_soon_threadsafe` is moot; the fallback, if ever needed, is plain `loop.call_soon`. |
| **G4** | **§6.3 / §13** add the `reader.py:689-718` `_increase_speed`/`_decrease_speed` migration row: grid changes from `range(10,31)` (1.0–3.0) to `SPEED_MIN=0.5` / `SPEED_MAX=4.0`. |
| **G5** | **§5.2** (decoder tasks run inline), **§12/§13** (`--over` coerced then ignored), **§14.1** (CapCut fixture optional / skippable), **§4.5/§14.2** (`t_audible` is a normative fake-sink output). |
| — | New **ADR-6** (explicit sink argv + single stdin owner). |

---

## 0. Resolution matrix (reviewer P0/P1 + v3 gaps → section)

| ID | Reviewer finding | Fix location | Status |
|----|------------------|--------------|--------|
| P0-1 | Highlight/word sync regress by SINK_LEAD 400 ms + crossfade 200 ms; wall-clock anchor `reader.py:1437-1466`, `_word_update_loop` `1139-1233`, `elapsed*speed` | §4 (Audio clock), ADR-1 | Resolved (single audio-clock domain; crossfade deleted) |
| P0-2 | Restart/generation-token vs in-flight pipe bytes undefined | §5 (Generation & restart) | Resolved (explicit token lifecycle + 10-step teardown) |
| P0-3 | Speed/`atempo` placement missing; `audio.py:279-296`, `326-350`, `__main__.py:203-206` unclamped | §6 (Speed) | Resolved (decode-side chain order + clamp) |
| P0-4 | Decode/resample/trim correctness; Kokoro WAV vs MP3; `duration is None` skip `audio.py:262-264` | §7 (Decode) | Resolved (exact cmd; no skip; byte-derived duration) |
| P0-5 | Starvation/underrun + backpressure deadlock; `MAX_QUEUE_SIZE=4` items vs 64 KB pipe | §8 (Flow control) | Resolved (byte/ms bounds, silence-pad, drain timeouts) |
| P1-1 | Overlap clamp contradiction (kokoro 0.6, gtts 0.1, default 0.4 vs [150,250] ms; `tests/test_gtts_tts.py`) | §9.1, ADR-1 | Resolved (overlap removed; config + test migrated) |
| P1-2 | `pkill` scoping too broad (`input_handler.py:296-307`) | §9.2 | Resolved (PID kill; tagged fallback) |
| P1-3 | Pause overshoot | §9.3 | Resolved (clock-snapshot resume; no sleeps) |
| P1-4 | Temp file lifecycle | §9.4 | Resolved (per-generation session dir; delete-after-decode) |
| P1-5 | Migration/rollback flag | §9.5 | Resolved (`LUE_PERSISTENT_SINK`, `--legacy-audio`) |
| — | Full state inventory missed prior | §10 | Closed (complete table) |
| **G1** | Sink `ffplay` argv + stdin ownership not exact | **§3.1**, §13, ADR-6 | Resolved (exact argv; single StreamWriter owner) |
| **G2** | `SINK_PRIME_MS` vs `SINK_LEAD` anchor ambiguous | **§4.2**, **§4.5**, **§5.6** | Resolved (watermark vs anchor; no sleep) |
| **G3** | `_kill_audio_immediately` safety (sync stdin callback, event-loop thread) | **§5.4**, **§9.2** | Resolved (PID kill + token bump; teardown owns fd) |
| **G4** | `reader.py:689-718` speed range 1.0–3.0 not migrated | **§6.3**, §13 | Resolved (`SPEED_MIN/MAX = 0.5/4.0`) |
| G5a | "cancel all decoder tasks" ambiguous (decoder inline?) | **§5.2 step 4** | Resolved (decoders run inline in `writer_task`) |
| G5b | `--over` handling unspecified | **§12**, §13 | Resolved (argparse coerces; value ignored) |
| G5c | CapCut fixture may be unavailable (the provider source, `lue/tts/capcut_tts.py`, exists on this branch) | **§14.1** | Resolved (fixture optional; test skips when absent) |
| G5d | `t_audible` source ambiguous | **§4.5**, **§14.2** | Resolved (normative fake-sink output) |

---

## 1. Goals, invariants, non-goals

**Goals**
- G1 Audible playback is continuously fed: no silence between consecutive sentences
  caused by process spawn/decode (the current per-file `ffplay` gap).
- G2 Word/sentence highlighting is driven by an **audio clock** that models the
  sink's audible position, not by wall-clock at command dispatch.
- G3 Any navigation/pause/speed change/seek/book switch tears the pipeline down and
  recreates it deterministically, with no stray processes, no leaked fds/files, and
  no writes into a dead pipe.
- G4 Slow/absent TTS never deadlocks the writer and never crashes; it degrades to
  bounded silence.
- G5 The whole feature can be toggled off to the legacy per-file path for rollout.

**Invariants (must hold at all times)**
- I1 One *current* generation integer. Every loop checks it after each await.
- I2 At most one sink process and one writer task per generation.
- I3 The writer never blocks permanently: every `await` on pipe I/O is bounded by a
  timeout or by cancellation from teardown.
- I4 All PCM handed to the sink is `s16le / 48000 Hz / 2 ch`; byte count maps
  linearly to stream seconds at `BYTES_PER_SEC`. **Exactly one task writes it (§3.1).**
- I5 No task touches `sink`/`writer`/`decoder` state after its generation is invalid.
- I6 The stream position `P(t)` is monotonic non-decreasing and never stalls in
  steady state (silence is inserted rather than starving).

**Non-goals**
- NG1 Crossfading sentences (removed; ADR-1).
- NG2 Reading ffplay's internal playhead (not portable); we model it (§4).
- NG3 Changing TTS synthesis; providers keep writing files.

---

## 2. Architecture overview

```
 producer_task (per generation)
   │  TTS: tts_model.generate_audio_with_timing(text, path)
   │  emit DecodeJob(file, pos, timing_info, gen)
   ▼
 decode_queue  (bounded: MAX_QUEUED_SENTENCES + PCM_RING_MAX_MS estimate)
   │
   ▼
 writer_task (per generation)  ── owns sink stdin, pacing, clock, segment table
   │  decode Job → ffmpeg (atempo,aresample,aformat) → s16le chunks
   │  append Segment / extend out_duration; write paced chunks; pad silence on starvation
   ▼
 sink.stdin  ──pipe(64 KB)──▶  sink_process = persistent ffplay (-autoexit)
   │
   ▼
 sink_clock (SinkClock) ── P(t) ──▶ _word_update_loop (20 Hz)
   └─ SegmentTable  ──▶ sentence/word highlight + reader position while PLAYING

 player_task (sink supervisor, per generation)
   └─ await sink.wait(); on EOF+close → playback_finished_event.set()
```

Retired from the default sink path (kept for the legacy per-file path, §9.5):
rotating `AUDIO_BUFFERS` per-sentence `ffplay`, per-item `asyncio.sleep`,
`active_playback_tasks`, `playback_processes` population, `_new_sentence_started`
as a wall-clock anchor.

Added modules:
- `lue/audio_sink.py` — `SinkProcess`, `SinkClock`, `Segment`, `SegmentTable`,
  `writer_task`, `decode_job`.
- Reuse `lue/timing_calculator.py` unchanged (word mapping stays source-domain).

---

## 3. Component contracts

- **SinkProcess**: wraps `ffplay`; exposes `.proc`, `.stdin` (StreamWriter),
  `.pid`, `.generation`. `start()` (exact argv/stdio in §3.1), `close_stdin()`
  (idempotent), `terminate()`, `kill()`, `wait()`. Never raises on already-dead
  process.
- **DecodeJob**: `(generation, file_path, chapter, paragraph, sentence,
  timing_info, requested_speed)`.
- **Segment**: table row (see §4.3). `generation`, `out_start`, `out_duration`
  (grows while writing), `src_duration`, `src_offset`, `speed`, `word_timings`,
  `word_mapping`, `is_silence`, `is_failed`, `pos`, `timings_source`
  (`"engine"` / `"estimated"` / `None`; copied from the timing payload, §7.3).
- **SegmentTable**: `open_segment(seg)`, `extend(bytes)`, `close_segment()`,
  `find(P) -> Segment`, `clear()`, `discard_generation(gen)`.
- **SinkClock**: `position(now) -> float`, `anchor(t_first_write)`, `reset()`,
  `calibration` (`SINK_LEAD`). Owned by the writer's generation.

### 3.1 Sink process launch — exact argv and stdin ownership (G1)

**Exact argv (normative; only `<title>` is substituted):**

```
ffplay -nodisp -autoexit -loglevel error -window_title lue-audio-sink-<pid>-<gen> -f s16le -ar 48000 -ch_layout stereo -i pipe:0
```

- `<pid>` = `os.getpid()` of the **lue** process (known *before* spawn — not the
  sink's own PID). `<gen>` = `reader.audio_generation` at spawn. Together they give a
  globally unique, app-scoped tag.
- Flag rationale:
  - `-nodisp` — no video window. `-autoexit` — exit on input EOF (drives §5.5).
  - `-loglevel error` — keep the shared TUI terminal clean.
  - `-window_title lue-audio-sink-<pid>-<gen>` — the app-scoped tag used **only** by
    the fallback `pkill -f 'lue-audio-sink-'` (§9.2). It appears as an argv token, so
    `pkill -f` matches it even though `-nodisp` shows no window.
  - `-f s16le -ar 48000 -ch_layout stereo` — declare the raw PCM format applied to
    the following input; the writer **must** emit exactly this (I4). `-ch_layout
    stereo` replaces the legacy `-ac 2`, which was removed in ffmpeg n9.0.2.
  - `-i pipe:0` — read media from the child's **stdin** (fd 0).
  - **No `-af`** — all speed/format processing is decode-side (§6); the sink is
    tempo-agnostic (ADR-2). Do not add per-playback `-af` back.
  - **No `-nostdin`** — ffplay must consume fd 0 as its media input. We never send
    interactive ffplay commands. Adding `-nostdin` risks altering stdin/fd handling
    on some builds and is explicitly disallowed.

**Exact spawn call (normative):**

```python
proc = await asyncio.create_subprocess_exec(
    "ffplay", "-nodisp", "-autoexit", "-loglevel", "error",
    "-window_title", f"lue-audio-sink-{os.getpid()}-{gen}",
    "-f", "s16le", "-ar", "48000", "-ch_layout", "stereo", "-i", "pipe:0",
    stdin=asyncio.subprocess.PIPE,           # child fd0 = pipe read end
    stdout=asyncio.subprocess.DEVNULL,
    stderr=asyncio.subprocess.DEVNULL,
)
sink._stdin = proc.stdin                       # asyncio.StreamWriter (write end)
```

- `stdin=PIPE` → asyncio creates an OS pipe, `dup2`s the **read end to child fd 0**,
  and wraps the **write end** in a `StreamWriter` exposed as `proc.stdin`.
- `stdout`/`stderr = DEVNULL`: ffplay diagnostics never share the TUI terminal and
  never fill an unread pipe.
- Default `close_fds=True`: no unrelated parent fds are inherited; only fd 0 (and the
  standard 1/2 → `/dev/null`) reach the child.
- **fd-passing semantics:** the write end lives only in the parent `StreamWriter`; the
  child holds only the read end. Closing the parent write end (`sink.close_stdin()`)
  delivers EOF to ffplay, which (with `-autoexit`) exits. The pipe is **never reused
  across generations** — a new generation spawns a new sink and therefore a new pipe.
- **StreamWriter ownership (single owner):** the generation's `writer_task` is the
  **sole owner and sole writer** of `sink.proc.stdin` for the generation's lifetime.
  - Only `writer_task` calls `write()` / `drain()`.
  - `sink.close_stdin()` is idempotent: it may be called by `writer_task` (EOF /
    `EOF_SENTINEL` path, §8.3) **or** by `stop_and_clear_audio` step 5 (after
    `writer_task` is cancelled, §5.2). Whichever runs first closes; the other is a
    no-op.
  - `_kill_audio_immediately` (stdin reader callback, same loop thread) **never** touches
    the StreamWriter (G3, §5.4 / §9.2).
  - No task writes to stdin after its generation is invalid (I5).

---

## 4. P0-1 — Audio clock (the sync fix)

### 4.1 Root cause of v1
v1 set `current_word_start_time = loop.time()` when the sentence command was
dispatched (`reader.py:1458`) and `_word_update_loop` compared
`(loop.time() - start) * speed` against source-domain `word_timings`
(`reader.py:1150-1152`). The sink introduces (a) `SINK_LEAD` before any written
byte is audible and (b) a crossfade that advances the next sentence's onset. Both
shift the true audible onset away from the dispatch time, so the highlight leads by
`SINK_LEAD` and is additionally perturbed by the crossfade (net error ≈ 200–600 ms).
The dispatch-time anchor is therefore **deleted**.

### 4.2 PCM format and derived constants
- Sink format: `s16le`, `48000 Hz`, `2 ch` (channel-interleaved) — matches the argv in §3.1.
- `BYTES_PER_SEC = 48000 * 2 * 2 = 192000`.
- Pipe capacity on Linux `= 65536 B = 0.3413 s`.
- `SINK_PRIME_MS = 150` is a **buffering watermark only** (see §4.5); it is **not**
  subtracted from any clock equation and **introduces no sleep**. The only clock
  constant is `SINK_LEAD`.

### 4.3 The audio clock (authoritative)

Output timeline = the sink's audible position, in **post-atempo output seconds**.

```
anchor:            t_play_start = t_first_write + SINK_LEAD
position:          P(t)         = clamp(t - t_play_start, 0, P_end)
```

- `t_first_write` = monotonic `loop.time()` captured by the writer immediately
  before the **first** `write()` of the generation.
- `SINK_LEAD` = measured constant (§4.5) absorbing pipe fill + ffplay input buffer
  + device latency. **It is in the device/wall-clock domain and does NOT scale with
  playback speed** (latency is content-independent; speed is handled in the mapping).
- `P(t)` is valid because writing is *paced to realtime* (≥ 1 chunk per
  `WRITER_CHUNK_MS`) and the writer **never lets the sink starve** (§8): any gap is
  filled with silence that is itself part of the stream, so `P(t)` keeps advancing.
- Silence inserted for starvation is recorded as a silence Segment; `P` therefore
  stays consistent with what is audible.

**Per-segment mapping** (strictly one generation; `seg.generation == current`):

```
local_out = P - seg.out_start                     # output seconds into segment
local_src = seg.src_offset + local_out * seg.speed # back to source/TTS seconds
word_idx  = find_word(seg.word_timings, local_src) # same algorithm as today
```

- `seg.speed` is the generation's `playback_speed` (speed changes restart; §6).
- `seg.src_offset` = source-seconds already skipped (0 unless resumed mid-sentence; §9.3).
- `seg.out_duration` grows as bytes are written; measured as
  `bytes_written_for_seg / BYTES_PER_SEC`. Correctness does **not** depend on
  `ffprobe` (this also removes the P0-4 "duration None" dependency, §7.4).
- Answer to "what does duration mean post-atempo":
  `out_duration = src_duration / speed` and `speech_duration`/`word_timings`
  remain **source-domain**; conversion happens only in `local_src`.
- **Estimated schedules after a trailing trim (§7.3):** the fallback estimator
  spreads its schedule over the whole *untrimmed* clip, so a trimmed decode
  must query it at a proportionally later source time:
  `schedule_src = local_src * schedule_end / produced_end` with
  `produced_end = src_offset + out_duration * speed` and `schedule_end` the
  schedule's last usable `end` (`timing_calculator.timing_schedule_end`).
  This is `timing_calculator.estimated_schedule_scale()`; it applies only to
  `timings_source == "estimated"`, only with trim enabled, only to a *closed*
  segment (`out_duration` of an open segment is the writer's head), and only
  when the factor is `> 1`.  Engine boundaries and unknown provenance are used
  unchanged.  `schedule_end` (not `src_duration`) is the anchor so a stale
  cached sidecar whose schedule claims more audio than the file has still
  reaches its own final word at the audible end instead of stranding it past
  the produced clip.
- Answer to "when does `_new_sentence_started` fire relative to audible onset":
  it is **retired as an anchor**. The visible sentence advances at
  `P(t) >= seg.out_start` (audible onset), computed by `_word_update_loop`
  polling `SinkClock`; there is no dispatch-time event to mis-time.

### 4.4 Word index algorithm (replaces `reader.py:1155-1223`)
Given `seg.word_timings` (source-domain, already continuity-adjusted by
`timing_calculator`) and `seg.word_mapping`:
1. If `local_src` falls in `[start_i, end_i)` → TTS word `i`.
2. Else if `local_src >= max_end` (and `local_out < out_duration`) → hold last word.
3. Map TTS word `i` through `word_mapping`; if several originals map to `i`,
   subdivide `[start_i,end_i)` equally (existing behavior, `reader.py:1189-1202`).
4. If no `word_timings` → equal split `time_per_word = src_duration/num_words`
   (existing fallback, `reader.py:1220-1223`).  This branch is **not** rescaled:
   without a schedule there is nothing to map onto the trimmed span, and the
   closed-segment final hold still shows the last word.
5. If the current segment is a silence segment → clear highlight (`ui_word_idx`
   left at last value; do not advance position into a silence segment's words).
6. **Estimated schedule after a trailing trim (§7.3):** when
   `seg.timings_source == "estimated"`, trim is enabled and the segment is
   closed, `local_src` is replaced by
   `local_src * schedule_end / produced_end` before the lookup
   (`timing_calculator.estimated_schedule_scale`, §4.3).  Engine boundaries and
   unknown provenance are never rescaled; a resumed segment needs no special
   case because `src_offset` is already part of `local_src`.
7. **Monotonic display:** the reader walks at most one word per 20 Hz tick
   toward the mapped index (`reader._MAX_WORD_STEPS_PER_UPDATE`) and never
   steps backwards.  The correction only becomes computable when the writer
   closes the segment, so its first application can jump the mapped index
   forward; the per-tick cap spreads that catch-up over successive ticks
   without skipping words.  The number of words advanced is monotonic, so the
   highlight never regresses.  Once a closed segment's produced output is
   exhausted (`local_out >= out_duration`) the final displayed word is held, a
   hard requirement (§7.3).

### 4.5 Calibration of `SINK_LEAD` — and the `SINK_PRIME_MS` disambiguation (G2)

> **`SINK_PRIME_MS` vs the `SINK_LEAD` anchor.** `SINK_PRIME_MS = 150` is **only a
> buffering watermark** that gates the `PRIMING → PLAYING` transition (the writer has
> queued at least 150 ms of PCM in the pipe); it performs **no sleep**, and the
> audible anchor remains `t_play_start = t_first_write + SINK_LEAD` (250 ms = 150 ms
> prime + 100 ms device latency), i.e. the anchor stays pinned at **first-write +
> `SINK_LEAD`** regardless of how long PRIMING took.

- Default `SINK_LEAD_MS = 250` (`= SINK_PRIME_MS(150) + SINK_DEVICE_LATENCY_MS(100)`),
  overridable via `LUE_SINK_LEAD_MS`. (The two constants are added once to form `LEAD`;
  `SINK_PRIME_MS` is not applied a second time anywhere.)
- Measured end-to-end by the harness (§14): emit a leading impulse fixture, timestamp
  first write `t_first_write`, detect audible onset `t_audible` with the timestamping
  sink, `SINK_LEAD = t_audible - t_first_write`; assert `|SINK_LEAD - configured| <= 120 ms`.
- `t_audible` is a **normative** output of the fake/timestamping sink (§14.2): the
  monotonic time at which it first makes the leading sample available for playback.
  Because `t_audible` is produced by our own sink model, `SINK_LEAD` measurement is
  exact and device-independent.
- If `SINK_LEAD` cannot be measured (no device / no fake sink), the **configured**
  value is used. The real-`ffplay`+`SDL_AUDIODRIVER=dummy` run is a command-line
  smoke test only and is **not** used for `SINK_LEAD` assertions.

---

## 5. P0-2 — Generation token & restart protocol

### 5.1 Token lifecycle
- `reader.audio_generation: int` starts at 0; incremented on **every** teardown.
- `reader.sink_clock`, `reader.segment_table` are rebuilt per generation and tagged.
- Each loop captures `gen = reader.audio_generation` at spawn and re-checks at the
  top of every iteration and after every `await`:
  `if gen != reader.audio_generation: return`.
- `_word_update_loop` ignores segments with `generation != reader.audio_generation`.
- All async cancellation is wrapped to tolerate `CancelledError`/`TimeoutError`.

### 5.2 Teardown / restart primitive (single source of truth)
`stop_and_clear_audio(reader)` (replaces `audio.py:41-94`) runs these steps **in order**;
`_restart_audio_after_navigation`, `_handle_pause_toggle`, `_switch_book`, `_shutdown`
all call it:

```
 1. reader.audio_generation += 1                      # invalidate everything
 2. cancel + await producer_task                      # bounded 1.0 s
 3. cancel + await writer_task                         # may be inside drain(); CancelledError ok
 4. cancel + await all decoder tasks                   # normally EMPTY — see note below
 5. sink.close_stdin()                                 # tolerate BrokenPipe/ConnectionReset
 6. sink.terminate(); wait 0.5 s; if alive sink.kill(); wait 0.2 s
 7. cancel + await player_task (supervisor)            # usually already returned via proc.wait
 8. drain decode_queue and legacy audio_queue (get_nowait + task_done)
 9. reset: sink=None, sink_clock=None, table.clear(), producer/player/writer=None,
          playback_finished_event.clear()
    (the next start spawns a fresh sink, which creates a fresh stdin pipe; the
     PCM pipe is never reused across generations)
10. best-effort delete session temp dir (§9.4)
```

> **Step 4 note (G5a — decoder tasks are inline).** On the persistent-sink path the
> decoder runs **inline inside `writer_task`** (it `await`s the per-sentence ffmpeg
> process and consumes its stdout; it never spawns a detached background decode task).
> `decoder_tasks` is therefore **empty** for the persistent path; the list exists for
> the legacy path and for any future concurrent decode. Teardown still cancels/awaits
> any tasks present so the invariant holds either way.

Ordering rationale: cancel writers **before** closing stdin (so a blocked `drain()`
is unwound), kill the sink **before** cancelling its supervisor (so `proc.wait()`
returns and the supervisor exits), and close stdin **before** SIGTERM (so a healthy
sink flushes and `-autoexit` can exit on EOF).

### 5.3 In-flight pipe bytes / error handling
- Writer catches `BrokenPipeError`, `ConnectionResetError`, `ConnectionAbortedError`
  around every `write()`/`drain()`; on any, it stops writing and returns (teardown
  owns cleanup). It never retries against a dead pipe.
- `drain()` is wrapped with `SINK_WRITE_TIMEOUT_S = 5.0`; on timeout → treat as
  stalled sink, abort writer, and request restart (never hang).
- ffplay early-exit: if `sink.proc.returncode is not None` while the writer still has
  data, the writer aborts; the supervisor sets `playback_finished_event` with a
  warning and (if not an intended EOF) posts a restart.
- Decoder failure: see §7.5.

### 5.4 Interaction with existing call sites
- `_restart_audio_after_navigation` (`reader.py:955-973`): keep `audio_restart_lock`;
  inside, call `stop_and_clear_audio` then `play_from_current_position`.
- `_kill_audio_immediately` (`input_handler.py:296-307`): rewrite (§9.2, G3). It runs
  synchronously in the **stdin reader callback on the event-loop thread** (there is no
  separate input thread), so it may not `await` or block; it **bumps the
  token and kills by PID** and does nothing else. The follow-up navigation command
  performs the full 10-step teardown **under `audio_restart_lock` on the event loop**,
  which owns fd close and process reaping.
- `_handle_pause_toggle` (`reader.py:1073-1089`): acquires `pause_toggle_lock`, then
  `audio_restart_lock`, then `stop_and_clear_audio`; snapshots position for resume (§9.3).
- `_shutdown` (`reader.py:1235-1256`): add `writer_task`, `sink`, and any `decoder`
  to the cleanup; call `stop_and_clear_audio`; then existing UI/terminal restore.
- `_switch_book` (`reader.py:101-107`): `stop_and_clear_audio` already bumps the token
  and resets the clock/table; additionally reset `playback_finished_event`.
- `finish` (`reader.py:1492-1496`): semantics below.
- **Lock order (mandatory):** `pause_toggle_lock` → `audio_restart_lock`. No path takes
  them in the reverse order.

### 5.5 `finish` / bytes-written vs bytes-played
- Producer hits end-of-book → puts `EOF_SENTINEL` on `decode_queue`.
- Writer finishes the current job, flushes remaining buffered PCM, then
  `sink.close_stdin()`.
- ffplay `-autoexit` plays out the remaining buffered PCM and exits at EOF.
- Supervisor (`player_task`) does `await sink.wait()`; only **then** sets
  `playback_finished_event`. This event therefore means *bytes played*, not
  *bytes written*.
- `finish` handler:
  ```
  if player_task and not done: await playback_finished_event.wait()
  await audio_queue.join()          # legacy drain, no-op in sink mode
  break
  ```
- If the sink does not exit within `SINK_EOF_TIMEOUT_S = 3.0` after `close_stdin`,
  SIGTERM→KILL and set the event with a warning (bounded failure, never a hang).
- `playback_finished_event` is **cleared** at every generation start (fixes the
  current latent bug where it is never cleared after the first finish).

### 5.6 Pipeline state machine (text)

```
                 (re)start()
   IDLE ─────────────────────────────▶ PRIMING
    ▲                                    │  sink spawned; writer fills
    │                                    │  SINK_PRIME_MS before anchor
    │        resume()                    ▼
    │   ┌─────────── PAUSED ◀── PLAYING ──┐
    │   │            │  ▲        │  │    │
    │   │   stop     │  │ resume │  │ starvation detected
    │   │            ▼  │        │  ▼
    │   │          (teardown)    │  PADDING (silence inserted; stays PLAYING)
    │   │                       EOF_SENTINEL
    │   │                        │
    │   └────────────────────────┼──────▶ DRAINING
    │                            │          │ stdin closed; sink drains
    │                            │          ▼
    └────────── NAV/QUIT ◀──── RESTARTING ◀─ FINISHED (event set)

 Rows: IDLE, PRIMING, PLAYING, PADDING(a substate of PLAYING), PAUSED,
       DRAINING, FINISHED, RESTARTING.  Any state → RESTARTING on nav/pause/seek/
       speed-change/book-switch; RESTARTING → PRIMING or IDLE.
```

| From | To | Trigger | Guard/action |
|------|----|---------|--------------|
| IDLE | PRIMING | `play_from_current_position` | gen stable; sink spawn ok (§3.1) |
| PRIMING | PLAYING | first PCM written + `SINK_PRIME_MS` watermark (no sleep) | `anchor(t_first_write)`; `t_play_start = t_first_write + SINK_LEAD` |
| PLAYING | PADDING | PCM ring < `PCM_LOW_WATER_MS` and producer idle | append silence seg |
| PADDING | PLAYING | next DecodeJob decoded | close silence seg |
| PLAYING/PADDING | DRAINING | `EOF_SENTINEL` | writer flush + close stdin |
| DRAINING | FINISHED | `sink.wait()` returns | `playback_finished_event.set()` |
| PLAYING | PAUSED | `pause` | snapshot P; stop sink |
| PAUSED | PRIMING | `pause` again | resume with `src_offset` |
| any | RESTARTING | nav/seek/speed/book | `gen += 1`; teardown |
| RESTARTING | PRIMING/IDLE | teardown done | if not paused: start |
| any | IDLE | `_shutdown` | teardown; no restart |

### 5.7 Restart budget and fail-open

A sink that exits before `EOF_SENTINEL` is a real fault, so §5.2 restarts the
generation.  Restarting is not free: every generation re-runs TTS for the
sentences it reaches, so a permanent fault (wrong device, ffmpeg that always
crashes) would loop kill→restart forever and burn CPU and provider quota.

`_sink_supervisor` therefore consults a per-reader sliding-window budget before
each restart (`audio._sink_restart_budget`):

| Knob | Default | Meaning |
|------|---------|---------|
| `SINK_RESTART_MAX` | `3` | attempts allowed inside one window |
| `SINK_RESTART_WINDOW_S` | `60.0` | sliding window length |
| `SINK_RESTART_BACKOFF_S` | `0.25` | first backoff, doubled per attempt |
| `SINK_RESTART_BACKOFF_MAX_S` | `5.0` | backoff ceiling |

- Backoff is `min(SINK_RESTART_BACKOFF_S * 2**attempt, SINK_RESTART_BACKOFF_MAX_S)`
  and is awaited by `_restart_sink_with_backoff` before it touches the reader, so
  a navigation during the wait cancels the restart instead of resurrecting a
  dead generation (`gen` is re-checked after the sleep).
- Exhausting the budget calls `_fail_open_to_legacy`, which sets the sticky
  `reader.sink_disabled` flag, clears the dead generation's clock/table/cached
  segment (§5.2), tells the user once, and restarts through the normal path.
- `play_from_current_position` routes on
  `config.USE_PERSISTENT_SINK and not reader.sink_disabled`, so the fallback
  holds for the rest of the session even though the config flag stays true.
  `_word_update_loop` applies the same guard to the highlight source.

---

## 6. P0-3 — Speed and `atempo`

### 6.1 Placement (decision)
Apply speed **decode-side** in the per-sentence ffmpeg transcode, so the sink always
receives nominal-rate PCM and needs no reconfiguration on speed change. The sink argv
has no `-af` (§3.1); only the *legacy* per-file path (`--legacy-audio`) still applies
`atempo` in its per-sentence `ffplay` command (`audio.py`), which is why T15 keeps it
working.

### 6.2 Filter chain (exact order, exact string)
```
-filter:a "<atempo_chain>aresample=48000,aformat=sample_fmts=s16:channel_layouts=stereo"
```
- `<atempo_chain>` already ends with a comma when non-empty and is the empty string
  at speed 1.0, so the concatenation yields a valid filtergraph (no leading/double
  comma); this is the same template as §7.2.
- `atempo` first (source sample-rate domain; preserves pitch), then `aresample`
  (to sink rate, band-limited), then `aformat` (s16 + stereo).
- `atempo_chain` construction (speed `s` already clamped):
  ```
  if s == 1.0:  chain = ""            # omit atempo entirely
  else:
      parts = []; r = s
      while r > 2.0: parts.append("atempo=2.0"); r /= 2.0
      while r < 0.5: parts.append("atempo=0.5"); r /= 0.5
      if abs(r - 1.0) > 1e-4: parts.append(f"atempo={r:.4f}")
      chain = ",".join(parts) + ","
  ```
- With `SPEED_MAX = 4.0`, the worst chain is `atempo=2.0,atempo=2.0,`.

### 6.3 Clamp & validation
- `SPEED_MIN = 0.5`, `SPEED_MAX = 4.0`, `SPEED_STEP = 0.1`, default `1.0`.
- CLI `--speed` (`__main__.py:200-206, 311-312`): if outside `[SPEED_MIN, SPEED_MAX]`
  → print error and `sys.exit(2)` (strict), *before* constructing the reader.
- Runtime `_increase_speed`/`_decrease_speed` (`reader.py:689-718`) — **G4 migration**:
  the current implementation builds
  `speed_levels = [round(i * 0.1, 1) for i in range(10, 31)]` (only **1.0–3.0** in 0.1
  steps) and `_decrease_speed` refuses to go below 1.0 (docstring "limited to not go
  below 1.0x"). Replace with the shared grid:
  - levels = `{SPEED_MIN + k * SPEED_STEP : k = 0..N}`, i.e. **0.5 … 4.0** in 0.1 steps;
  - locate the current level on that grid; if `playback_speed` is off-grid (e.g. a
    resumed/legacy value such as 3.5 stored from an older run), **snap to the nearest
    level** before stepping (the current `current_index = 0` default is a bug and must
    not be carried over);
  - `_increase_speed` steps +`SPEED_STEP` and clamps to `SPEED_MAX`;
    `_decrease_speed` steps −`SPEED_STEP` and clamps to `SPEED_MIN` (the "not below
    1.0x" restriction and its docstring are removed);
  - both return changed/moved via the existing bool; **restart only if the clamped
    value actually changed** (speed changes take effect by restart, §6.4 / §6.1).
- Speed changes take effect by **restart** from the current sentence start, so all
  segments in a generation share one `speed`; `SinkClock` never sees a mixed tempo.

### 6.4 Relationship to overlap (P1-1)
Crossfade is removed (ADR-1), so there is no "does L scale with speed?" ambiguity.
`SINK_LEAD` is wall-clock/device and speed-independent; `seg.speed` is applied only
in the source↔output mapping. The `atempo` value is computed once per generation from
the clamped speed.

---

## 7. P0-4 — Decode / resample / trim correctness

### 7.1 Provider output facts (as implemented)
| Provider | `output_format` | Source rate | Notes |
|----------|-----------------|-------------|-------|
| kokoro | `wav` | 24000 Hz mono | `soundfile` write, PCM |
| edge | `mp3` | ~24000 Hz mono | MP3 has encoder delay/padding |
| openai | `mp3` | 24000 Hz mono | `response_format="mp3"` |
| gtts | `mp3` | ~24000 Hz mono | MP3 (`lue/tts/gtts_tts.py`) |
| capcut | `mp3` | unknown | validated by `_looks_like_mp3` in `lue/tts/capcut_tts.py`; source provider exists on this branch, only its audio fixture is optional (§14.1) |

The decoder must accept both WAV and MP3 and arbitrary source rates.

### 7.2 Exact decode command (per sentence)
```
ffmpeg -nostdin -hide_banner -loglevel error \
  -i <src_file> -map 0:a:0 \
  -filter:a "<atempo_chain>aresample=48000,aformat=sample_fmts=s16:channel_layouts=stereo" \
    # <atempo_chain> already ends in a comma when non-empty, and is the empty
    # string at speed 1.0, so the concatenation yields a valid filtergraph.
  -ar 48000 -ch_layout stereo -f s16le pipe:1
```
- `-nostdin` **on ffmpeg** (the decoder): never let ffmpeg read the application's
  terminal stdin. (Contrast §3.1: ffplay must *not* get `-nostdin`, because it uses
  stdin as its media input.)
- `-map 0:a:0`: first audio stream; a missing audio stream is a decode failure (§7.5).
- `-f s16le pipe:1`: raw PCM on stdout, read as an async stream, chunked at
  `WRITER_CHUNK_MS`.
- WAV (24 kHz mono) and MP3 (any rate) both pass through the same chain.
- Resume mid-sentence adds `-ss <src_offset>` **before** `-i` (input seek; §9.3).

### 7.3 Trim policy
- **No `silenceremove` by default.** It is opt-in only (`--trim-silence`, default
  off) because of clipping/over-trim risk.
- When enabled the trim is **suffix-only**: the chain is
  `areverse,silenceremove=start_periods=1:start_duration=0:start_threshold=-60dB:start_silence=0.20:detection=rms:window=0.005,areverse`
  and runs in the source domain **before** `atempo`. It deliberately contains no
  `stop_periods` stage, so leading silence and internal pauses are preserved. Any
  earlier deletion would invalidate the affine output → source time map used by
  word highlighting and pause/resume (§4.3, §9.3). `start_duration=0` avoids
  eating a short terminal word; 200 ms of trailing silence is kept for
  `atempo` look-ahead and for an end-of-sentence seek target.
  `trim_filter_deletes_only_suffix()` asserts this invariant at import time and
  is exercised by the regression tests.
- **Latency trade-off (user-visible):** suffix-only trimming needs
  `areverse`, which cannot emit a frame until it has consumed the whole input.
  Each sentence clip is therefore fully decoded and buffered before its first
  sample is written to the sink. With `--trim-silence` playback is **not
  streamed**: first audio starts later and sentence boundaries can underrun
  (short silence pads), especially on slow hardware or with long clips.
  Documented in `lue/audio_sink.py`, `lue/config.py`, the CLI help and the
  README; the flag stays off by default.
- **Zero-byte result after trimming:** a resume snapshot can land in the
  trailing silence that the filter removes. The decoder then exits cleanly
  (`rc == 0`) with zero bytes; this is treated as a fully-trimmed sentence, not
  a decode failure. The zero-length segment is left in the table so the
  timeline stays monotonic; there is no retry and no error-silence padding
  (§7.5). `SegmentTable.find()` skips zero-length rows, so such a segment can
  never become the active highlight row or the pause snapshot target, and a
  pause at the produced end of a closed segment advances to the next sentence
  instead of seeking back into the removed tail.
- **Estimated timings and the trimmed tail (corrected):** the fallback
  word-timing estimator spreads its schedule over the full *untrimmed* file
  duration. After a trailing trim the audible audio ends earlier, so without a
  correction an estimated schedule lags mid-sentence and its last words are
  unreachable. Segments now record `timings_source`, and the reader rescales
  only a schedule known to be synthetic (`"estimated"`), only when trim ran,
  only for a closed segment and only when the produced clip ends before the
  schedule does (§4.3, §4.4). The anchor is the schedule's own end, so the
  final word arrives at the audible end even when a stale cached sidecar's
  schedule claims more audio than the measured file. Engine word timings and
  payloads of unknown provenance are never rescaled; they already point at the
  audible words. The usual per-tick smoothing guarantees no word is skipped
  when the correction first applies at the open → closed transition, and the
  closed-segment end hold still guarantees the final word (spec §7.3, tests in
  `tests/test_audio_sink_trim.py`).
- MP3 encoder delay/padding adds ≈ 20–100 ms of near-silence; accepted, not trimmed.
- Leading silence in TTS output is accepted; concatenation keeps it gapless.

### 7.4 Duration derivation (removes the `duration is None` skip)
- **Remove** `if duration is None or duration <= 0: task_done(); continue`
  (`audio.py:262-264`). A sentence is never silently dropped at the player.
- Authoritative duration is byte-derived at the writer:
  `out_duration = written_bytes_for_segment / BYTES_PER_SEC`.
- `src_duration = out_duration * speed`; `word_timings` are source-domain and used
  directly in `local_src`.
- `get_audio_duration` (`audio.py:98-105`) is retained for **logging/validation only**
  (e.g., detect padding vs speech); a `None` result no longer affects playback.
- Fallbacks when there are no `word_timings`: use `src_duration` for equal-split
  highlight; if `src_duration` is 0/unknown, skip highlight for that sentence but
  still play it.

### 7.5 Decode-failure fallback
1. ffmpeg non-zero exit, or zero bytes produced, or `BrokenPipe` while decoding:
   retry once with the same command. **Exception:** with `TRIM_SILENCE` enabled,
   a clean exit (`rc == 0`) that produces zero bytes is a successfully trimmed
   suffix (§7.3), not a failure: skip the retry and the error silence.
2. Second failure → log `ERROR`, emit `DECODE_FAIL_SILENCE_MS = 500` ms of silence as
   a silence segment (keeps the timeline continuous and the sink alive), record the
   sentence as failed, and let the producer advance position normally.
3. Only if the writer itself is being torn down do we abort (generation check).

---

## 8. P0-5 — Flow control: starvation, underrun, backpressure

### 8.1 Bounds are byte/ms-based, not item-count
- `MAX_QUEUE_SIZE = 4` **items** is replaced by two limits:
  - `MAX_QUEUED_SENTENCES = 8` (hard cap; bounds restart latency and memory).
  - `PCM_RING_MAX_MS = 2000` → `PCM_RING_MAX_BYTES = 384000` (decoded PCM between
    producer/writer and the pipe).
- Pipe is 64 KB (0.341 s at 192000 B/s); `PCM_RING_MAX_MS` is deliberately ≥ 2× pipe
  so a burst decode can keep the pipe full while the sink drains.

### 8.2 Writer protocol
- Writer consumes DecodeJobs, runs ffmpeg, and writes output in
  `WRITER_CHUNK_MS = 20` ms chunks (3840 B) to `sink.stdin`.
- Pacing: after each chunk the writer ensures it has written at most
  `PCM_RING_MAX_MS` ahead of `P(t)`; it awaits `drain()` when the pipe is full.
- **Starvation/underrun handling = silence-pad, never starve:**
  - Low-water trigger: when the ready PCM < `PCM_LOW_WATER_MS = 300` and no DecodeJob
    output is immediately available, append a silence segment of
    `UNDERRUN_PAD_MS = 100` ms and write its bytes.
  - A single starvation episode is capped at `MAX_UNDERRUN_PAD_MS = 2000`; if exceeded,
    log a `WARNING` and continue padding (never crash). Total padded silence per
    episode is recorded for verification.
  - Why this beats "let it underrun": `P(t)` stays consistent (silence is content),
    the sink never exits early, and word mapping skips the silence segment cleanly.
- Backpressure: when `drain()` blocks, the writer stops reading ffmpeg stdout, ffmpeg
  blocks on write, and the producer blocks on `MAX_QUEUED_SENTENCES`/ring estimate.
  Deadlock is impossible because the sink always consumes; if it dies, `drain()`
  raises `BrokenPipe` and the writer aborts (§5.3).

### 8.3 EOF / flush on sentinel
- Producer end-of-book (or graceful error stop) puts `EOF_SENTINEL` on `decode_queue`.
- Writer: finish current job → flush buffered PCM → `sink.close_stdin()` →
  `await sink.stdin.wait_closed()` (tolerate errors).
- No `None` ever shares the PCM queue with bytes; the sentinel is a distinct object on
  the job queue, preserving ordering.

### 8.4 Bounded everywhere
| Operation | Bound |
|-----------|-------|
| `sink.stdin.drain()` | `SINK_WRITE_TIMEOUT_S = 5.0` |
| `sink.terminate()→wait` | `SINK_TERM_TIMEOUT_S = 0.5` |
| `sink.kill()→wait` | `SINK_KILL_TIMEOUT_S = 0.2` |
| post-EOF sink exit | `SINK_EOF_TIMEOUT_S = 3.0` |
| task cancel/join | `TASK_CANCEL_TIMEOUT_S = 1.0` |
| decoder terminate | `DECODE_TERM_TIMEOUT_S = 0.3` |

---

## 9. P1 resolutions

### 9.1 P1-1 — overlap clamp contradiction
- **Decision:** remove audio overlap/crossfade entirely (ADR-1). The persistent sink is
  gapless by concatenation; overlap was only a hack for per-file process gaps.
- Migrate: `config.OVERLAP_SECONDS` → deprecated alias of `SENTENCE_GAP_SECONDS = 0.0`
  (silence inserted between sentences; default 0). `TTS_OVERLAP_SECONDS`
  (`config.py:27-30`, kokoro 0.6 / gtts 0.1) is deprecated and ignored; a one-time
  `WARNING` is logged if non-empty.
- `TTSBase.get_overlap_seconds` (`lue/tts/base.py`) returns `None`;
  `GTTTTS.get_overlap_seconds` (`lue/tts/gtts_tts.py`) returns `None`.
- `tests/test_gtts_tts.py` asserts `is None` (and a new test asserts the deprecation warning).
- No clamp range `[150,250] ms` exists in v3; this removes the contradiction.

### 9.2 P1-2 / G3 — `pkill` scoping and `_kill_audio_immediately` safety
- Remove `pkill -f ffplay` (`input_handler.py:304`) and `pkill -9 -f 'ffplay.*buffer_'`
  (`audio.py:67`).
- Kill by tracked PID only: `os.kill(sink.pid, SIGKILL)` / `os.kill(decoder.pid, SIGKILL)`,
  tolerating `ProcessLookupError`.
- Fallback (only if a PID is unknown) uses the app-scoped tag: the sink is launched with
  `-window_title lue-audio-sink-<pid>-<gen>` (§3.1) and `pkill -f 'lue-audio-sink-'`;
  this never matches unrelated ffplay processes.
- **`_kill_audio_immediately` (G3) is safe because it is a synchronous, non-blocking
  callback.** It is reached from the stdin reader registered with
  `loop.add_reader(sys.stdin.fileno(), input_handler.process_input, reader)` inside
  `reader.run`, so it executes on the **event-loop thread** — there is no separate raw-key
  input thread. What constrains it is that the callback cannot `await`: it must not block,
  and it must not start or join the async teardown from inside the callback (teardown owns
  StreamWriter/Queue/Task lifecycles). **Preferred implementation:**
  ```python
  def _kill_audio_immediately(reader):
      reader.audio_generation += 1          # plain int assign
      sink = reader.sink
      if sink is not None and sink.pid:
          try: os.kill(sink.pid, signal.SIGKILL)
          except (ProcessLookupError, AttributeError): pass
      # Do NOT close stdin / reap here — the 10-step teardown owns fd close.
  ```
  i.e. it **only kills by PID and bumps the token**; the follow-up navigation command
  posts a command, and `stop_and_clear_audio` runs on the loop (steps 5–6) under
  `audio_restart_lock`, which closes the StreamWriter fd and reaps the process. The token
  bump makes `writer_task` abort at its next generation check, so no further bytes are
  written in the meantime.
- **Alternative (only if immediate fd closure is truly required):**
  `reader.loop.call_soon(reader.sink.close_stdin)` after the token bump and SIGKILL;
  teardown still runs afterward. The former is preferred because it keeps a single
  writer/owner of the fd and avoids any close/suspend race with `writer_task`.
- Rejected: any `subprocess.run(...)` / `pkill` in the reader callback (blocks the event
  loop, races teardown), and closing the `StreamWriter` directly from the callback
  (`writer_task` is the sole owner, §3.1; a close racing its `drain()` is undefined).

### 9.3 P1-3 — pause overshoot
- Overshoot in the current design comes from `await asyncio.sleep(actual_duration - overlap)`
  (`audio.py:350`) continuing across a pause/seek, plus dispatch-time anchoring.
- v3 removes per-sentence sleeps; playback timing is owned by the sink. Pause:
  1. On `pause`, snapshot `P_p = sink_clock.position(now)` and locate `seg = table.find(P_p)`.
  2. `resume_src = seg.src_offset + (P_p - seg.out_start) * seg.speed`.
  3. If `seg.is_silence` or `resume_src >= seg.src_duration - 0.05` → resume at the next
     sentence start (`resume_src = 0`, advance position).
  4. Persist `reader._resume = (pos, resume_src)`; teardown (`stop_and_clear_audio`).
  5. On resume, `play_from_current_position` starts decode with `-ss resume_src`, sets
     `seg.src_offset = resume_src`, `out_start = 0`, `anchor(now)` — highlight is exact.
- Pause latency budget: `PAUSE_MAX_LATENCY_MS = 150` (one `WRITER_CHUNK_MS` + kill).
  Verification asserts pause/resume position error `<= 1 word`.

### 9.4 P1-4 — temp file lifecycle
- Remove rotating `AUDIO_BUFFERS = buffer_0..5` (`config.py:107`) and their reuse.
- New per-generation session dir:
  `AUDIO_TMP_DIR = user_cache_dir("lue")/session-<pid>-<gen>/`.
- Each sentence writes `seg_<seq>.<fmt>` there; the writer deletes the file
  immediately after its decode completes (in `finally`), tolerating `OSError`.
- `stop_and_clear_audio` step 10 deletes the session dir (best-effort, retry 5×).
- `_shutdown` deletes the session dir too. Startup sweeps stale
  `session-*-*` dirs older than `AUDIO_TMP_MAX_AGE_S = 3600`.
- Provider warm-up files (`.warmup_*`) are unchanged.

### 9.5 P1-5 — migration/rollback flag
- `config.USE_PERSISTENT_SINK` (env `LUE_PERSISTENT_SINK`, default `1`).
- CLI `--legacy-audio` forces `USE_PERSISTENT_SINK = False`.
- Legacy path = the existing per-file `_producer_loop`/`_player_loop`, preserved behind
  the flag for one release; both paths share `stop_and_clear_audio` and state names.
- Telemetry/log line at startup states which path is active.

---

## 10. Full state inventory (v3)

| State | Type | Init | Owner | Set/used by | Cleared/teardown |
|-------|------|------|-------|-------------|------------------|
| `running` | bool | True | main | loops | `_shutdown` |
| `is_paused` | bool | False | main | pause handler | — |
| `playback_speed` | float | 1.0 | main | speed handlers | reset? no |
| `audio_generation` | int | 0 | main | every teardown; loops; stdin reader callback (§9.2) | never (monotonic) |
| `producer_task` | Task\|None | None | pipeline | `play_from_current_position` | teardown step 2 |
| `player_task` | Task\|None | None | pipeline | sink supervisor | teardown step 7 |
| `writer_task` | Task\|None | None | pipeline | feeds sink; **sole stdin owner (§3.1)** | teardown step 3 |
| `decoder_tasks` | list[Task] | [] | pipeline | transient decode; **empty on sink path (§5.2 note)** | teardown step 4 |
| `sink` (SinkProcess) | obj\|None | None | pipeline | writer/teardown | teardown step 6/9 |
| `sink_clock` | SinkClock\|None | None | pipeline | `_word_update_loop` | step 9 |
| `segment_table` | SegmentTable | empty | pipeline | writer/word loop | step 9 |
| `decode_queue` | Queue | empty | pipeline | producer→writer | step 8 |
| `audio_queue` (legacy) | Queue | empty | legacy | legacy player | step 8 |
| `playback_finished_event` | Event | clear | pipeline | player supervisor | cleared step 9 + at start |
| `audio_restart_lock` | Lock | — | main | nav/pause/restart | never |
| `pause_toggle_lock` | Lock | — | main | pause handler | never |
| `current_pause_toggle_task` | Task\|None | None | main | pause handler | `_shutdown`, next toggle |
| `pending_restart_task` | Task\|None | None | main | nav | `_shutdown` |
| `active_playback_tasks` (legacy) | list | [] | legacy | legacy player | legacy |
| `playback_processes` (legacy) | list | [] | legacy | legacy kill | legacy |
| `ui_word_idx` | int | 0 | UI | word loop | on new segment |
| `current_sentence_words` | list\|None | None | word loop | word loop | per segment |
| `current_sentence_duration` | float\|None | None | word loop | word loop | per segment |
| `current_word_timings` | list\|None | None | word loop | word loop | per segment |
| `current_word_mapping` | list\|None | None | word loop | word loop | per segment |
| `current_word_start_time` | float | — | **retired** | — | replaced by `SinkClock` |
| `_resume` | tuple\|None | None | main | pause/resume | consumed |

Prior inventory omissions (now explicit): `producer_task`, `player_task`,
`playback_finished_event`, `pause_toggle_lock`, `current_pause_toggle_task`.

---

## 11. Config constants (values)

```python
# ── Persistent sink ─────────────────────────────────────────────
AUDIO_SINK_RATE          = 48000
AUDIO_SINK_CHANNELS      = 2
AUDIO_SINK_SAMPLE_FMT    = "s16le"
BYTES_PER_SEC            = 48000 * 2 * 2          # 192000
SINK_PRIME_MS            = 150                    # buffering watermark ONLY; no sleep (§4.5)
SINK_DEVICE_LATENCY_MS   = 100
SINK_LEAD_MS             = 250                    # env LUE_SINK_LEAD_MS; measured §4.5
SINK_LEAD                = SINK_LEAD_MS / 1000.0
SINK_WRITE_TIMEOUT_S     = 5.0
SINK_TERM_TIMEOUT_S      = 0.5
SINK_KILL_TIMEOUT_S      = 0.2
SINK_EOF_TIMEOUT_S       = 3.0
WRITER_CHUNK_MS          = 20                     # 3840 B/chunk
PCM_RING_MAX_MS          = 2000                   # 384000 B
PCM_LOW_WATER_MS         = 300
UNDERRUN_PAD_MS          = 100
MAX_UNDERRUN_PAD_MS      = 2000
MAX_QUEUED_SENTENCES     = 8
DECODE_FAIL_SILENCE_MS   = 500
DECODE_TERM_TIMEOUT_S    = 0.3
TASK_CANCEL_TIMEOUT_S    = 1.0

# ── Speed ───────────────────────────────────────────────────────
SPEED_MIN   = 0.5
SPEED_MAX   = 4.0
SPEED_STEP  = 0.1
DEFAULT_SPEED = 1.0

# ── Sentences / overlap (P1-1) ──────────────────────────────────
SENTENCE_GAP_SECONDS = 0.0
OVERLAP_SECONDS      = 0.0    # DEPRECATED alias; kept for config compat
TTS_OVERLAP_SECONDS  = {}     # DEPRECATED; values ignored + warning

# ── Temp lifecycle (P1-4) ───────────────────────────────────────
AUDIO_TMP_ROOT   = user_cache_dir("lue")
AUDIO_TMP_MAX_AGE_S = 3600

# ── Migration flag (P1-5) ───────────────────────────────────────
USE_PERSISTENT_SINK = env LUE_PERSISTENT_SINK (default 1)
```

---

## 12. CLI validation rules

| Flag | Rule | On violation |
|------|------|--------------|
| `--speed/-s` | parse float; require `SPEED_MIN <= v <= SPEED_MAX` | error message + `exit(2)` |
| `--over/-o` | **deprecated**; `type=float` (argparse coerces a numeric string and itself errors on a non-numeric one); the parsed value is **coerced to float and then ignored** — do not assign `config.OVERLAP_SECONDS` (`__main__.py:241-242`) and do not pass `overlap=` to `Lue(...)` (`__main__.py:310`); emit one warning "crossfade removed; --over ignored". No range validation (any supplied value is discarded). | warn, continue (value discarded) |
| `--tts` | unchanged choices; `none` disables | argparse |
| `--legacy-audio` | new flag → `USE_PERSISTENT_SINK=False` | — |
| `--trim-silence` | new flag → enable conservative silenceremove (§7.3) | — |
| runtime `,`/`.` | step on the `SPEED_MIN..SPEED_MAX` grid; clamp; restart only if changed (§6.3) | clamp |

Validation runs before `Lue(...)` is constructed and before `reader.playback_speed`
is assigned (`__main__.py:310-312`), so an invalid speed can never reach the atempo
builder.

---

## 13. File-level migration inventory

| File | Location | Change |
|------|----------|--------|
| `lue/audio.py` | `_producer_loop` (legacy) 129-235 | Sink path replaced by `_producer_loop_sink` (emits `DecodeJob`); the legacy producer is preserved behind `--legacy-audio` via `tts_pipeline.create_pipeline` (§9.5, D1 Strategy A) |
| `lue/audio.py` | `_player_loop` 237-361 | **Keep for the legacy per-file path** (`_start_legacy`); the sink path uses `writer_task` + `player_task` supervisor in `audio_sink.py` |
| `lue/audio.py` | atempo 275-296 | Keep for the legacy per-file `ffplay` path; the sink path moves speed to the decode-side chain (§6.2) and never passes `-af` to ffplay |
| `lue/audio.py` | overlap 326-350, `actual_duration` 347-350 | Sink path: **delete** per-sentence sleep/overlap; legacy path keeps its serial full-duration pacing (§9.5) |
| `lue/audio.py` | `stop_and_clear_audio` 41-94 | Replace with 10-step teardown (§5.2); remove `pkill` 66-69 |
| `lue/audio.py` | `play_from_current_position` 107-127 | Route to `_start_persistent` (default) or `_start_legacy` (`USE_PERSISTENT_SINK=False`); reset clock/table/event |
| `lue/audio.py` | `get_audio_duration` 98-105 | Retain for logging/validation only |
| `lue/reader.py` | `_initialize_state` 30-63 | Add `audio_generation`, `writer_task`, `sink`, `sink_clock`, `segment_table`, `decode_queue`, `_resume`; note retired fields |
| `lue/reader.py` | `_word_update_loop` 1139-1233 | Rewrite to `SinkClock` + `SegmentTable`; advance position at audible onset |
| `lue/reader.py` | `_new_sentence_started` 1437-1466 | Retire as anchor; remove `current_word_start_time`; segment table drives timing |
| `lue/reader.py` | `_shutdown` 1235-1256 | Cancel `writer_task`/sink; session dir cleanup |
| `lue/reader.py` | `finish` 1492-1496 | Event = sink-exit; clear event at start; bounded EOF wait |
| `lue/reader.py` | `_switch_book` 101-107 | Token bump + clock/table/event reset via `stop_and_clear_audio` |
| `lue/reader.py` | `_restart_audio_after_navigation` 955-973 | Use unified teardown under `audio_restart_lock` |
| `lue/reader.py` | `_handle_pause_toggle` 1073-1089 | Snapshot P; lock order; resume offset |
| **`lue/reader.py`** | **`_increase_speed`/`_decrease_speed` 689-718 (G4)** | **Replace `speed_levels = range(10,31)` (1.0–3.0) with the `SPEED_MIN=0.5`/`SPEED_MAX=4.0`/`SPEED_STEP=0.1` grid; allow decrease below 1.0; snap off-grid values to nearest level; clamp; restart only if changed (§6.3)** |
| `lue/reader.py` | `_get_speed_display` 720+ | No change |
| `lue/input_handler.py` | `_kill_audio_immediately` 296-307 | PID kill + token bump only; safe from the sync reader callback (no `pkill`/`subprocess.run`, no fd close) (§9.2, G3) |
| `lue/config.py` | 104-109 | New sink/speed constants; deprecate overlap; `AUDIO_TMP_ROOT`; flag |
| `lue/__main__.py` | 168-170, 200-206, 241-242, 310-312 | `--speed` clamp/validate; `--over` coerce-then-ignore (drop assignment at 241-242 and `overlap=` at 310); `--legacy-audio`, `--trim-silence` |
| `lue/tts/base.py` | `get_overlap_seconds` | Return `None` |
| `lue/tts/gtts_tts.py` | `get_overlap_seconds` | Return `None` (provider exists on this branch) |
| `lue/tts/kokoro_tts.py` | — | No change (uses config via base) |
| `lue/tts/capcut_tts.py` | — | Provider exists on this branch; no overlap override beyond `TTSBase` |
| `tests/test_gtts_tts.py` | `test_get_overlap_seconds` | Assert `is None`; deprecation-warning test |
| `lue/audio_sink.py` | **NEW** | `SinkProcess` (launch per §3.1), `SinkClock`, `Segment`, `SegmentTable`, `writer_task` |
| `lue/timing_calculator.py` | — | Unchanged; documented as source-domain |
| `tests/fixtures/audio/*` | **NEW** | Real fixtures (§14) |
| `tests/test_audio_sink_e2e.py` | **NEW** | Harness (§14) |

---

## 14. Verification harness & fixtures

### 14.1 Real fixtures (committed; generated from real providers)
Directory `tests/fixtures/audio/`:
- `kokoro_24k_mono_1s.wav` — real Kokoro output (offline, deterministic).
- `edge_24k_mono_1s.mp3` — real Edge TTS output.
- `openai_24k_mono_1s.mp3` — real OpenAI TTS output.
- `gtts_24k_mono_1s.mp3` — real gTTS output.
- `capcut_24k_mono_1s.mp3` — real CapCut output — **optional**. If the CapCut SDK is
  absent (or the fixture is not committed), this file is simply omitted from the
  directory/manifest and any CapCut-specific test is skipped (`pytest.mark.skipif` on
  fixture presence, or `xfail`); **CI must not fail** when it is missing. It is not
  required by T1–T15.
- `resample_44100_stereo_1s.wav` — 44.1 kHz stereo WAV (resample/format path).
- `mp3_padding_corner_1s.mp3` — short utterance to expose encoder delay/padding.
- `corrupt_not_audio.bin` — decode-failure path.
- `impulse_lead.wav` — sharp leading impulse for `SINK_LEAD` calibration.

Each fixture ships with `tests/fixtures/audio/manifest.json`:
`{file, provider, src_rate, channels, src_duration_s, text, word_timings:[{w,s,e}], sha256}`.
The manifest contains only the fixtures actually present (CapCut entry optional).
Generation script `tests/fixtures/audio/generate_fixtures.py` regenerates provider
fixtures; network/key steps are manual/CI-gated; Kokoro fixtures are offline.

### 14.2 Instrumented sink (deterministic CI)
- `SDL_AUDIODRIVER=dummy` for ffplay, **or** a fake sink script that reads `s16le`
  from stdin, sleeps `chunk / BYTES_PER_SEC` to emulate a device clock, and logs
  `(recv_monotonic, byte_offset)` per chunk.
- **`t_audible` is a normative output of the fake/timestamping sink (G5d):** the
  monotonic time at which it first makes the leading sample available for playback
  (equivalently, the first `recv_monotonic` once it begins emitting after
  pre-buffering). T2's `SINK_LEAD = t_audible - t_first_write` is computed from this
  value, which is exact and device-independent.
- Tests use the **fake sink** for all timing assertions. One smoke test uses real
  `ffplay` + `SDL_AUDIODRIVER=dummy` to prove the exact command line (§3.1) only — it
  is **not** used for `SINK_LEAD`/sync assertions.

### 14.3 Test cases (acceptance criteria)
| Test | Method | Pass criterion |
|------|--------|----------------|
| T1 gapless concat | 3 fixtures back-to-back, fake sink | byte range of segment n+1 starts exactly at `out_start(n)+out_duration(n)`; no unpadded silence |
| T2 lead modeling | `impulse_lead.wav`, fake sink `t_audible` timestamps | `|measured SINK_LEAD - configured| <= 120 ms` |
| T3 word sync | fixture with manifest timings; sample clock at 20 points | highlighted word == expected, ±1 word or ±80 ms |
| T4 atempo mapping | run 1.0x and 2.0x on same fixture | output duration ≈ src/speed ±5%; T3 still passes at 2.0x |
| T5 restart token | nav at t; assert old gen gone | old sink PID dead; `pgrep -f lue-audio-sink-` empty; new gen active; no fd leak |
| T6 BrokenPipe | kill sink mid-write | writer returns within `SINK_WRITE_TIMEOUT_S`; no unhandled exception; auto-restart |
| T7 underrun | throttle producer 2 s | writer inserts silence; total pad ≤ `MAX_UNDERRUN_PAD_MS`; clock stays monotonic; no crash |
| T8 backpressure | fast producer, real-time sink | `PCM_RING_MAX_MS` never exceeded; completes within timeout (no deadlock) |
| T9 pause/resume | pause mid-sentence, resume | position error ≤ 1 word; no overshoot; latency ≤ `PAUSE_MAX_LATENCY_MS` |
| T10 EOF/finish | single-sentence doc then `finish` | `playback_finished_event` set only after sink exit; all bytes played |
| T11 decode failure | `corrupt_not_audio.bin` | retry then 500 ms silence; producer advances; error logged; no gap crash |
| T12 resample/format | 44.1 kHz stereo WAV | sink receives 48 kHz stereo; duration within 1% |
| T13 temp lifecycle | run + restart + shutdown | session dir created, files deleted after decode, dir gone after teardown; no `buffer_*` files |
| T14 CLI validation | `--speed 0.2`, `--speed 5`, `--speed abc` | exit code 2 + message; `--speed 2.5` accepted |
| T15 legacy flag | `LUE_PERSISTENT_SINK=0` | legacy per-file pipeline (`_start_legacy` / `tts_pipeline`) runs; shared teardown works |
| T16 sink argv | fake `ffplay` shim records argv/stdio | argv exactly §3.1: `-ch_layout stereo`, no `-ac`; stdin is a pipe; stdout/stderr devnull; **no `-af`, no `-nostdin`** |
| T17 speed grid | `_increase_speed`/`_decrease_speed` from 1.0 | can reach 0.5 and 4.0; never outside; restart only on change (G4) |
| T18 kill thread-safety | call `_kill_audio_immediately` from the stdin-reader callback (event-loop thread), plus a manual thread call | token bumped, SIGKILL sent, no `await`/StreamWriter close/process reap in the callback; the follow-up teardown closes fd and reaps cleanly (G3) |
| T19 restart budget | sink that exits before EOF every generation | at most `SINK_RESTART_MAX` restarts per window with growing backoff, then `sink_disabled` is latched and later starts use `_start_legacy` (§5.7) |
| T20 sink EOF watchdog | sink whose stdin drain and `wait()` both hang | writer returns within `SINK_EOF_TIMEOUT_S` + `SINK_TERM_TIMEOUT_S`; `terminate()` is called so `sink.wait()` returns and the supervisor can still set `playback_finished_event` |

### 14.4 CI process hygiene checks
- Before/after each test: assert no `ffplay`/`ffmpeg` children of the test PID remain.
- Assert no open fds to the session dir.
- Assert `pgrep -f 'lue-audio-sink-'` returns nothing after teardown.
- All tests run with `SDL_AUDIODRIVER=dummy` unless marked `audio_device`.

---

## 15. Architecture Decision Records

### ADR-1 — Remove audio crossfade; gapless by PCM concatenation
- **Context:** v1 proposed a persistent sink *and* retained a 200 ms crossfade plus a
  configurable overlap (kokoro 0.6, gtts 0.1, default 0.4) that also had a
  contradictory `[150,250] ms` clamp. A single concatenating sink cannot crossfade
  without a mixer.
- **Decision:** Delete crossfade/overlap. Concatenate decoded PCM; optionally insert
  `SENTENCE_GAP_SECONDS` (default 0) silence.
- **Consequences (+):** Removes the clock-domain conflict (P0-1) and the clamp
  contradiction (P1-1); simpler, testable, deterministic. (−): no perceptual
  cross-smoothing; TTS already trims most sentence edge silence.
- **Alternatives rejected:** (a) software mixer in the writer — adds latency and CPU,
  and breaks `P(t)` linearity; (b) two overlapping sinks — reintroduces process gaps.

### ADR-2 — Decode-side `atempo` instead of per-playback `ffplay -af`
- **Context:** v1 kept `ffplay -af atempo` per file, making the sink apply speed per
  command and complicating restart.
- **Decision:** Apply `atempo` in the per-sentence ffmpeg decode chain; sink is
  tempo-agnostic (no `-af`, §3.1).
- **Consequences (+):** Sink command fixed; speed changes restart cleanly; word
  mapping uses `local_src = out_local * speed`. (−): a re-decode on speed change
  (already required).

### ADR-3 — Model the clock; do not read ffplay's playhead
- **Context:** Need an authoritative audible position.
- **Decision:** `P(t)=clamp(t-t_first_write-SINK_LEAD)` with paced writing + silence
  padding so the model is exact; calibrate `SINK_LEAD` (§4.5).
- **Consequences (+):** portable, testable. (−): depends on the invariant that the
  sink never starves; enforced by §8.

### ADR-4 — Silence-pad on starvation
- **Decision:** Insert bounded silence rather than let the sink underrun.
- **Consequences (+):** `P(t)` stays linear, no early exit, no crash. (−): slow TTS
  yields a short silence (expected) rather than a shortened gap.

### ADR-5 — Byte/ms flow bounds, not item counts
- **Decision:** Bound by `PCM_RING_MAX_MS`/`MAX_QUEUED_SENTENCES`, not `MAX_QUEUE_SIZE`.
- **Consequences (+):** latency is bounded in time; long sentences cannot overrun the
  64 KB pipe. (−): slightly more bookkeeping.

### ADR-6 — Explicit sink argv and a single stdin owner (G1)
- **Context:** v1/v2 left the sink command line and the stdin/StreamWriter ownership
  implicit, so fd handling, `-af`/`-nostdin`, and thread-safety of the kill path were
  underspecified.
- **Decision:** Pin the exact `ffplay` argv (§3.1) with `stdin=PIPE`,
  `stdout=stderr=DEVNULL`, no `-af`, no `-nostdin`; the generation's `writer_task` is
  the sole owner/writer of the `StreamWriter`; teardown (loop) is the sole closer;
  `_kill_audio_immediately` (stdin reader callback) only bumps the token + SIGKILLs by PID (G3).
- **Consequences (+):** fd lifecycle, EOF delivery, and callback safety are
  unambiguous and testable (T16/T18). (−): stricter ownership rules the implementer
  must preserve (no ad-hoc stdin writes, no fd close off-loop).

---

## 16. Risks & mitigations

| Risk | Mitigation |
|------|-----------|
| `SINK_LEAD` varies by device | calibrate via normative fake-sink `t_audible` (§4.5, §14.2); ±120 ms tolerated |
| ffplay version buffer differences / argv drift | format pinned (`-f s16le`), `-autoexit`, no `-af`/`-nostdin`; T16 records argv; smoke test on real ffplay |
| stdin fd mishandled or written off-loop | single StreamWriter owner (§3.1, ADR-6); kill path never closes fd (G3) |
| MP3 padding shifts word sync | source-domain timings + ±80 ms tolerance; fixture `mp3_padding_corner_1s.mp3` |
| Writer blocked on `drain()` when sink dies | bounded `SINK_WRITE_TIMEOUT_S`; BrokenPipe catch; teardown |
| Lock-order deadlock (`pause` vs `nav`) | mandatory order `pause_toggle_lock`→`audio_restart_lock` |
| Temp dir growth | delete-after-decode; per-gen dir; startup sweep >1 h |
| Legacy path drift | shared teardown + state names; flag off for one release |
| CapCut fixture unavailable in CI | fixture optional; CapCut tests skipped/xfail (§14.1) |

---

## 17. Open questions for the implementer

1. Preferred module boundary: keep `writer_task` in `audio.py` or a new
   `audio_sink.py` (spec assumes the latter)?
2. Is `--trim-silence` needed in this release, or defer (§7.3)?
3. Confirm `SDL_AUDIODRIVER=dummy` is available in CI for the smoke test.
4. Confirm the release window for removing `OVERLAP_SECONDS`/`TTS_OVERLAP_SECONDS`
   after the deprecation warning.
5. For `_kill_audio_immediately` (G3): confirm the follow-up navigation command always
   runs the full teardown under `audio_restart_lock` (the spec's assumption); if any
   nav path can skip it, schedule `loop.call_soon(sink.close_stdin)` as a best-effort
   fallback (§9.2). Note this is `call_soon`, not `call_soon_threadsafe`: the reader
   callback already runs on the event-loop thread, so thread-safety is moot and only
   the ordering (schedule after the SIGKILL, before the next write) matters.
