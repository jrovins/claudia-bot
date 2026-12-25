# Phase D — first end-to-end local run (walkthrough)
> Official: `../docs/51-plates-api.md` + `../docs/60-clips.md` §6.6.


**Status:** READY (2026-12-14). All local providers confirmed (B.1–B.5), post-reboot H3
smoke render passed on driver 620.73.04, n8n under systemd. This doc walks one real
slop project from `slop new` to a rendered master, using only local providers
($0 API spend; time on the A4000s).

**The render constraint (repeated because it has OOMed renders before):** a local
render must be launched from a terminal (or `bash()` in this session) and then **left
alone** — no orchestrator-model requests until the render finishes. Any message to the
agent mid-render triggers its LLM turn → Ollama loads Qwen4 onto both A4000s → OOMs
the render. `slop clip submit --provider local` returns immediately after submitting
to ComfyUI, so it is safe to run interactively; the *render itself* runs in the
background either way.

**What is safe to interleave with the agent (free to talk between these):**
`slop new`, `brief`, `status`, `next`, `song ingest`, `analyze` (CPU-only),
`board draft/set/audit/sheet/approve`, `plates book`, `plates pick`, `clip new`,
`clip status`, `clip lock`, `clip poll` (just downloads), `edit edl`, `edit export`.

**Go quiet during these (the A4000s are held by ComfyUI; no agent messages):**

| Step | Quiet window (measured, B.5) |
|---|---|
| `gen song --local` (YuE2) | ~76 s (30 s song, cold) |
| `gen image --local` (FLUX) | ~3–7 min (1344×768) |
| `clip submit --provider local` (H3) | ~13 min cold (~4 min warm) |

The submit/generate commands themselves return in seconds — you can talk to the agent
right up until you run them, then go quiet until the render is done (your terminal's
`poll`/`render` finishes, or the output file appears).

## 0. Prereqs (checked 2026-12-14)

| Item | Check |
|---|---|
| Ollama on A4000s (0,1) | `ollama ps` (loaded) or `systemctl status ollama` |
| n8n (if using the workflow) | `systemctl --user status n8n.service` → http://172.17.0.160:5678 |
| ComfyUI down (per-render process) | `curl -s localhost:8188/system_stats` — **returns nothing when down (expected)**; the provider starts it per render and tears it down after |
| GPU config | `~/.claudia/venv/bin/python -c "from slop.gpu import config as g; print(g.load())"` → both A4000s |
| Post-reboot H3 smoke (after any reboot) | `cd claudia-bot && ~/.claudia/venv/bin/python tools/test_comfyui_local.py` |

All `slop` commands below assume this one-time setup in your terminal:

```bash
cd /home/jrovins/AI/projects/Cluadia/claudia-bot
export PATH="$HOME/.claudia/venv/bin:$PATH"   # now `slop` is on PATH
slop --version   # sanity check
```

(If `slop` is already on your PATH from the Phase A setup, skip the export.)

Projects live in `~/slop/projects/<name>`.

## 1. Create the project

```bash
slop new first-clip --title "First Clip" --tier quick
slop -p first-clip brief "A 30-second Claudia clip: one sung verse over a
   slow push-in on the hero plate, then a motion outro."
slop -p first-clip status
```

`status` is the map for the whole phase — it lists stages done/missing and the next
step. `slop -p first-clip next` runs the next step when it needs no owner input.

## 2. The song (local YuE2)

Either generate it locally or ingest an existing file:

```bash
# generate: 30 s song on the A4000s (~76 s cold), written straight to audio/song.wav
slop -p first-clip gen song --local --seconds 30 --as-song \
  --prompt "dreamy lo-fi indie, soft female vocal, 90 bpm
Lyrics:
  [your verse lines here]" --yes

# or: bring your own song (any format)
slop -p first-clip song ingest /path/to/song.wav
```

Lyrics go in `lyrics/lyrics.txt` (one line per sung line) — needed for alignment
(done in step 3, after `stems` produces the vocal stem).

## 3. Analysis (CPU, ~3.5–6 min for a 5-min song; 30 s is seconds)

**Dependency (found 2026-12-14):** `stems` (Demucs) and `align` (wav2vec2) need the
CPU torch stack, which the `--minimal` venv does NOT have. Install it once (pinned
versions, same as `bin/setup.sh --full`):

```bash
~/.claudia/bin/uv pip install --python ~/.claudia/venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 \
  demucs==4.1.0 "transformers==5.17.*" librosa==1.0.0 \
  opencv-python-headless safetensors accelerate "wordfreq>=3.1,<4"
```

(`--extra-index-url`, NOT `--index-url` — the latter replaces PyPI and demucs
isn't found.)

(Symptom if missing: `stems` → "python package 'torch' is missing"; `align` →
"no audio/stems/vocals.wav" because stems never ran.)

**Order matters: `stems` must run before `align`** — `align` times the lyrics
against the isolated vocal stem (`audio/stems/vocals.wav`), which only `stems`
produces. Running `align` first fails with `no audio/stems/vocals.wav`.

```bash
# full run (correct order: stems, align, beats, hits, sections)
slop -p first-clip analyze --yes
```

If you want to run steps individually, `stems` first, then `align`:

```bash
slop -p first-clip analyze --steps stems
slop -p first-clip analyze --steps align
```

Writes `analysis/{beats,words,hits}.json` + `report.md` (read its EAR CHECK).
`stems` runs Demucs on CPU (first run also downloads the model). Runs on CPU, so
it does not contend with the A4000s — safe to run while anything else is going.

## 4. Sections, on-screen lyrics, lead

After `analyze`, three stages come before the board audit can pass:

**4a. Confirm the sections.** The analysis *guesses* section names from energy and
vocals (`status` says "sections unconfirmed"). They set the board's pace and which
clips are sung. Listen to the song with `analysis/report.md`'s section table open;
if the guesses are right, confirm them as-is:

```bash
slop -p first-clip song sections --set intro@0,intro2@7.73,verse1@14.19,chorus1@22.8
```

(wrong? same command with the right names/starts — `START` = seconds, `barK`, or
`lineN`; or tag lyric lines `[Verse 1]` / `[Chorus]` in `lyrics/lyrics.txt` and run
`analyze --steps sections`.)

Ordering: confirm the sections **before `board approve`**, but either before or after
`board draft` — the draft works fine on guessed sections. Confirming them *after*
you've written into the board is allowed (the board is never auto-changed), but the
output lists the shots to re-check (their `section` field / pace). Confirming before
drafting is the cleaner path.

**4b. On-screen lyrics** (the `display` stage — how each line reads on screen):

```bash
slop -p first-clip lyrics display --init     # creates lyrics/display.txt from lyrics.txt
```

Edit lines in `display.txt` only if they should read differently on screen
(`TEXT|n` = spans n sung words; `~strike~` `*accent*` `_mono_`).

**4c. The lead's identity.** Shots with the lead on screen need `lead.canon` —
**text** pasted into every prompt (never a face image). Write it in `bible/LEAD.md`
first, then set it from the **full** canon text in that file (the `## Prompt text`
section) — not a short summary. A short canon ("short dark hair, caucasion") is
what produces plates with the wrong hair length, no freckles, no blue eyes, no
orange streak: the model renders exactly what the text says.

```bash
slop -p first-clip lead \
  --canon "a 28-year-old Caucasian American woman with a grown-up angular face, defined cheekbones and a strong jawline, pale skin and light freckles across the nose, calm blue eyes, a glossy black blunt jaw-length bob with heavy straight bangs and one clay-orange streak through the bangs on her right side, a small flat clay-orange eight-pointed star hair clip, a thin headset microphone at her cheek" \
  --far "a Caucasian American woman in her late twenties with pale skin and light freckles, calm blue eyes, a glossy black blunt bob with heavy straight bangs and one clay-orange streak, a thin headset microphone" \
  --pronoun She
```

`--far` is the short variant used in full-length shots (the long canon crowds out
the scene in wide shots). The change is logged in `DECISIONS.md`.

**Model-specific overrides (qwen/flux vs Midjourney).** Local renders read a
separate canon from the Midjourney one, because qwen draws the lead differently
(softer/younger than Midjourney, for example). The override lives in
`project.json` → `lead.local` (`canon` and/or `far`) and is used **only** by the
local render path — the Midjourney paste blocks keep the base canon:

```bash
slop -p first-clip lead --local-canon "..." --local-far "..."   # set/adjust
slop -p first-clip lead --local-clear                            # remove
slop -p first-clip lead                                          # show base + local side by side
```

`plates book` writes the **local** canon into `plates/jobs.json` (what
`gen image --jobs --local` renders) and the **base** canon into the MJ paste
blocks (`plates/mj/`). Tune it after reviewing the first local plates; every
change is logged in `DECISIONS.md`.

## 5. Storyboard

```bash
slop -p first-clip board draft          # DRAFT shots.json from beats/words (cuts on beats)
```

Then fill each shot. `board set` takes as many fields as you want in one call —
you don't have to do one flag at a time. Worked examples for the night-drive song:

```bash
# sung hero shot — {lead} is the canon placeholder (expanded from project.json at book time)
slop -p first-clip board set s001 \
  --set "a car interior at night, dashboard lit, highway ahead through the windshield" \
  --framing "CU" \
  --action "she sings, looking out the windshield, then turns to the camera as the line ends" \
  --camera "push" \
  --img-prompt "close-up, {lead} in a car at night, soft dashboard light on her face, highway bokeh through the windshield, cinematic, no text, no letters, no logos"

# motion outro — no lead, no placeholder needed
slop -p first-clip board set s002 \
  --set "the highway at night, streetlights streaking past" \
  --action "the road rushes by, lights streak into lines, then the frame eases to black" \
  --camera "pull" \
  --img-prompt "wide shot, empty highway at night, long-exposure light streaks, moody blue, cinematic, no text, no letters, no logos"
```

**`{lead}` / `{far}` placeholders in `img_prompt`.** Write `{lead}` where she
appears (close/medium shots) and `{far}` in full-length shots. `plates book`
expands them from `project.json` into the plate prompts. You can also write the
canon text out by hand — but the placeholder is what keeps every plate in sync
when the canon changes (see step 6). If a lead plate's prompt has neither the
placeholder nor the canon text, `plates book` inserts the canon automatically
and warns "better write {lead} where she appears" — the plate still gets her,
but the placeholder is the cleaner path.

**What each field wants** (the audit validates against the engine schema):

| Flag | What it is | Rule |
|---|---|---|
| `--set` | the place | concrete, one phrase |
| `--framing` | shot size | `ECU`/`CU`/`MCU`/`MS`/`MWS`/`WS`/`FS`/`EWS`/`OTS` (skip on pure-motion) |
| `--action` | what happens | concrete, **with an end state** |
| `--camera` | one move | `push`/`pull`/`pan left`/`static`/`handheld`, tied to a sound |
| `--img-prompt` | the plate prompt | **framing words first, then the place**, ends `no text, no letters, no logos` |

**Batching: `board set` takes multiple shots at once.** `s001,s002` or a range
`s003-s009` — the same field values apply to every shot named. `board draft` makes
one `set: TODO` per shot, so group shots by place and fill them in a few commands:

```bash
# exterior driving shots
slop -p first-clip board set s001,s002 \
  --set "a red roadster on a curvy road at night, city lights ahead"

# interior shots
slop -p first-clip board set s003,s004,s005,s007,s008 \
  --set "the interior of a red roadster at night, dashboard lit, road through the windshield"

# off-screen shots (lead not on screen)
slop -p first-clip board set s006,s009 \
  --set "the curvy road at night, headlights and streetlights"
```

After `set`, the draft's remaining TODOs are usually `framing` + `action` on the
shots the draft left bare (and `img_prompt` on off-screen ones) — fill them the same
way, e.g. `board set s007,s008 --framing "CU" --action "..."`.

**The graphics gate: every typed lyric line needs an explaining graphic.** This is
a HARD audit failure (gates `graphics` + `todo`), not optional polish — each line
with `type` (subtitle/coverline) needs a `devices[]` entry that visually shows what
the line means, entering on one of its words. The audit prints the exact command per
line (with `<…>` markers to replace). `callout` is the right default kind (an
editorial callout: points at a detail, explains it in 2–3 typed rows); ~46 kinds
exist (`slop board device kinds` — `counter`, `sparkline`, `tally`, `gauge`, …) but
four consistent callouts are the simple first-pass choice:

```bash
slop -p first-clip board device add s005 --kind callout --line 0 \
  --anchor uv:0.72,0.35 --param word=City \
  --param 'rows=["THE CITY", "FALLING BEHIND"]'

slop -p first-clip board device add s007 --kind callout --line 1 \
  --anchor uv:0.7,0.4 --param word=windows \
  --param 'rows=["WINDOWS DOWN", "NIGHT AIR"]'

slop -p first-clip board device add s008 --kind callout --line 2 \
  --anchor uv:0.7,0.4 --param word=Every \
  --param 'rows=["EVERY MILE", "CLOSER"]'

slop -p first-clip board device add s009 --kind callout --line 3 \
  --anchor uv:0.5,0.5 --param word=somewhere \
  --param 'rows=["SOMEWHERE", "I CAN BE"]'
```

Notes: `--param word=…` picks the word the device enters on (use a distinctive word —
`windows` instead of `I'm` dodges apostrophe quoting); `rows` is the explanation text
(your creative call); `--anchor uv:U,V` is the frame position (0–1 coords, adjust
after seeing the contact sheet). Adding the devices clears the shots' `notes`
TODOs automatically. Then re-run `board audit` — `graphics` and `todo` should pass.

**Gotchas:**
- **Don't paste the next-step hint verbatim** — `--set "<the place, concrete>"` with the
  `<…>` markers is refused by the command and the audit. Replace every marker with real text.
- **`img_prompt` framing-first** — start with the shot size ("close-up", "wide shot"),
  then the place.
- After each `board set`, the CLI prints `next: ...` naming the still-missing fields —
  that's a hint, not an error.

```bash
slop -p first-clip board audit          # every gate; exit 1 while one fails
```

(`board sheet` + `board approve` come AFTER the plates — see step 6 — because the
sheet shows the picked plate images, which don't exist yet.)

Note: `board draft` paced your 30 s song into **9 shots** (quick tier ≈ 4–7 s per
shot). You can work with all 9 (batched `board set` commands, as above), or redraft
slower: `slop -p first-clip board draft --force --pace studio` (fewer, longer shots).
Fewer shots = less to fill and fewer plates; renders only happen on `motion`/`sung`
shots.

**`motion_tier` — you don't set this by hand.** It is derived:
`board draft` assigns `sung` (shot has a sung window) or `plate3d` (no window);
creating/linking a clip (`clip new`) sets the tier to the clip kind. The
`board set --tier` flag is only an override. Tiers:

| Tier | What it means |
|---|---|
| `still` | static plate, no motion |
| `plate3d` | 2.5D parallax on a still plate — **no video render** |
| `motion` | full H3 render, no singing |
| `sung` | full H3 render with the vocal window |

Fast first pass: leave the motion shot(s) as `plate3d` (parallax on the plate, no
render) and only render the sung clip — that halves the render time. In the 9-shot
draft, s001 is `motion`-tier (board clip `c01`); make it a real render with
`clip new s001 --kind motion --provider local --id c01` if you want the opening to
actually move.

## 6. Plates (local stills)

The board's prompts become the plate book:

```bash
slop -p first-clip plates book          # plates/prompts.md + plates/jobs.json (all image jobs, local + API)
```

**Batch (preferred):** the plate book is already in `plates/jobs.json` (from
`plates book`). One command renders every plate locally — **Qwen is the default**
(`--stills-model` omitted or `auto`):

```bash
slop -p first-clip gen image --jobs --local --yes
# dry run first (no GPU): drop --yes to print the plan (7 qwen here)
# ~15–20 min on the A4000s — launch from a terminal and go quiet until it finishes
# if it stops mid-batch: re-run the same command with --missing to continue
# FLUX remains the explicit fallback: --stills-model flux
```

**Single plate (repair / re-roll):** re-render one plate by hand:

```bash
# the prompt is the shot's img_prompt (the --plate flag only sets the output dir)
slop -p first-clip gen image --local --stills-model flux --plate p001 \
  --prompt "a red roadster on a curvy road at night, city lights ahead, cinematic, no text, no letters, no logos" --yes
# one image per run; re-run for more candidates
slop -p first-clip plates pick p001#1      # pick a candidate
```

**Qwen is the default** (≈ 66 s warm; follows detailed canon well — verified on
first-clip, 2026-12-15); **FLUX is the fallback** (1344×768 ≈ 197 s cold). Aspect
ratio must match the clip (16:9 → 1344×768). See `docs/initial-research/flux-vs-qwen.md`.

The picked plate is the clip's default start frame.

**When the canon (or a plate prompt) changes, re-book before re-rendering.**
The batch reads the prompts baked into `plates/jobs.json` by `plates book` — it
does NOT read the board or `project.json` live. So after `slop lead --canon ...`
or `slop lead --local-canon ...` (or a `board set --img-prompt` change):

```bash
# 1. re-bake the jobs (expands {lead}/{far} from the current project.json)
slop -p first-clip plates book
# 2. clear the stale candidates (nothing picked yet), then re-render
rm -rf ~/slop/projects/first-clip/plates/cands/*
slop -p first-clip gen image --jobs --local --stills-model auto --yes
```

Symptom if you skip the re-book: the plates render with the OLD canon (e.g. no
orange streak, no freckles, no blue eyes, "short dark hair" instead of a
jaw-length bob) even though `project.json` has the new text. The batch's dry run
(no `--yes`) prints the plan; check a prompt in `plates/jobs.json` to confirm the
new canon is baked in before spending the ~40 min. (For a `lead.local` change,
check that the local canon is in `plates/jobs.json` while the MJ paste blocks in
`plates/mj/` still carry the base canon.)

**Reference images (Qwen only, optional):** `--ref PLATE[:K]` (or a file/URL)
anchors a Qwen plate to an approved image (e.g. her face from a picked plate):

```bash
slop -p first-clip gen image --local --stills-model qwen --plate p006 \
  --prompt "..." --ref p003#1 --yes
# batch: --ref is added to every job (Qwen plates get it; FLUX plates skip it,
# rendered text-canon — FLUX.1 dev takes no refs in this setup)
slop -p first-clip gen image --jobs --local --stills-model auto --ref p003#1 --yes
```

Use refs to *lock* a face that is already approved (gate G3), not to create it —
the bible warns that face-image refs over-condition and drift. Design:
`docs/design-implementation/phase_d_stills_reference_images.md`.

**Then the contact sheet (with real images) and approval:**

```bash
slop -p first-clip board sheet          # board/board.pdf + board-pNN.jpg — now shows the picked plates
slop -p first-clip board approve        # records owner approval (only when all gates pass)
```

Before the plates exist, the sheet draws "PENDING · p00X" placeholders per card (no
GPU involved — pure PIL). Review the sheet with real images: check her face on the
face plates (the "FACE?" note on cards), the scene plates, and the callout positions.
If a plate is wrong, regenerate it (`gen image --local ... --plate p00X` again),
re-pick, and re-run the sheet.

## 7. The clip (local H3) — or skip it (2.5D)

**Two paths.** `status` says clips are **optional in Quick tier** — 2.5D plates can
carry the video.

- **Fastest master (no H3 render):** leave every shot as `plate3d`/`still`
  (parallax on still plates), skip clips entirely, go straight to step 9
  (`edit edl` → `render`). A master in minutes, no GPU render. Good for validating
  the edit/render pipeline.
- **Test the local H3 (the actual Phase D goal):** make at least one **sung clip**
  on a `sung`-tier shot, render it (~13 min), then `clip sync`.

**Clip IDs:** `clip new SHOT` generates the clip id — **`W01`, `W02`, … for sung
clips** and **`M-s001` for motion** (one per shot + kind, idempotent). The `c01`/`c02`
in the draft's shots.json are the board's *planned* ids — `clip new` does not use
them automatically, but the audit's hint passes `--id c02` to match the board. Either
way works: `edit edl` finds a clip by its `shot` association, not by id. The **clip
id** (not the shot id) is what you pass to `lock`/`submit`/`poll`/`sync`.

```bash
# draft a sung clip on shot s007 (a sung-tier shot; --id c02 matches the board, as the audit suggests)
slop -p first-clip clip new s007 --kind sung --provider local --id c02
# (omit --id and it generates W01 instead — also fine)
slop -p first-clip clip status c02        # window, words, prompt scaffold
slop -p first-clip clip lock c02          # checks: start, window, quoted words
slop -p first-clip clip submit c02 --provider local --yes
```

Note: in the 9-shot draft the sung clip spans **two** shots (s007 + s008, both
`sung`-tier, sharing the board's `c02`) — one clip covers both.

`submit` stages the plate + audio window into ComfyUI, does the Ollama hand-off,
submits, and records a $0 take — then returns. The render runs in the background
(~13 min cold for 124 frames, ~4 min warm; the 8 s sung clip c02 is 192 frames —
H3's trained range is 124–362 frames, shorter clips pad to 124 and the cut happens
at the edit).

**Then wait — no orchestrator-model work.** From a terminal:

```bash
slop -p first-clip clip poll c02 --wait 900
```

`poll` downloads the MP4 to `clips/c02/take-1.mp4` and marks it delivered.

## 8. Sync check (sung clips)

H3 sings its own soundtrack (verified B.1), so a sung clip must be measured against
the window it was given:

```bash
slop -p first-clip clip sync c02          # avsync -> take.sync + PNG
```

Read the result: `lag_ncc` (normalized cross-correlation, higher = better; above 0.2 the take closely follows the window — `mode: copy`), `lag_s` (the measured offset the edit applies), `diverges` (true = H3 drifted from the window — expect it on the first pass; the edit uses the measured lag).

## 9. Edit + render

```bash
slop -p first-clip edit edl                # edit/edl.json from board + picks + synced clips
slop -p first-clip edit export             # engine assets + frames + plates
slop -p first-clip render info             # boot the engine page, report warnings
slop -p first-clip render frames           # every frame -> render/frames/ (resumable, CPU)
slop -p first-clip render lyrics           # lyric gate: every sung token drawn at its time
slop -p first-clip render encode           # -> out/master.mp4 (x264 CRF 16, AAC)
```

`render frames` is the long step (frame count × per-frame time); it is resumable
(re-run continues). It runs on **CPU** (no ComfyUI, no A4000s) — safe to run while
talking to the agent. `render check` runs the flash + history checks on the master.

## 10. Done

`out/master.mp4` is the first end-to-end local Claudia clip. `slop -p first-clip
status` should show all stages done.

## n8n alternative

The imported `h3-video-workflow.json` wraps the **clip submit → poll → sync** loop as
an n8n workflow (manual trigger; set `project` + `clip_id` in the "Set clip id" node).
The rest of the pipeline (song, analysis, board, plates, edit, render) is still run
manually or scripted around it. Use it once the manual pass has proven each step works;
the workflow is a thin wrapper around the same `slop` CLI, so anything the walkthrough
teaches transfers 1:1.

## Failure modes (from B.1–B.5, all have known fixes)

| Symptom | Cause | Fix |
|---|---|---|
| Render OOMs mid-way | orchestrator model reloaded onto A4000s | no model requests during render; `handoff()` already stops loaded models |
| `handoff` refuses: router env mismatch | Ollama router started without `CUDA_VISIBLE_DEVICES` | `sudo systemctl restart ollama` |
| Host hard-resets on first H3 run after boot | ~1/5-boot unstable state (ComfyUI #15760) | run the short smoke render first; if it recurs, enable IOMMU/AMD-Vi in UEFI |
| ComfyUI 400 `return_type_mismatch` | workflow node bug | already fixed (B.1/B.4); check `git log` if it returns |
| `poll` times out | render slower than estimate (cold weights) | re-poll: `slop clip poll c02 --wait 900` again |
| sync says `diverges` | H3 drifted from the window | expected on first pass; the edit uses measured lag; regenerate the clip if unacceptable |

## Test scripts (in the repo)

- `tools/test_comfyui_local.py` — B.1 H3 module test (also the post-reboot smoke render)
- `tools/test_yue2_local.py` — B.3 YuE2 module test
- `tools/test_stills_local.py` — B.4 stills module test (both models)
- `tools/gpu_profile.py` — B.5 per-model time/VRAM profile
- `tools/run_b1_test.sh` — terminal wrapper for the H3 test
