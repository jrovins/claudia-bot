# First-Clip — Refinement Round 1: Notes, Diagnosis & Plan
> Official: `../docs/97-local-gpu.md`.


_Captured 2026-12-17. Project: `~/slop/projects/first-clip`. Master: `out/master.mp4` (30 s, 1920×1080)._

The owner re-watched the master and collected a list of issues. Per the standing directive, **all changes are held** until this list is complete, then done in **one batched pass** (board redesign + audio-anchor test + all re-renders together). This doc captures the notes, the confirmed diagnosis for each, and the batched plan. **All issues are now confirmed (2026-12-17) — ready to implement.**

> **Disk-state note (verified 2026-12-17):** the board is still the OLD board (s003–s005 interior singing stills, s006 a still), sections are still old, **c06 has no delivered take**, and the master is the double-anchored-takes master (c01a-t4/c01b-t2/c02a-t5/c02b-t3). No board redesign or re-render has happened yet. **Render-batch blocker (RESOLVED IN PRINCIPLE):** Ollama is a system service. **jrovins will grant sudo (no password) to start/stop the ollama service**, so I can `sudo systemctl stop ollama` before each render batch and `sudo systemctl start ollama` after — guaranteeing the A4000s are free. Until that's set up, renders can only launch when I'm certain nothing is using Ollama (no live client, no agent turns, no heartbeats). Revisit the handoff design once sudo is in place.

---

## 1. The notes (owner, 2026-12-17)

| # | Song time | What the owner saw | What they want |
|---|-----------|--------------------|----------------|
| 1 | 0–2 s (s001, c01a) | She is moving her mouth like she's singing | A `--far` very wide shot — driver barely visible, **no mouth movement**, camera stays wide (no zoom) |
| 2 | 4–6 s (s002, c01b) | Switches back to a frozen interior "2D composite" with the road moving | This is still the intro — it should be driving, and it should **not be synced** |
| 3 | 8–18 s (s003/s004/s005) | A series of 3 stills, some with effect overlays | Still the intro — **we don't need the stills** |
| 4 | 18 s (s006, vocal starts) | Switches to a still, but the vocal starts here | A **singing face from the very first word** |
| 5 | sung clips (c02a/c02b) | Visible singing, but lip-sync is really off | Fix the lip-sync (owner asked: is there a time-alignment we can do?) |
| 6 | sections | Shows two intros; really it's all one intro to 18.45 s, verse1 from 18.46 s, **no chorus** (verse runs to the end) | Fix the section map |

---

## 2. Diagnosis (confirmed against disk state)

### Root cause: the board's section model is misaligned with the song

The board currently paces shots by these sections:

| section | time | shots |
|---------|------|-------|
| intro   | 0–7.73   | s001, s002 |
| intro2  | 7.73–14.19 | s003, s004 |
| verse1  | 14.19–22.80 | s005, s006 |
| chorus1 | 22.80–30   | s007, s008, s009 |

But the **first sung word is "City" at 18.46 s.** So the real structure is:

| section | time | sung words |
|---------|------|------------|
| intro   | 0–18.45  | **none** (instrumental) |
| verse1  | 18.46–30 | all 21 words |

The board thinks "singing" starts at 14.19 s (verse1) and there's a chorus at 22.80 s. In reality there is **no singing until 18.46 s** and **no chorus**. This single misalignment explains most of the issues:

- **Note 3 (8–18 s stills):** s003/s004/s005 are labeled "singing while driving," but there are **no sung words there** (first word is 18.46 s). The board invented singing in the instrumental intro and gave those shots interior close-up stills + 2.5D effect treatments.
- **Note 4 (18 s still):** s006 is the **first sung line** ("City lights are fading out," 18.46–22.18 s), but the board assigned it a **still** (p006, "stills-in-rhythm") instead of a sung clip. So the song sings while we show a frozen plate.
- **Note 5 (lip-sync):** the sung clips (c02a/c02b) are H3 clips; H3 sings its **own** performance of the audio window, not a copy of the song. The master plays the real song, so the mouth (locked to H3's audio) is off.

### Per-issue detail

**Note 1 — c01a mouth movement.** c01a (s001, 0–3.96 s) is a motion clip on plate p010 (wide roadster). The render shows her mouth moving as if singing. Fix: change the prompt to a `--far` very wide shot (driver barely visible, no mouth movement, camera stays wide, no zoom) + re-render.

**Note 2 — s002 frozen composite.** s002 (3.96–7.73 s) is assigned c01b, but c01b's own audio window is `song_t0=7.728, needed=[7.728, 18.495]` — i.e. c01b was planned for **7.728–18.495 s (s003–s005), not s002**. The clip's audio window does not align with s002's time range, so the sync engine treats it as divergent and the shot degrades to a plate/2.5D-parallax fill (the "frozen composite with the road moving"). Root cause: the board assigned c01b to s002 even though c01b doesn't cover s002. Fix: re-plan the intro clips so each covers its own shot's time range, and **don't sync-cut motion clips** (they have no sung words; the master plays the real song's audio anyway).

**Note 3 — 8–18 s stills.** s003/s004/s005 (7.73–18.49 s) are interior stills (p003/p004/p005) with 2.5D treatments (`layer-separation`, `depth-as-image`, `diagram-over-image`). The "effects" are **board-assigned 2.5D treatments**, not auto-generated — each still gets one from the treatment vocabulary to give it motion. These shots should be driving, not interior singing stills. Fix: board redesign. (Open question: real H3 driving video vs. wide driving stills — see §4.)

**Note 4 — 18 s still.** s006 (18.46–22.80 s) is the first sung line but is a still. A sung clip **c06 already exists** (`kind=sung, song_t0=18.2, needed=[18.495, 22.802]`, locked) but is **not in the EDL** — the EDL plays plate p006 for s006. Fix: render c06 (with the audio-anchor fix, §3) and point s006 at it.

**Note 5 — lip-sync.** H3 generates its own soundtrack (verified: c02a-t5 measures **NCC 0.03** against the song = a different performance, not a shifted copy). A single time-shift cannot fix a differently-phrased performance. **Fix: anchor the real song's audio** via `MiniMaxH3AddGuide` (audio input at frame 0 and the midpoint), so H3's soundtrack is forced to *be* the real song and its mouth (locked to that audio) matches the master. For **sung** clips: image anchor @f0 only (identity) + audio anchor @f0 + @midpoint — do **not** pin the plate at the midpoint (the plate has a closed mouth → would force her mouth shut mid-line). For **motion** clips: keep the double image anchor. This is a testable hypothesis, not a guarantee — test on c02a first (measure face-NCC + lip-sync NCC + owner's eyes) before adopting for all sung clips.

**Note 6 — sections.** Fix: `slop song sections --set "intro@0,verse1@line1"` (one intro to the last instrumental bar, verse1 from the first sung line "City" at 18.46 s, no chorus). This rebuilds the sections, marks the board stale, and lists the shots to re-check (the lead-written board is not auto-rewritten).

---

## 3. The audio-anchor change (implementation detail)

In `claudia-bot/slop/gen/comfyui.py`, `build_workflow` currently adds two `MiniMaxH3AddGuide` nodes (plate image @f0 and @`length//2`) chained into the KSampler `positive`. Extend it:

- **Sung clips:** image anchor @f0 only; **add** audio anchors (the clip's `ref_audio` = the real song window) @f0 and @`length//2`. Do not pin the plate at the midpoint.
- **Motion clips:** unchanged (double image anchor, no audio anchor).

The `AddGuide` node takes an audio input and a `frame_idx`; it is chainable. The clip's `ref_audio` (e.g. `audio/windows/c02a.wav`) is the real song window, so anchoring it forces H3's soundtrack to match the song.

Test battery: re-render **c02a** with the audio anchor, then measure (a) identity — face-NCC vs plate at frames 1/24/48/96/123, and (b) lip-sync — audio-NCC of the rendered clip's soundtrack vs the real song window, plus the owner's eyes. Adopt for all sung clips (c06, c02a, c02b) if it holds.

---

## 4. The batched plan (one pass, in sequence)

Each H3 render is ~13 min cold (one GPU hand-off per clip, in sequence). The full pass:

**Step 0 — Fix the sections** (owner-confirmed, Note 6)
- `slop song sections --set "intro@0,verse1@line1"`
- Rebuilds sections; marks the board stale; lists shots to re-check.

**Step 1 — Redesign the board** (Notes 1, 2, 3, 4)
- s001 (0–3.96 s): `--far` very wide driving, no mouth (c01a, new prompt).
- s002 (3.96–7.73 s): driving, its own clip covering this range (not c01b, which is misaligned).
- s003/s004/s005 (7.73–18.49 s): driving, **no stills, no singing** — _open question: real H3 driving video vs. wide driving stills (see §5)._
- s006 (18.46–22.80 s): **sung clip c06** (first sung line, singing face from the first word).
- s007 (22.80–26.58 s): sung clip c02a (re-render with audio anchor).
- s008 (26.58–28.72 s): sung clip c02b (re-render with audio anchor).
- s009 (28.72–30 s): "somewhere I can finally be" — _open question: sung clip vs. still (see §5)._
- Then: `slop lead` (canon/far) → `plates book` (re-expand `{lead}`/`{far}`) → re-render any plates whose prompt changed.

**Step 2 — Implement + test the audio anchor** (Note 5)
- Extend `build_workflow` (§3). Re-render **c02a** with the audio anchor; measure identity + lip-sync. Owner confirms before adopting.

**Step 3 — Re-render all affected clips** (one GPU hand-off each, in sequence)
- c01a (new `--far` prompt), the s002 driving clip, the s003–s005 driving clips (if real video), c06, c02a (audio anchor), c02b (audio anchor), and c09 if s009 becomes a sung clip.
- Motion clips: double image anchor, no sync-cut. Sung clips: image @f0 + audio @f0 + @midpoint.

**Step 4 — Rebuild the edit + master**
- `clip sync` each new take → `edit edl` (rebuild, picks best synced takes) → `edit export` → `render frames` → `render lyrics` → `render encode` → `render check` → new `out/master.mp4`.

**Step 5 — Owner review → safety scan → gate**
- Owner reviews the new master → `render/scan/` sheets + `slop review record` → `gate v1 yes`.

**Motion budget:** 36 s of motion available. Current EDL uses ~4.8 s. The redesigned intro (s001–s005 ≈ 18.5 s) + sung (s006–s009 ≈ 11.5 s) ≈ 30 s — within budget. H3 clips are ~5 s each, so the intro driving needs ~4 clips and the sung part ~3 clips (~7 renders total).

---

## 5. Owner confirmations (2026-12-17) — all open questions resolved

1. **s003/s004/s005 (8–18 s):** **real H3 driving video** (not stills).
2. **s009 (28.72–30 s, "somewhere I can finally be"):** **new sung clip** (one more H3 render).
3. **Audio-anchor approach:** **test on c02a first** (face-NCC + lip-sync NCC + owner's eyes) before adopting for all sung clips.
4. **c01a `--far` prompt:** **locked-off extreme wide, no mouth, camera stays wide, no zoom.**

**All issues confirmed. Ready to implement.**

---

## 6. Confirmation status

| Piece | Status |
|-------|--------|
| Note 6 — sections fix | **Confirmed** |
| Note 1 — c01a `--far` prompt | **Confirmed** (locked-off extreme wide, no mouth, camera stays wide) |
| Note 2 — s002 driving, no sync | **Confirmed** (part of board redesign) |
| Note 3 — s003–s005 driving, no stills | **Confirmed** (real H3 driving video) |
| Note 4 — s006 sung clip (c06) | **Confirmed** |
| Note 5 — audio-anchor lip-sync fix | **Confirmed** (test on c02a first) |
| s009 sung vs still | **Confirmed** (new sung clip) |

**All confirmed. Ready to implement.**


---

## 7. Implementation status (2026-12-17, post-rollback)

> The session was rolled back once (compaction failure). Sections + plan doc survived; the board/clip/code work was lost and is being redone. Status below reflects the **current disk state**.

### Done (no GPU needed)
- **Sections fixed:** `intro@0, verse1@18.50` (one intro to the last instrumental bar, verse1 from "City," no chorus).
- **Audio-anchor code** (`claudia-bot/slop/gen/comfyui.py` `build_workflow`):
  - motion clips → image anchor @f0 + @midpoint (double image anchor, unchanged)
  - sung clips → image anchor @f0 only + **real-song audio anchor @f0 + @midpoint**
  - Verified: node graph resolves for both kinds; existing tests pass.
- **Board redesign** (all 11 gates pass):
  - s001/s002 → c01a (extreme-wide driving, no mouth; c01a window 0–8 s covers both)
  - s003/s004/s005 → c01b (**interior driving, face visible, not singing**; 11 s covers the span)
  - s006 → c06 (sung, first line)
  - s007 → c02a, s008 → c02b (sung)
  - s009 → **c09** (new sung clip, "somewhere I can finally be")
  - Motion budget 36→37 s. Every clip's footage now covers its span (no plate fills).
- **Clips staged:** c01a (dur 8), c01b (dur 11, interior, start p003/9), c06 (dur 5), c02a (dur 5), c02b (dur 4), c09 (dur 4, new). All locked.
- **Board contact sheet** regenerated (`board/board.pdf`).

### Design decision — CONFIRMED (owner, 2026-12-17)
- **s003–s005 are interior driving (face visible), not exterior wide.** The `lead_share` gate requires her on screen ≥70% of the runtime; three exterior wide shots (driver barely visible) would drop it to ~38% and fail. Interior driving satisfies "real motion, no stills" **and** keeps her face on screen. **Owner confirmed this framing.**

### Remaining (needs Ollama stopped — the sudo blocker)
1. Re-render all 6 clips (c01a, c01b, c06, c02a, c02b, c09) — one GPU hand-off each, ~13 min cold.
2. **Audio-anchor test on c02a first** (owner's call): measure face-NCC + lip-sync NCC + owner's eyes before adopting for all sung clips.
3. `clip sync` each new take → `edit edl` → `edit export` → `render frames` → `render lyrics` → `render encode` → `render check` → new `out/master.mp4`.
4. Owner reviews new master → safety scan → `gate v1 yes`.

**Blocked on:** jrovins granting sudo to stop the ollama system service (so I can guarantee the A4000s are free for the render window).


### Render batch results (2026-12-18, Ollama stopped via sudo)
All 6 clips rendered (c01a-t6, c01b-t4, c06-t2, c02a-t8, c02b-t6, c09-t1). **The audio-anchor fix worked:**

| clip | old lip-sync NCC | new NCC | in-sync |
|------|------------------|---------|---------|
| c06  | — (no take)      | **0.82** | 99% |
| c02a | 0.03             | **0.94** | 100% |
| c02b | 0.05             | 0.44    | 62% |
| c09  | — (no take)      | 0.52    | 58% |

EDL: motion shots s001–s005 have **no holes** (no frozen composites). Sung shots have small sync gaps (edit fills them).

**Identity check (face-NCC vs start plate at the EDL's in-times):**
- c01a-t6: 0.997 / 0.997 — perfect
- c01b-t4: 0.998 / **0.088** / **0.042** — drifts after ~3 s (11 s clip; double-anchor only holds the first half)
- c06-t2: 0.973 / 0.358
- c02a-t8: 0.958 / 0.653 / 0.418
- c02b-t6: 0.828 / 0.609 / 0.596
- c09-t1: 0.448 / 0.641 / 0.479

**Open issue:** c01b (interior driving, 11 s) loses identity in the second half (s004/s005 frames). Proposed fix: split into two ~5.5 s clips (c01b + c01c), each anchored at frame 0 — identity holds through each. Needs one more render (~13 min).

Contact sheet for owner review: `review/edl_contact_2026_12_18.jpg` (plate + each EDL frame per clip).


### Pipeline done (2026-12-18) — NEW MASTER READY FOR REVIEW
`edit export` → `render frames` (720) → `render lyrics` (21/21) → `render encode` → `render check`.
- **New master:** `out/master.mp4` (31.9 MB, 1920×1080, 30 s) — flash PASS, history PASS, lyric gate 21/21.
- **c01b drift:** owner confirmed it's fine (she's the driver, not a clear face shot) — no split.
- Safety-scan sheets regenerated for the new takes (`render/scan/`): c01a-t6, c01b-t4, c06-t2, c02a-t8, c02b-t6, c09-t1.
- Review sheet: `render/sheet.jpg`.
- `render check --layers` advisory: 5 shots have <3 ordered layers (soft, not a hard gate).

### Next (owner)
1. Review the new master + scan sheets.
2. `slop review record render/scan/findings.json` (after filling in findings).
3. `gate v1 yes`.


### Re-render + new master (2026-12-18 ~05:00)
Owner review of the first new master: (a) starting clip still lip-syncing + too close — needed extreme wide `--far`, no lip movement; (b) s006 (18 s) looked FLUX-rendered and didn't match the others (the Qwen-only decision was lost in the rollback — c06's start plate p007/8 was FLUX).
- **c01a-t7**: hardened prompt (EXTREME WIDE, car tiny, no face, no lip movement).
- **c06-t3**: start plate p007/8 (FLUX) → p006/6 (Qwen, the board pick). Lip-sync NCC 0.82, 99%.
- New master: `out/master.mp4` (31.9 MB, 30 s) — flash PASS, history PASS, lyric gate 21/21. Scan sheets + review sheet regenerated.
- All other start plates were already Qwen (c02a=p007/10, c02b=p007/9, c01a=p010/2, c01b=p003/9, c09=p009/9).


---

## 8. New intro rework (2026-12-18)

> Owner directive: rework the intro to start with p11/2 (aerial) ~3s, then p10/4 (extreme wide) ~4s, then p10/2 (wide, face visible) 4-5s. Fill the remainder with existing (interior driving). Re-render with the silent-audio fix (no audio on motion clips → no false singing movements).

### Design
| Shot | Time | Clip | Plate | Lead | Notes |
|------|------|------|-------|------|-------|
| s001 | 0–2.88 s | c01c (new) | p011/2 (aerial) | No | aerial establishing, no face |
| s002 | 2.88–7.73 s | c01d (new) | p010/4 (extreme wide) | No | car small, driver barely visible |
| s003 | 7.73–12.04 s | c01e (new) | p010/2 (wide, face) | Yes | face visible, not singing |
| s004 | 12.04–17.96 s | c01b (existing) | p003 (interior) | Yes | interior driving, face visible |
| s005 | 17.96–22.80 s | c06 (sung) | p006 | Yes | "City lights are fading out" |
| s006 | 22.80–26.58 s | c02a (sung) | p007 | Yes | "I'm driving with the windows down" |
| s007 | 26.58–28.72 s | c02b (sung) | p007~1 | Yes | "Every mile is taking me" |
| s008 | 28.72–30.0 s | c09 (sung) | p009 | Yes | "somewhere I can finally be" |

### Changes from previous board
- **Removed** c01a (old extreme-wide, 8s, covered s001+s002). Replaced by c01c + c01d.
- **Added** c01c (aerial, 5s), c01d (extreme wide, 5s), c01e (wide face, 6s).
- **c01b** now covers only s004 (12.04–17.96s), not s003–s005.
- **s004/s005 boundary** moved to 17.96s (beat before "City" at 18.46s) so the "City" device lands in s005 (sung).
- **Motion budget** bumped to 45s (owner: flexible).
- **silent_audio=true** on all motion clips (c01c, c01d, c01e, c01b).
- All 11 gates pass. Every clip's footage covers its span.

### Clips to render (new)
- c01c (5s, aerial, p011/2) — new
- c01d (5s, extreme wide, p010/4) — new
- c01e (6s, wide face, p010/2) — new
- c01b (11s, interior, p003/9) — re-render (old take is pre-silent-audio)

### Clips already rendered (no re-render needed)
- c06 (5s, sung) — take-2/3, NCC 0.82
- c02a (5s, sung) — take-8, NCC 0.936
- c02b (4s, sung) — take-6, NCC 0.444
- c09 (4s, sung) — take-1, NCC 0.52


### Render batch result (2026-12-18)
- c01c take-1: delivered, sync NCC 0.02 (silent audio, expected), cut 0.1897 s
- c01d take-1: delivered, sync NCC 0.03, cut 6.6514 s
- c01e take-1: delivered, sync NCC 0.02, cut 10.69 s
- c01b take-4: delivered, sync NCC 0.06, cut 10.4208 s
- EDL rebuilt, engine assets exported, frames rendered (720), lyrics gate 21/21, master encoded, flash PASS, history PASS.
- New master: out/master.mp4 (30.0 s, 1920x1080).


### Intro rework — resolved (2026-12-19)
Owner issues: (1) aerial car not moving, (2) extreme-wide car not moving at start, (3) false singing on the wide-face clip.
Fixes:
- **Prompts**: dropped "moving in time with @Audio1" (audio was silence); car described as already driving the whole clip + slow push-in.
- **No audio reference** (bbbc61b): silent motion clips drop `ref_audios` + `audio_vae` and the auto-append no longer says "sings to <Audio 1>". Root cause of both the still-car and the false mouth.
- **Single anchor** (4cfa899): `single_anchor=true` on c01c/c01d pins the start plate at frame 0 only (drops the midpoint pin that dragged the scene back). Face clips keep the double anchor.
Re-rendered c01c/c01d/c01e, synced, rebuilt EDL, re-rendered master. **Owner verdict: "master is good, thank you."**
