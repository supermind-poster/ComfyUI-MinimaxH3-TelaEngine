# H3 Studio

**English** | [Русский](README.ru.md)

H3 Studio is the timeline add-on inside `ComfyUI-TelaEngine` (`h3studio/`). It lets you edit a multi-segment MiniMax H3 timeline, generate it one segment at a time, preview takes, and assemble the final MP4.

- Base TelaEngine nodes (loaders, sampler, refine, joint render, etc.) are documented in the [pack README](../README.md).
- Node screenshots live in [`../docs/nodes/`](../docs/nodes/); the full editor is shown below.

![H3 Studio editor: timeline, preview monitor, Prompt & Cast inspector](../docs/ui/editor.png)

## Install & open

No separate install: it is loaded by `ComfyUI-TelaEngine/__init__.py`; restart ComfyUI after updating the pack. Ready workflows are in `h3studio/workflows/` and synced to `ComfyUI/user/default/workflows/` (base TelaEngine workflows are in `../workflows/`). Every Tela workflow includes a **Tela H3 Engine Installer** node: click **Install Tela** or **--force reinstall** there to download/update the engine with live progress (no terminal needed; see the pack README).

## Studio nodes

| Node | Purpose | Inputs -> Outputs |
|---|---|---|
| **H3 Studio Timeline** (`H3StudioTimeline`) | Timeline editor + planner (plan only). One `project_name` (base folder) owns all folders and numbered outputs. | **In:** `timeline_data`, `width`, `height`, `project_name`, `overlap_frames` **Out:** `plan`, `plan_json`, `upscale` |
| **H3 Studio Plan Conditioning** (`H3StudioPlanConditioning`) | Builds per-task latents, guides, audio and reference conditioning. | **In:** `plan`, `clip`, `vae`, `audio_vae` **Out:** `prepared` |
| **H3 Studio Sampling** (`H3StudioSampling`) | The only sampling-settings node. | **In:** `seed`, `steps`, `cfg`, `sampler_name`, `scheduler`, `sigmas`, `denoise`, `audio_denoise`, `video_shift`, `audio_shift` **Out:** `sampling` |
| **H3 Studio ControlNet Loader** (`H3StudioControlNetLoader`) | Loads a MiniMax H3 Fun ControlNet patch together with its strength/schedule. | **In:** `name`, `strength`, `start_percent`, `end_percent` **Out:** `model_patch` |
| **H3 Studio Plan Sampler** (`H3StudioPlanSampler`) | Samples prepared Stage 1 tasks (core or Tela) into latent bundles. | **In:** `prepared`, `sampling`; optional `model`, `model_patch`, `tela`, `preview` **Out:** `sequence`, `count`, `plan` |
| **H3 Studio Plan Upsampler** (`H3StudioPlanUpsampler`) | Stage 2 conditioning + sampling (core or Tela): `2k`, `2k_ic`, `2k_addguide`; optional temporal `de_rope` (frame-hold smear + exact 24 fps recovery at decode, spatial upscale only when `megapixels` differs from the draft); saves refined latent bundles. | **In:** `sequence`, `plan`, `mode`, `megapixels`, `auto_vram_windows`, `de_rope`, `sampling`, `clip`, `vae`, `audio_vae`, `prompt`; optional `model`, `tela`, `upscale_model`, `preview`, `base_video` **Out:** `sequence`, `count`, `plan` |
| **H3 Decode Takes** (`H3DecodeTakes`) | Decodes latent bundles into trimmed MP4 takes + `.mctx` sidecars (chunked for upscale bundles). | **In:** `sequence`; optional `vae`, `audio_vae`, `model`, `clip`, `color_lock`, `tela`, `preview`, `crf`, `window_seconds` **Out:** `sequence`, `count`, `plan` |
| **H3 AutoCut** (`H3AutoCut`) | Assembles decoded takes into one finished seamless MP4 using output names from the Timeline plan. | **In:** `sequence`, `plan`, `crf`; optional `output` (`final` / `upscale_final`), `level_lock*`, `crossfade*`, `audio_declick` **Out:** `path` |

## Typical workflow

```text
H3StudioTimeline -> H3StudioPlanConditioning -> H3StudioPlanSampler
-> H3DecodeTakes -> H3AutoCut
Stage 2:
H3StudioPlanUpsampler -> H3DecodeTakes -> H3AutoCut
```


## Timeline quick guide

- **Prompt track:** clips tile from frame 0. Toolbar: `+ Cut`, `+ Extend`, `+ Prepend`, `Split`, `Delete`. Extend-chain geometry is enforced live in the editor: root/cut clips snap to the H3 `17k+5` grid, extend clips snap to `51`-frame blocks (`39f pin + 51k shared AV grid`); loaded timelines with arbitrary extend lengths are repaired automatically and show the snapped lengths/status. Extend joins use a **soft hold** (`mask_ramp_frames=10`, `mask_ramp_edge=0.4`, `mask_hold=0`): the first 26 frames of the 39-frame context stay pinned, the last 13 frames are partially re-rendered and delivered as a transition (replacing the parent's last 13 frames), and audio gets an 8-tick half-cosine release ramp before the join — so both picture and sound blend into the next segment instead of hard-cutting. `Delete` and `Delete track` ask for confirmation before removing anything. `Undo` / `Redo` (or `Ctrl+Z` / `Ctrl+Y` in the editor) step through the last 80 timeline changes, including deleted segments and deleted IC Audio tracks. Insert a clip between clips with the `+` handle in the strip above the prompt track; a `+` before the first clip prepends a new first clip (existing clips shift right, durations unchanged). The insert dialog shows frames and seconds.
- **Clip editing:** drag a clip to reorder; drag its edges to trim; `Trim` toggles ripple trim: editing the selected clip changes only its own length, every other clip keeps its length and following clips shift on the timeline (total length changes). `Lock length` prevents trimming; `Lock` (toolbar, `Lock segment` in the Prompt tab or right-click) protects a segment from trimming, moving/reordering, splitting and deleting until unlocked; `Magnet` snaps to segment edges, playhead, timeline ends and 0. Right-click a clip for prompt/delete actions.
- **Cut mode (non-destructive take cuts):** toggle `Cut mode` in the toolbar to edit the playback of an already generated take without re-rendering or changing its generation geometry. `Split` cuts the part under the playhead (`Snap cuts` ON snaps to the clip's legal grid: root/cut `17k+5`, extend `17k` local frames); drag clip edges to trim the first/last part; `Delete` removes only the selected part; `Reset cuts` restores the full `[0..gen_length)` range. Deleting all parts leaves a `NO OUTPUT` (0-frame) clip that can be restored; prompt clips, take files and cached takes stay untouched. Cuts live in `take_parts` / `gen_length` in timeline state and project JSON, survive `Regenerate selected`, and are recorded in Undo/Redo. The next newly generated or explicitly regenerated `extend` uses the parent's effective cut end (last active part end) as its anchor; existing child takes are never invalidated or auto-regenerated ? a moved cut simply plays the cached child as a hard cut. Output duration is always the sum of active parts.
- **Prompt editor:** double-click a clip (or `Edit prompt…`). `Normal` uses the six-section H3 prompt builder; `Talking Heads` (one mode for one or many speakers) opens the project prompt, Cast & Scene (scene image + crop canvas, speakers, shared pictures), IC audio tracks and the Talking Heads prompt/dialogue inside the segment editor. The builder remembers per clip whether the prompt was entered in `Raw text` or `Sections` and reopens in that view (a saved Raw prompt stays Raw even if it contains section labels). Per-clip pictures, videos, audio and RefMods live in `Media & RefMods`.
- **IC Video / IC Audio:** drag & drop video/image/audio files onto the timeline. IC Video is the aligned control/repaint guide; embedded video audio is shown in `IC VIDEO AUDIO`; explicit IC Audio tracks and speaker voices are mixed into the aligned audio guide. In **IC & ControlNet** three independent checkboxes (`in ref`, `in latent`, `in controlnet`) route the IC Video track to any of the 8 combinations: `in ref` slices the shared IC Video per segment into `ref_video_1` / `<Video 1>` (clip-owned videos shift to `<Video 2>..`); `in latent` encodes IC Video frames into the target repaint latent / image guide; `in controlnet` feeds IC Video frames to the HED/Canny/raw ControlNet hint when a `MODEL_PATCH` is wired to `H3StudioPlanSampler` with strength > 0. `in_controlnet` without `MODEL_PATCH` is ignored when combined with `in ref` / `in latent`, and rejected when it is the only option. Embedded IC Video audio remains an audio-guide fallback unless muted; tick `Anchor IC Video audio (ref_audio_1)` to also attach it as `ref_audio_1` (audio reference anchor) even when `in_latent` is off. `Off IC Video` / `Mute Audio` disable them without deleting clips. Audio mode (`exact` / `resample`) is one global setting.
- **Resolution:** the timeline card uses **aspect ratio + megapixels**, shows the resulting width×height rounded to a multiple of 32 (stored as standard width/height widgets). `overlap_frames` defaults to 39.
- **Node card:** always shows a fitted prompt-track mini timeline with segment colors/labels, a draggable playhead and Play/Pause/Stop controls. Click/drag the mini timeline to scrub; double-click it or click `Open Editor` to open the full editor.
- **Editor preview:** Play/Pause, Stop, Loop, seek bar and split Before/After view. Decoded takes play where available; missing parts show a placeholder card over IC Video/Audio.
- **Generation:** `Generate selected` fills missing clips in selected segments; `Regenerate selected` creates a fresh take only for selected segments while preserving the seams around them: the clip's own extend/prepend flags stay, a previous clip generated with prepend makes the regenerated clip an extend, and a following clip generated with extend makes it a prepend (chained selections follow the seams created along the chain); `Delete generation` clears the active take of a segment; `Restore take` opens a picker of **all previously generated clips** in the project folder — choose any clip, it does not have to match the segment number or prompt. Takes are sticky and immutable: every generation/regeneration/restore saves a new uniquely named clip file (`<prefix>_<clip label>_<time>_<token>`), old generations stay in the folder and can be restored later. Editing prompts/settings never overwrites old clips.
- **Long segments / VRAM:** one prompt clip stays one task. In the Studio Tela workflows the base-stage `Tela H3 Context Windows` node (the one feeding `H3StudioPlanSampler.tela`) is set to `type=single_pass`: per-segment tasks are kept, but there is no chunking inside a segment (each segment is one full single-pass render; may require more VRAM). The upscale/refiner Tela chains keep `obvpm` 5s/1.25s windows.
- **Stages and upscale:** Stage 1 generates base takes (`Generate selected` / `Regenerate selected`). Stage 2 is a single toggle button on the timeline node card next to `Open Editor` (`Upscale: OFF / ON`): it flips the boolean output `upscale` (3rd output) of `H3StudioTimeline`, which is wired to `H3StudioGroupMute` sitting inside the workflow's Stage 2 Frame (visual group, not a subgraph). `H3StudioGroupMute` mutes (`Never`) every node in the Frame it sits in while the wired value says OFF, and restores only the nodes it muted; no per-node hardcoded bypass is involved. The workflow sets the mode: `tela_h3_*` workflows are `2k`, `tela_h3_*_2k_ic` workflows are `2k_ic`. While Upscale is OFF the node is bypassed and the workflow runs the base flow only; while ON it runs the refine pass from the already generated base takes (no base sampling; missing base takes raise a clear error). Tela workflows are laid out in three Frames (visual groups, not subgraphs): `1 - Model load`, `2 - Stage 1 - Base generation`, `3 - Stage 2 - Upscale (bypass toggle)`; core workflows have the first two. Tela workflows include two refiner LoRA configs (`tela` for 2k and `tela_2k_ic` for 2k_ic). There are no core upscale workflows — core `h3_*` workflows stay pure core.

## Project files

Each run creates a numbered `output/<project_name>/project_NNN.json` snapshot (timeline state, settings, per-task status/plan, preview manifest). `NNN` is shared by that run's `final_NNN.mp4` and `refined_final_NNN.mp4` outputs. The project layout is automatic:

```text
output/<project_name>/
  refs/                     # copies of all input images / audio / video (+ _generated crops)
  stage_one/
    _preps/  _latents/  _conds/  segment_videos/
  stage_two/
    _preps/  _latents/  _conds/  segment_videos/
  project_001.json ...
  final_001.mp4 ...
  refined_final_001.mp4 ...
```

Stage 1 preps/latents/conds/segment videos go to `stage_one`, Stage 2 to `stage_two`. When take cuts are present the sampler writes `output/<project_name>/stage_one/_preps/_take_cuts.json`; `H3DecodeTakes` reads it and emits obvpm-compatible cut lines (`path @ enter..exit`) for the final assembly, while no-cut projects keep plain path lines. Studio HTTP routes live under `/h3studio/timeline/*` (`project`, `preview`, `upload`, `media`, `media_info`, `delete_take`, `restore_take`, etc.).

## Files & tests

- `nodes_timeline.py` — timeline planner, conditioning, sampler, ControlNet loader, plan upsampler (core/Tela, 2K / 2K IC / 2K AddGuide), project routes.
- `timeline_model.py`, `extend.py`, `grid.py` — timeline state, geometry and audio helpers.
- `web/h3_timeline.js` — timeline editor, node card mini-timeline, prompt editor and preview.
- `workflows/` — ready Studio workflows.
- `README.ru.md` — Russian version of this file.

Run tests from the pack folder with ComfyUI's Python (no GPU needed):

```powershell
python -X utf8 h3studio/tests/test_timeline.py
python -X utf8 h3studio/tests/test_tela.py
python -X utf8 h3studio/tests/test_refine.py
python -X utf8 h3studio/tests/test_lazy_prep.py
node --check h3studio/web/h3_timeline.js
```
