# ComfyUI-TelaEngine — node reference

All nodes live in the **tela** category. The configuration flows as an opaque
`TELA_CONFIG` value: `Tela H3 Load Diffusion` creates it, each
`Tela H3 Load LoRA Stack` appends to it, `Tela H3 Sampler` consumes it.

Shared concepts first, then the per-node reference.

## Shared concepts

### Engine options & per-run reset

Every sampler run assembles a self-contained option list that starts with
`reset=on`. This matters because `tela_set` *merges* into the previous run's
options in the engine: without the reset, a removed LoRA or a step-cache
toggled off would silently inherit the last run's values. With the reset,
what you see in the nodes is exactly what runs.

Precedence inside the assembled list: `reset=on`, `checkpoint=…`, loader
options (widgets + `extra_options`), auto `models=<ComfyUI root>` (only when
not set explicitly and no `COMFYUI_MODELS`/`TELA_MODELS` env), LoRAs, then
`steps=…`, `decode=off`, sampler-appended `preview=…` and `shift=…`.

Target engine: **Tela v0.6.0** (C ABI v5; request layout unchanged since
PR #500). v0.6.0 adds the unified host/VRAM memory ledger, streaming decode,
Windows WDDM/NTFS robustness and H3/INT8 quant-loading fixes, while `window-*`
engine options remain native-windowed-CLI only (not request mode). Its Windows
DLL links the three bundled codec-gazer DLLs avcodec-59/avformat-59/avutil-57
(install.py copies them). Install or upgrade with
`python install.py --download --force` (`--cuda cu134` default,
`--cuda cu128` fallback) or `--source <v0.6.0 bin dir>`.

### LoRA application: `:fold` vs `:branch`

- BF16/INT8 checkpoints: LoRAs are emitted plain (`lora=<path>:<strength>`)
  and the engine folds them (default).
- Pre-quantized self-contained W4A4/NVFP4 checkpoints: fold is rejected by
  the engine, so the sampler detects the packed blocks from the safetensors
  header (`blocks.0.attn.qkv_proj.q_weight`, resp. NVFP4 scale tensors) and
  emits `lora=<path>:<strength>:branch` automatically.
- Curve-form (pruned) checkpoints: dense `adaln_proj` LoRA adapters would be
  skipped by the engine as unmatched. The LoRA Stack ports them to
  `.diff`/`.diff_b` in the checkpoint's `adaln_t_table` basis (cached under
  `models/h3_adaln/ported/`, alpha/rank scale baked in) and strips ComfyUI
  metadata blobs (`*.config`) that would otherwise misclassify the file.

### Windowing (Tela H3 Context Windows)

Windowing settings live on the `TELA_CONFIG`, set by the separate
**Tela H3 Context Windows** node chained after the LoRA stack and before
the sampler (`Load Diffusion -> LoRA Stack -> Context Windows -> Sampler`).
Its first input is `type` — a dynamic combo that only shows the settings of
the selected type:

- **`off`** — passes the config through untouched (as if the node were
  bypassed) and shows no extra settings. Automation-friendly: the prompt
  needs only `type: "off"`. The sampler then behaves exactly as it does with
  no Context Windows node on the config (the legacy default below).
- **`comfy`** — Tela's H3 context-window plan (`context_length` /
  `context_overlap` in pixel frames on the `17n+5` grid; the window length is
  snapped like Tela's `window-frames`, the stride follows Tela's
  `choose_window_stride`, and a clip shorter than 12 latent steps / off the
  5n+2 grid / fitting one window renders as a single request).
  **Current engine limitation:** Tela's request mode does not run per-step
  MultiDiffusion (`--window-frames` / `window-blend` / `window-rope` are
  ignored for request-mode renders; the engine only windowed native CLI
  renders). The pack therefore renders the plan as **outer windows**: one
  request per window, all windows sharing one full-video noise draw (identical
  noise over overlaps), each window carrying its own timeline slice of
  video/audio, its own conditioning, and keyframes cropped to the window; the
  window outputs are then fused with linear overlap ramps (video and audio;
  audio slices follow Tela's window-audio bounds). This approximates
  ComfyUI's H3 Context Windows layout, but it is **not** per-step blended
  MultiDiffusion — seams can be softer/harder than the native Tela windowed
  renderer.
  `window_blend` (`auto`/`average`/`pin`/`warmup`), `sequential_steps`,
  `carry_frames` and `window_rope` (`local`/`global`) are validated and traced
  but **not applied** by this request-mode fallback; true per-step windowing
  needs Tela request-mode windowing support.
  `prefix_noise_aug` (0..0.5) *is* supported in request mode: pinned video
  rows (`noise_mask` 0 / hard continue anchor) use pin timestep
  `1 - min(aug, sigma)` instead of 0.999.
  `split_cond` allows multiple conditioning entries (e.g. `Conditioning
  Combine`): each window gets the conditioning selected by its center ratio
  `(start + end - 1) / (2 * total_steps) * n_conds`, like ComfyUI's
  `split_conds_to_windows`. It needs at least 2 windows (otherwise the
  sampler raises). `split_mode=blend` fuses the whole window grid with linear
  overlap ramps (adjacent conditioning regions cross-blend over their window
  overlap); `split_mode=cut` blends inside each conditioning region and hard
  cuts video at the next region's start, with a 4-tick audio crossfade. Each
  window still runs as its own request (no per-step MultiDiffusion).
- **`obvpm`** — outer per-clip anchored windows (ported from OBVPM's H3
  Context Windowing). `window_seconds` → clip-shaped `5k+2` latent window,
  `overlap_seconds`; with a multi-clip joint table (`obvpm_h3_joint`) each
  clip gets its own run of windows over the rows it owns, anchored at its
  junction, with the conditioning switched only over held heads (extend /
  prepend pins), and long clips split by static cycle-aligned windows. With
  ordinary single conditioning the same fields produce regular
  cycle-aligned sliding windows. Each window is a separate Tela render;
  overlaps blend with pyramid weights computed from the actual overlaps, one
  shared noise draw keeps overlap noise identical, audio is placed per
  window.
- **`auto`** (default) — shows both groups and picks `obvpm` when the
  conditioning carries a multi-clip joint table, otherwise `comfy`.

The node's inputs are a V3 `DynamicCombo` (`COMFY_DYNAMICCOMBO_V3`): the UI
renders only the settings of the chosen type (`off`: none; `comfy`: frame
window settings; `obvpm`: seconds window settings; `auto`: both groups).
In API prompts the nested settings are keyed `type.<name>` (e.g.
`type.context_length`), and all of them are optional (defaults apply).

With no Context Windows node on the config the sampler keeps the old
default: a multi-clip joint timeline windows per clip (one anchored window
per clip, held-head cap 1.25 s); everything else sends one request. Tela's
request mode does not engage the engine's own VRAM auto-windowing either, so
for long clips use `Tela H3 Context Windows` (comfy outer windows or obvpm)
to keep each request small.

Extend vs prepend vs splice, in table terms: an *extend* clip's raw span
starts before its junction inside the parent (held head before the junction,
owned by the parent); a *prepend* child owns rows before the junction and
its held tail reaches into the parent's head; a plain *splice* has spans
touching at the junction (or a gap) with no shared rows — a hard cut, which
anchored windows leave untouched. Loop wrap ties (`wrap_tie`: the last take
holds the first clip's window at its tail) are **not** handled by this
sampler; the two copies are refined independently and detail can jump at
the wrap.

### Masks (pins)

If the input latent carries a `noise_mask`, it is canonicalised to the
engine shapes (`[24,T,H,W]` video, `[32,2,Ta]` audio; accepts `[t]`, `[2,t]`,
`[1,2,t]`, `[1,1,T,H,W]`, …). Mask `0` = preserve (the clean latent is held),
`1` = generate. In windowed runs masks are sliced per window. Spectral mode
rejects masked runs (it requires a pure-noise start).

The optional `continue_latent` input adds a Tela-style `--extend` anchor: in
hard mode it writes the anchor into the clean latent and pins its rows
(`noise_mask` 0), and conflicts with a different pre-existing pin raise an
error; the anchor rows are restored bit-exact after window blending and
partial-sigma inverse scaling. Video-only / silent anchors need no audio
grid alignment.

### VRAM lifecycle

The engine handle is opened once and cached (with its weights) between
renders; repeat renders skip the cold load. `tela_free_vram` runs after
every render (parks heaps). Pressing ComfyUI's *Unload model and cache*
button — or OOM recovery, or `DISABLE_SMART_MEMORY` — closes the handle via
a hook on `comfy.model_management.unload_all_models`, fully releasing engine
VRAM without restarting ComfyUI. The next render reopens it (checkpoint
reload from disk). Note the sampler also unloads ComfyUI's own models
before opening the engine, so small cards have headroom for the preflight.

### Preview

With a preview option connected, the engine TAE-decodes the denoised latent
each step. The sampler sends each step's frames as a live looping animation
(APNG, GIF fallback) in the progress preview — pre-encoded, because the
server encodes the preview tuple as a single still PIL frame itself.
Frames are downscaled to 128px; fps is the engine's (or the Preview node's
`fps`). Older `libtela` builds without `tela_get_preview_frames` fall back
to a single 128px JPEG thumbnail per step. No preview node connected (or
bypassed/muted) = explicit `preview=off` — the engine's `auto` default
would otherwise turn preview on by itself.

---

## Tela H3 Engine Installer (`TelaH3EngineInstaller`)

Standalone visual installer card included in every Tela workflow. It has no inputs or outputs and is not connected to anything: use its buttons directly on the canvas.

- **Install Tela** — runs `install.py` (copies a local Tela install if found, otherwise downloads the latest GitHub release) and shows live progress/state in the node.
- **--force reinstall** — runs `install.py --download --force`, replacing `bin/` with the latest release.
- **CUDA selector** — `cu134` (default) or `cu128`.

The node asks `/tela/installer/start` to run the installer as a background process and polls `/tela/installer/status` for phase, percentage, log tail and installed engine status. Downloaded release archives are cached under `ComfyUI/temp/tela-install-cache/` so a retry after a busy-DLL error does not download them again; ComfyUI clears its `temp/` directory on startup.

## Tela H3 Load Diffusion (`TelaH3LoadDiffusion`)

Checkpoint + engine optimisation config. Output: `TELA_CONFIG`.

| Input | Type | Default | Purpose |
|---|---|---|---|
| `checkpoint` | combo | *(empty)* | Checkpoint from `models/diffusion_models` (dropdown, subfolders included), resolved to a full path. |
| `model` | MODEL (opt.) | — | Checkpoint hint used only when the dropdown is empty (reads the loader path from a ComfyUI MODEL object). |
| `quant` | combo | `dit=int8` | DiT precision: `dit=int8`, `dit=w4a8`, `dit=w4a4`, `dit=nvfp4`, `dit=bf16`. Self-contained W4A4/NVFP4 checkpoints need `dit=w4a8`/`dit=w4a4` (resp. `dit=nvfp4`). |
| `text_quant` | combo | `int8` | Text-encoder precision (`int8`/`bf16`/`int4`/`auto`). |
| `spark` | combo | `on` | Spark-H3 sparse attention. |
| `spark_topk` | float | 0.2 | Spark top-k fraction (only when spark on). |
| `spark_warmup` | float | 0.2 | Spark warmup fraction (only when spark on). |
| `spectral` | combo | `off` | Spectral Tracing. `on` = engine default delta; advanced schedules (`fixed:<schedule>`, tuned deltas, `speed`) go through `extra_options`. Requires a pure-noise start and no denoise mask (the sampler errors otherwise). |
| `qkv_chunk` | combo | `auto` | QKV chunk rows (multiple of 64, `auto`, or `off`). |
| `swiglu_quant` | combo | `on` | Quantized SwiGLU MLP path. |
| `cuda_graph` | combo | `off` | CUDA graph capture (`off` pairs with streamed blocks on small-VRAM cards). |
| `step_cache` | combo | `off` | Step/block reuse cache: `reuse`, `tea`, `taylor`, `liteca`. `liteca` requires a recent `tela.dll`; older builds reject it. |
| `vram_budget` | string | *(empty)* | e.g. `3gb`, `8gb`, `3.6` (bare number = GiB); empty = engine default. |
| `extra_options` | string | *(empty)* | Raw Tela `key=value` options, space separated — e.g. `reuse-blocks=4`, `attn=fp8`, explicit `models=`, or native-CLI windowing (`window-frames=241 window-overlap=24 window-blend=pin`; `window-*` options are ignored by request-mode renders — use `Tela H3 Context Windows`). Raw ControlNet options `controlnet=<file>[:strength[:start[:end]]]`, `control=<media>` (normally supplied by `TelaH3Sampler`). |

`quant_norm` / `attn_gate` / `mlp_gate` / `pdl` are automatic engine
fusions — no widgets exist for them.

## Tela H3 Load LoRA Stack (`TelaH3LoadLoraStack`)

Appends LoRA rows to a `TELA_CONFIG`. Standard ComfyUI LoRA nodes patch
ComfyUI's weights only and have no effect on Tela — use this node instead.
Chain stacks to accumulate more LoRAs.

| Input | Type | Default | Purpose |
|---|---|---|---|
| `tela` | TELA_CONFIG | — | Output of Load Diffusion or a previous stack. |
| `loras` (rows) | group | 1 row | Per row: `lora_name` (dropdown of `models/loras`, subfolders included, resolved to a full path), `strength` (0 = skip, negative inverts), `enabled` (off = skip). |
| `tela` (out) | TELA_CONFIG | — | Config with the LoRAs appended. |

On curve-form (pruned) checkpoints, rows whose files contain dense AdaLN
adapters are ported automatically (see *Shared concepts*). LoRAs passed raw
through the loader's `extra_options` are not resolved/ported — give those a
full path yourself.

## Tela H3 Sampler (`TelaH3Sampler`)

KSampler replacement. Repacks conditioning + AV latent into a Tela DiT
request, runs the full DiT with `decode=off`, returns the denoised AV latent
for the stock `VAEDecode`. Supports T2VA, Ref2VA (`minimax_refs`) and FL2VA
(`minimax_keyframes`). No CFG widget (MiniMax H3 has none). Sampling setup
is external: the sampler selection and the SIGMAS schedule come in as inputs.

| Input | Type | Default | Purpose |
|---|---|---|---|
| `tela` | TELA_CONFIG | — | Loader/LoRA-stack/Context-Windows config. |
| `positive` | CONDITIONING | — | Single conditioning (text states + tags + refs/keyframes). Multiple entries (e.g. from `Conditioning Combine`) are accepted only with `Tela H3 Context Windows` `type=comfy`/`auto` and `split_cond` enabled (each window gets the entry selected by its center). Scheduled/multi-keyframe CLIP conditioning is not supported. |
| `latent_image` | LATENT | — | MiniMax H3 AV latent (nested video+audio). Full schedule (sigma0=1) starts from noise; a partial schedule starts from the input latent noised to `sigmas[0]`; `noise_mask` steps are preserved. |
| `seed` | int | 0 | Noise seed. |
| `tela_sampler` | combo | `euler` | Tela denoising sampler (`lcm`, `euler`, `piflow`, `res_multistep`, `res_2s`, `er_sde`, `euler_ancestral`, `dpmpp_2m`, `dpmpp_2m_sde`, `dpmpp_3m_sde`). Connect `Tela Sampler Selector` or pick directly. |
| `sigmas` | SIGMAS | — | Standard descending SIGMAS tensor from `Tela Basic Scheduler`, a ComfyUI scheduler, `SplitSigmas`/`SplitSigmasDenoise`, `ManualSigmas`, etc. Step count is `len(sigmas)-1`. A schedule ending above 0 gets ComfyUI's inverse noise scaling (`x / (1 - sigma_last)`) so high-sigmas output can be chained into a low-sigmas pass; hard `continue_latent` anchor rows stay unscaled. An empty or single-sigma schedule (denoise=0, or `SplitSigmas` cutting past the last sigma) runs zero steps and returns the input latent unchanged, like stock ComfyUI. |
| `video_shift` | float | 12.0 | Video-grid flow shift (`shift_video`); match the scheduler's `video_shift`. |
| `audio_shift` | float | 3.0 | Audio-grid flow shift (`shift_audio`); `audio_scale = video_shift / audio_shift`. |
| `preview` | TELA_PREVIEW (opt.) | — | TAE preview from `Tela H3 Preview`. Unconnected/bypassed = off. |
| `continue_latent` | LATENT (opt.) | — | Previous AV latent to continue (tail) or prepend (head), like `tela --extend <latent>`. Settings come from `Tela H3 Continue` on the config (defaults without it: tail, 39 frames, at 0, audio on, hard lock). Unconnected = normal generation. |
| `model_patch` | MODEL_PATCH (opt.) | - | Optional MiniMax H3 Fun ControlNet patch from `ModelPatchLoader`; its source checkpoint is passed to Tela as `controlnet=...`. |
| `controlnet_strength` | float | 1.0 | ControlNet strength when `model_patch` is connected; `0` = off (patch not loaded). Optional widget so older API prompts stay valid. |
| `controlnet_start_percent` | float | 0.0 | ControlNet schedule start (`0 <= start <= end <= 1`). Optional widget. |
| `controlnet_end_percent` | float | 1.0 | ControlNet schedule end. Optional widget. |
| `control_latent` | LATENT (opt.) | - | H3 control latent `[24, T, H, W]` (LATENT with `samples` tensor or raw tensor); required while ControlNet is active. |

Output: `LATENT` — denoised AV latent (nested video+audio) for `VAEDecode`.

### MiniMax H3 Fun ControlNet

`TelaH3Sampler` supports request-mode MiniMax H3 Fun ControlNet (Tela v0.6.0+;
latest release recommended). Wire a `ModelPatchLoader` MODEL_PATCH to
`model_patch`, or set `tela["controlnet"]` / `extra_options
controlnet=<file>[:strength[:start[:end]]]`. The sampler resolves the patch
checkpoint, appends `controlnet=...` and a placeholder `control=` option
(required by Tela option validation; request mode carries the real hint in
`request.safetensors`), and sends `control_latent` + `control_schedule` in the
request.

Limits (engine-enforced): H3 video model only; pruned checkpoint matching the
ControlNet's `adaln_basis`; `dit=int8` or `dit=bf16`; enough VRAM for the
ControlNet checkpoint; control latent shape must match the target video latent
`[24, T, H, W]`. `controlnet_strength=0` disables ControlNet without loading the
patch or requiring `control_latent`. While ControlNet is active, incompatible
`step-cache*`, `reuse*` and `ref-cache` options (including `extra_options`) are
ignored with a log note, and engine `window-frames` is rejected; spectral
tracing, CodecOPSD `:ref` LoRA, `ref-tokens=pcrg`, canvas/mask/facefix, dub and
SLG remain unsupported by Tela ControlNet and are rejected by the engine.
`Tela H3 Context Windows` works as pack-side outer windows: each window gets
its matching slice of `control_latent`.

Windowing comes from `Tela H3 Context Windows` on the config (see the
shared section above); with no context node the sampler falls back to the
auto behaviour described there.

The terminal gets a one-line progress bar redrawn in place on every completed
step: `[tela] [####..............] 3/8  37% | last 1.24s | total 3.71s | eta 6.2s`
(step time is wall time, ETA from the mean step time); on completion a
`done:` line adds average/last step time, decode and total render time. Outer
windowing labels each run `[win i/N]`. With preview connected, each step also
plays as a live 128px animation in the web progress preview (see *Preview*).

## Tela Basic Scheduler (`TelaBasicScheduler`)

ComfyUI's BasicScheduler for Tela: same `scheduler` / `steps` / `denoise`
semantics, built on the H3 AV flow grid with `video_shift` instead of a MODEL
input, outputting a plain `SIGMAS` tensor for any SIGMAS-consuming node.

| Input | Type | Default | Purpose |
|---|---|---|---|
| `scheduler` | combo | `simple` | ComfyUI scheduler list (`simple`, `sgm_uniform`, `karras`, …); `simple` matches Tela's shifted knots. |
| `steps` | int | 20 | Sampling steps; output has `steps+1` sigmas. |
| `denoise` | float | 1.0 | BasicScheduler semantics: 1.0 = full schedule; < 1.0 = longer schedule tail; 0 = empty sigmas. |
| `video_shift` | float | 12.0 | H3 video flow shift of the schedule grid (match sampler's `video_shift`). |

Output: `SIGMAS` — standard float32 tensor, usable with `SplitSigmas`,
`SplitSigmasDenoise`, `FlipSigmas`, etc.

## Tela H3 Context Windows (`TelaH3ContextWindows`)

Windowing settings node; takes `TELA_CONFIG` from Load Diffusion / LoRA
stack and outputs the same config with a `context_windows` section that
`Tela H3 Sampler` reads. Chain it after the LoRA stack and before the
sampler.

| Input | Type | Default | Purpose |
|---|---|---|---|
| `tela` | TELA_CONFIG | — | Config to attach window settings to. |
| `type` | dynamic combo | `auto` | `off`: pass the config through untouched (bypassed, no extra settings shown; automation-friendly). `auto`: show both groups, use `obvpm` when the conditioning has a multi-clip joint table, else `comfy`. `comfy`: show the frame-window settings; request-mode outer windows on Tela's H3 window plan. `obvpm`: show the seconds-window settings; outer per-clip anchored windows. `single_pass`: for H3 Studio ? segment-level chunking is kept (one task per prompt segment), but there is no chunking inside a segment; each segment renders single-pass in one request (no context windows, no engine auto-windowing). Needs enough VRAM for the whole segment, otherwise the engine fails instead of splitting. |

Settings shown for `comfy` (and `auto`):

| Input | Type | Default | Purpose |
|---|---|---|---|
| `context_length` | int (frames) | 124 | `comfy`: window length in frames, 17n+5 grid (min 39; snapped like Tela's `window-frames` to `17j+5` latent steps). |
| `context_overlap` | int (frames) | 39 | `comfy`: overlap in frames (17n+5, < length); mapped to Tela's window stride. |
| `window_blend` | combo | `auto` | `comfy`: Tela native window blend (`auto` / `average` / `pin` / `warmup`). Parsed and traced, but **not applied** in the request-mode outer-window fallback (linear overlap blend is always used). |
| `sequential_steps` | int | 0 | `comfy`/warmup: sequential warm-up steps (native engine windowed CLI only; not applied in request mode). |
| `carry_frames` | int (frames) | 5 | `comfy`/pin+warmup: carried frames (5, 22, 39, …; native engine windowed CLI only; not applied in request mode). |
| `window_rope` | combo | `local` | `comfy`: window RoPE time clock — `local` resets positional time per window, `global` keeps one continuous timeline clock (native engine windowed CLI only; not applied in request mode, each outer window keeps its local clock). |
| `prefix_noise_aug` | float | 0.0 | `comfy`: asymmetric prefix noise augmentation (0..0.5, 0 = off). Pinned video rows (`noise_mask` 0 / hard continue anchor) use pin timestep `1 - min(aug, sigma)` instead of 0.999. Passed to Tela in the request (supported in request mode). |
| `split_cond` | bool | false | `comfy`: split multiple CONDITIONING entries across context windows by window center (`(start + end - 1) / (2 * total_steps) * n_conds`). Needs at least 2 windows, otherwise the sampler raises. |
| `split_mode` | combo | `blend` | `comfy` + `split_cond`: `blend` = whole grid blended with linear overlap ramps (regions cross-blend over their window overlap); `cut` = blend inside each region, hard cut at the next region's start, 4-tick audio crossfade. |

**Request-mode limitation (comfy):** Tela request mode ignores engine
`window-*` options and has no per-step MultiDiffusion; the pack renders comfy
windows as separate outer requests fused afterwards (see *Windowing* above).
`obvpm` windows are likewise outer requests by design.

Settings shown for `obvpm` (and `auto`):

| Input | Type | Default | Purpose |
|---|---|---|---|
| `window_seconds` | float | 5.0 | `obvpm`: outer window length in seconds (clip-shaped 5k+2 latent steps). |
| `overlap_seconds` | float | 1.25 | `obvpm`: outer window overlap in seconds (< window_seconds). |

Output: `TELA_CONFIG` (a copy with `context_windows` attached; `type=off`
returns a copy of the input config without attaching anything; `type=single_pass`
attaches `{"type": "single_pass"}`).

## Tela H3 Continue (`TelaH3Continue`)

Continuation / extension settings for `Tela H3 Sampler`'s optional
`continue_latent` input. Chain it on the config (before or after Context
Windows; both preserve the other's key). Without this node the sampler uses
the defaults below; without a connected `continue_latent` the config's
`continue` section is ignored.

| Input | Type | Default | Purpose |
|---|---|---|---|
| `tela` | TELA_CONFIG | — | Config from Load Diffusion / LoRA Stack / Context Windows. |
| `side` | combo | `tail` | `tail`: take the tail of `continue_latent` and place it at the start of the new clip (new frames generated after it). `head`: take its head and place it at the end (frames generated before it). |
| `frames` | int | 39 | Anchor length in pixel frames; `0` = whole source clip. Hard lock accepts video-only `5+17k` (5, 22, 39, …) or with audio `39+51k` (39, 90, 141, …). Soft mode accepts `1` or any `5+17k`. |
| `at` | int | 0 | Anchor placement in target pixel frames (`0` = default: start for tail, end for head); negative counts from the target end. Hard lock also requires the resolved offset to be divisible by 17 (video) / 51 (with audio). |
| `audio` | boolean | true | Include and lock the anchor's audio ticks (hard with audio needs the 39+51k grid and 51-aligned offset). Source without audio (video-only latent / silent file) falls back to a video-only hard anchor. |
| `soft` | boolean | false | Soft keyframe conditioning instead of a hard clean/mask lock: anchor is sent as a `cond` video + audio keyframe; arbitrary anchor lengths/offsets are allowed, but anchors are guidance rather than exact preserved rows. |

Hard anchors are stamped like Tela's `stamp_mask_bridges`: video anchor at
latent step `(resolved // 17) * 5`, length `latent_frames(anchor_frames)`;
audio at tick `(resolved // 51) * 85`, length `round(anchor_frames * 5 / 3)`
(validated as `(anchor_frames // 3) * 5`). A hard anchor must leave at least
one generated video frame (100% coverage raises). Conflicts with a different
pre-existing `noise_mask` clean value raise; matching pins are kept.

## Tela H3 Save AV Latent (`TelaH3SaveAVLatent`)

Saves the sampler's AV latent as Tela's lossless safetensors container
`tela_av_latent_v1` (FP32 `video` `[24,T,H,W]`, optional `audio`
`[32,2,A]`, metadata `format=tela_av_latent_v1`, `family=h3`) for
`tela decode`, `--extend <latent>` or `--canvas <latent>`.

| Input | Type | Default | Purpose |
|---|---|---|---|
| `latent` | LATENT | — | AV latent (nested video+audio) from `Tela H3 Sampler`. |
| `path` | string | `tela_latents/tela_av_latent.safetensors` | Absolute path, or path relative to ComfyUI's output directory; written atomically. |

Output: `path` (string, full written path). A silent latent (loaded with the
`tela_no_audio` marker from `TelaH3LoadAVLatent`) is saved video-only. Audio
tick count is not forced to match the video grid (Tela checks it when
slicing).

## Tela H3 Load AV Latent (`TelaH3LoadAVLatent`)

Loads a `tela_av_latent_v1` safetensors file (e.g. written by
`Tela H3 Save AV Latent` or `tela render --decode=off`) into a ComfyUI AV
nested latent (`[1,24,T,h,w]` + `[1,32,2,A]`). Validates shape, H3 grid,
dtype and finiteness; accepts F32/F16/BF16 tensors.

| Input | Type | Default | Purpose |
|---|---|---|---|
| `path` | string | `tela_latents/tela_av_latent.safetensors` | Absolute path, or path relative to ComfyUI's output directory. |

Output: `LATENT`. Files without an audio tensor become a zero-filled audio
stream with the expected tick count, plus a `tela_no_audio` marker on the
latent dict: `Tela H3 Save AV Latent` keeps them silent, and
`TelaH3Sampler`'s `continue_latent` treats them as silent anchors
(video-only grid, no audio lock).

## Tela Sampler Selector (`TelaSamplerSelector`)

Plain name picker. One combo input (`sampler_name`, same list as the
sampler's), one COMBO output named `tela_sampler` — wire it into
`Tela H3 Sampler`'s `tela_sampler` input. Use it when one selection should
feed several samplers or be driven from one place.

## Tela Scheduler Selector (`TelaSchedulerSelector`)

Plain name picker for schedules: one combo input (`scheduler`, ComfyUI's
scheduler list) and one COMBO output `scheduler` for `Tela Basic Scheduler`'s
`scheduler` input (or the `scheduler` widget of another scheduler node).

## Tela H3 Preview (`TelaH3Preview`)

TAEH3 live preview source for the sampler's `preview` input. Output:
`TELA_PREVIEW` (a single engine option string).

| Input | Type | Default | Purpose |
|---|---|---|---|
| `tae` | combo | `auto` | `auto` = first valid TAEH3 in `vae_approx`/`vae` (`taeh3_decoder_int8.safetensors` preferred); a listed file is used as-is; `off` disables preview. Only validated TAEH3 files are listed — ComfyUI-format `taeh3` files are rejected by the engine and never appear. |
| `fps` | float | 4.0 | Preview/GIF playback fps (0 = engine default). Ignored for `off`. |
| `auto_download_if_missing` | bool | true | Download `taeh3_decoder_int8.safetensors` (~10 MB) from `sfumato-ai/TAEH3` on HuggingFace into `models/vae_approx` when no valid decoder is found. |

The sampler emits explicit `preview=off` whenever this node is not
connected (including bypassed/muted), so disabling works as expected.

## Tela H3 2K IC Refiner Encode (`TelaH3RefinerEncode`)

Port of the OBVPM 2K IC Refiner Encode for the in-context upscale refine:
upscales the joint draft latent to a megapixel budget and packs ready
per-clip IC conditioning (each clip's **draft** latent slice as its own
in-context reference block, matching Open-H3 2K IC; the target stays the
upscaled latent) with the joint table attached, so `Tela H3 Sampler` refines every
window under the clip that owns it. The IC LoRA (e.g.
Open-H3-Regenerate-2K-IC) regenerates each segment from its draft reference.
The layout input is optional: without it the whole latent is refined as a
single clip (plain single-pass IC refine, no split conditioning).

The 2 fps draft presentation fed to the text encoder is decoded once and then
sliced and encoded **per layout clip** before conditions are built, so a long
extend chain is never sent to Qwen3-VL as one giant prompt.  With an explicit
`cond_windows` plan (used by Studio's 2K IC upscaler) each Tela outer window
gets its own matching draft reference slice + presentation clip, so windowed
timelines behave like independent short Open-H3 IC clips instead of reusing a
full-clip reference (which caused temporal drift). Studio also passes the
already decoded `H3AutoCut` base video (`base_video`) as the presentation
source, avoiding the draft VAE decode; the standalone node falls back to one
internally chunked VAE decode when no base video is given.  Sigma schedules
are used exactly as supplied (no automatic remap). Studio's separate
`2k_addguide` upscale mode is the LMS Repair path:
prompt + empty latent + source video passed through `MiniMaxH3AddGuide`
keyframes (no IC refs, no latent upscale model; draft audio is held as-is).

| Input | Type | Default | Purpose |
|---|---|---|---|
| `latent` | LATENT | — | Joint AV latent from H3 Join Latents, or any H3 AV latent (the draft being refined). |
| `layout` | OBVPM_H3_JOINT (opt.) | — | Layout from H3 Join Latents: clip spans/owners in latent steps, for per-clip split conditioning. Unconnected = whole latent as one clip. |
| `upscale_model` | LATENT_UPSCALE_MODEL (opt.) | — | Latent upscale model (e.g. from LatentUpscaleModelLoader); only needed when the target size differs from the draft. |
| `megapixels` | float | 2.0 | Total-pixel budget (1 MP = 1024×1024) at the draft's aspect; sides round to the 32px canvas (2.0 MP @ 16:9 = 1920×1088). |
| `debug` | bool | false | Verbose `[debug]` console logging (upscale stage, spans/owners, per-clip slices). |
| `mods` | H3_REF_MODS (opt.) | — | RefMod bundle (Fantastic MiniMax H3 RefMod Stack): blocks appended to every clip's `minimax_refs`. |
| `clip` | CLIP | — | Text encoder (qwen3vl); encodes `prompt` + the draft presentation. |
| `video_vae` | VAE | — | Video VAE decoding the draft presentation frames (2 fps + audio label) shown to the text encoder. Both `[1,3,T,H,W]` and `[1,T,H,W,3]` decode layouts are accepted. |
| `prompt` | string | *(empty)* | Prompt encoded with the draft presentation. Empty = draft-only refine; use for text-guided IC LoRAs. |

Outputs: `conditioning` (per-clip IC conditioning + joint table; the first
clip's refs also ride on top), `latent` (upscaled joint AV latent, audio
passthrough, noise mask dropped), `layout` (unchanged; `None` when no
layout was wired in — `H3JointRender` accepts that).

## Tela H3 Latent Info (`TelaH3LatentInfo`)

Geometry readout for upscale/resize setup. Accepts an AV latent or a bare
video latent `[B,C,T,H,W]` (T must be 5n+2).

| Input | Type | Default | Purpose |
|---|---|---|---|
| `latent` | LATENT | — | AV or video H3 latent. |
| `megapixels` | float | 0.0 | Converted-size budget (1 MP = 1024×1024, sides rounded to 32px); 0 = unchanged. |

Outputs: `frames` (pixel frames at 24 fps, `(T-2)//5*17+5`), `width`,
`height` (latent ×16), `width_megapixels`, `height_megapixels`.
