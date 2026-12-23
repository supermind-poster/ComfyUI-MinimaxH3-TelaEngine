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

### Windowing (sampler)

Three layers can be active at once; they compose outer→inner:

1. **Manual outer windows** — `window_seconds > 0`: fixed-size sliding
   windows on the ComfyUI side. Video overlaps blend with pyramid weights
   (computed from each window's *actual* overlap with its neighbours), audio
   is placed per window, one shared noise draw serves all windows so
   overlapping frames carry identical noise.
2. **Auto outer windows (default, `window_seconds = 0`)** — with a
   multi-clip joint table (`obvpm_h3_joint` with >1 conditioning), windows
   are anchored per clip run (obvpm-style): a window starts at its clip's
   raw span start and ends at the next clip's junction (first step that clip
   owns). Neighbouring windows therefore overlap only over held heads —
   rows both clips contain identically (extend/prepend pins) — never across
   a hard cut. A held head shorter than `overlap_seconds` stretches the
   previous window into the next clip, capped at that clip's span end. Each
   window renders under its owning clip's conditioning (text + refs).
3. **Engine built-in windowing** — inside the engine, per request. With no
   `window-frames` set it engages automatically only when a single pass
   doesn't fit VRAM (window sizes 42/37/32/27/22/17/12 latent steps); set
   `window-frames` / `window-overlap` / `window-blend=pin|average|warmup…`
   via the loader's `extra_options` to control it directly. Without a joint
   table the sampler sends one request and only this layer applies.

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
| `extra_options` | string | *(empty)* | Raw Tela `key=value` options, space separated — e.g. engine windowing (`window-frames=241 window-overlap=24 window-blend=pin`), `reuse-blocks=4`, `attn=fp8`, explicit `models=`. |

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
(`minimax_keyframes`). No CFG widget (MiniMax H3 has none).

| Input | Type | Default | Purpose |
|---|---|---|---|
| `tela` | TELA_CONFIG | — | Loader/LoRA-stack config. |
| `positive` | CONDITIONING | — | Single conditioning (text states + tags + refs/keyframes; multi-entry scheduled conditioning is rejected). |
| `latent_image` | LATENT | — | MiniMax H3 AV latent (nested video+audio). Denoise 1.0 starts from noise; < 1.0 refines this latent; `noise_mask` steps are preserved. |
| `seed` | int | 0 | Noise seed. |
| `sampler_name` | combo | `euler` | Tela denoising sampler consuming the scheduler's sigmas (`lcm`, `euler`, `piflow`, `res_multistep`, `res_2s`, `er_sde`, `euler_ancestral`, `dpmpp_2m`, `dpmpp_2m_sde`, `dpmpp_3m_sde`). |
| `scheduler` | combo | `simple` | ComfyUI schedule list built on the H3 AV flow grid (shift = `video_shift`). Ignored when `manual` is on. |
| `sigmas` | string | *(empty)* | Descending sigma list (comma/whitespace separated), used when `manual` is on. |
| `manual` | bool | false | On: use `sigmas` (steps/denoise ignored; step count follows the list). |
| `steps` | int | 8 | Sampling steps (ignored when `manual` is on). |
| `denoise` | float | 1.0 | ComfyUI semantics: schedule tail from `sigma0 ≈ denoise` down to 0; < 1.0 starts from the noised input latent. Ignored when `manual` is on. |
| `video_shift` | float | 12.0 | Video-grid flow shift (`shift_video`). |
| `audio_shift` | float | 3.0 | Audio-grid flow shift (`shift_audio`); `audio_scale = video_shift / audio_shift`. |
| `window_seconds` | float | 0.0 | Outer windowing size. `0` = auto (anchored per-clip windows for joint timelines; single request otherwise, engine windowing applies). `> 0` = manual fixed windows. |
| `overlap_seconds` | float | 1.25 | Manual-mode blend overlap (< `window_seconds`); auto-mode held-head extension cap. |
| `preview` | TELA_PREVIEW (opt.) | — | TAE preview from `Tela H3 Preview`. Unconnected/bypassed = off. |

Output: `LATENT` — denoised AV latent (nested video+audio) for `VAEDecode`.

The terminal gets a one-line progress bar redrawn in place on every completed
step: `[tela] [####..............] 3/8  37% | last 1.24s | total 3.71s | eta 6.2s`
(step time is wall time, ETA from the mean step time); on completion a
`done:` line adds average/last step time, decode and total render time. Outer
windowing labels each run `[win i/N]`. With preview connected, each step also
plays as a live 128px animation in the web progress preview (see *Preview*).

## Tela Sampler Selector (`TelaSamplerSelector`)

Plain name picker. One combo input (`sampler_name`, same list/enumeration
as the sampler's), one COMBO output named `sampler_name` — wire it straight
into `Tela H3 Sampler`'s `sampler_name` input (convert the widget to an
input socket first). Use it when the same name should feed several samplers
or be driven from one place. No other behaviour — the sampler node itself is
unchanged.

## Tela Scheduler Selector (`TelaSchedulerSelector`)

Same idea for schedules: one combo input (`scheduler`, ComfyUI's scheduler
list) and one COMBO output named `scheduler` for the sampler's `scheduler`
input. Manual-sigma mode remains a sampler-side toggle (`manual` + `sigmas`
widgets); the selector only carries the schedule name.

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
per-clip IC conditioning (each clip's upscaled slice as its own reference
block) with the joint table attached, so `Tela H3 Sampler` refines every
window under the clip that owns it. The IC LoRA (e.g.
Open-H3-Regenerate-2K-IC) regenerates each segment from its draft reference.
The layout input is optional: without it the whole latent is refined as a
single clip (plain single-pass IC refine, no split conditioning).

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
