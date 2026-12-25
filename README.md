# ComfyUI-TelaEngine

**English** | [Русский](README.ru.md)

Run **MiniMax H3** through the [Tela](https://github.com/sfumato-ai/tela) C++/CUDA engine **in-process**, keeping the rest of the ComfyUI graph (encode node + native `VAEDecode`) intact. Full per-node reference: [`docs/NODES.md`](docs/NODES.md).

## Nodes

| Node | Purpose |
|---|---|
| `Tela H3 Load Diffusion` | Checkpoint dropdown + engine optimisation options → opaque config. |
| `Tela H3 Load LoRA Stack` | Chainable LoRA rows (name/strength/enabled) appended to the config. |
| `Tela H3 Context Windows` | Windowing settings on the config with type-driven UI: `off` (pass-through), `comfy` (request-mode outer windows on Tela's H3 window plan, with `split_cond`/`blend`/`cut`), `obvpm` (per-clip anchored outer windows) or `auto`. |
| `Tela Basic Scheduler` | ComfyUI BasicScheduler for Tela: scheduler/steps/denoise/`video_shift` → standard `SIGMAS` tensor. |
| `Tela H3 Sampler` | KSampler replacement: conditioning + AV latent + `tela_sampler` + `sigmas` → Tela DiT run → denoised AV latent for stock `VAEDecode`. Optional `continue_latent` (tail/head anchor). |
| `Tela H3 Continue` | Settings for the sampler's `continue_latent`: side (tail/head), frames, at, audio, hard mask lock or soft keyframe. |
| `Tela H3 Save AV Latent` / `Tela H3 Load AV Latent` | Write/read Tela's `tela_av_latent_v1` safetensors (video + audio) for `tela decode` / `--extend` and round-trips. |
| `Tela Sampler Selector` / `Tela Scheduler Selector` | Plain name pickers; COMBO outputs for the sampler's `tela_sampler` / the scheduler's `scheduler` inputs. |
| `Tela H3 Preview` | TAEH3 live preview: each step's frames play as a live 128px animation in the sampler's progress preview. |
| `Tela H3 2K IC Refiner Encode` | OBVPM 2K IC refine encode: upscale joint latent + per-clip in-context references + joint table. |
| `Tela H3 Latent Info` | Pixel frames/width/height (+ megapixel-converted sizes) from an H3 latent. |

```
Tela H3 Load Diffusion ──► Tela H3 Load LoRA Stack ──► Tela H3 Context Windows ──► Tela H3 Sampler ──► VAEDecode
Tela Basic Scheduler ────────────────────── SIGMAS ───────────────────────────────►  sigmas
Tela Sampler Selector ────────────────────────────────────────────────────────────►  tela_sampler
Tela H3 Preview ──────────────────────────────────────────────────────────────────►  preview (optional)
Tela H3 Continue ─────────────────────────────────────────────────────────────────►  (config: continue settings)
Tela H3 Load AV Latent ───────────────────────────────────────────────────────────►  continue_latent (optional)
Tela H3 Sampler ──────────────────────────────────────────────────────────────────►  Tela H3 Save AV Latent
MiniMaxH3ReferenceToVideo / Joint Conditioning ───────────────────────────────────►  positive / latent_image
```

## Sampler highlights

- **Scheduling is external**: `Tela Basic Scheduler` does the same job as ComfyUI's `BasicScheduler` (scheduler list `simple`, `sgm_uniform`, `karras`, `exponential`, `ddim_uniform`, `beta`, `normal`, `linear_quadratic`, `kl_optimal`, …; `steps`; `denoise`) on the H3 AV flow grid with `video_shift`, and outputs a plain `SIGMAS` tensor. The sampler takes `sigmas` directly, so any standard sigma node works in between — `SplitSigmas` / `SplitSigmasDenoise` for low/high sigma passes, `ManualSigmas`, or third-party schedulers.
- **Denoise / partial sigmas**: a full schedule starts from noise; a partial schedule starts from the input latent noised to `sigmas[0]`, and a schedule ending above 0 gets ComfyUI's inverse noise scaling (`x / (1 - sigma_last)`) so high-sigmas output can be chained into a low-sigmas pass.
- **Sampler choice is external too**: `tela_sampler` input (COMBO; connect `Tela Sampler Selector` or pick directly).
- **Masks/pins**: the latent's `noise_mask` (e.g. OBVPM pins) is honoured — masked steps are preserved exactly, in both video and audio.
- **Windowing** is configured by `Tela H3 Context Windows` on the config:
  - *off*: passes the config through untouched, as if the node were bypassed (no window settings attached).
  - *comfy*: uses Tela's H3 window plan (`context_length`/`context_overlap` frames on the `17n+5` grid, Tela's snap/stride/stride math) but renders it **in request mode as outer windows**: one request per window, a shared full-video noise draw, per-window conditioning and cropped keyframes, and linear overlap blending of video and audio. **Limitation:** Tela's request mode does not run per-step MultiDiffusion — `window_blend` (`auto`/`average`/`pin`/`warmup`), `sequential_steps`, `carry_frames` and `window_rope` are validated/traced but not applied; true per-step windowing needs Tela request-mode support. `prefix_noise_aug` (0..0.5) is passed to the engine. `split_cond` maps multiple conditioning entries (e.g. `Conditioning Combine`) to windows by center ratio, joined with `split_mode`: `blend` (linear overlap blend across the whole grid) or `cut` (hard cut at the next region start, 4-tick audio crossfade).
  - *obvpm*: per-clip anchored outer windows on the OBVPM joint timeline (window/overlap in seconds, clip-shaped 5k+2 steps, conditioning switches only over held heads), regular sliding windows for ordinary conditioning.
  - *auto* (default): `obvpm` when the conditioning carries a multi-clip joint table, otherwise `comfy`.
  - The node only shows the settings of the selected type (`off` shows none; `auto` shows both groups).
  - Without the node, the sampler falls back to the old auto behaviour: one anchored window per clip on a multi-clip joint timeline; everything else is one request (request mode also skips Tela's native VRAM auto-windowing, so use Context Windows for long clips).
- **Continue / extend**: the sampler's optional `continue_latent` input (with settings from `Tela H3 Continue`) locks a previous AV latent as a tail or head anchor like `tela --extend`: hard mode copies it into the clean latent, pins its `noise_mask` rows (video grid `5+17k` / audio `39+51k`, 17/51-aligned offsets) and restores those rows bit-exact even through window blending and partial-sigma inverse scaling; soft mode sends it as a keyframe instead (arbitrary length/offset). Conflicting pre-existing pins raise.
- **AV latent files**: `Tela H3 Save AV Latent` / `Tela H3 Load AV Latent` read/write `tela_av_latent_v1` safetensors (`video [24,T,H,W]`, optional `audio [32,2,A]`) for `tela decode`, `--extend <latent>` and latent round-trips.
- **Preview**: with a TAEH3 decoder wired in, each step's decoded frames play as a live looping animation (128px APNG) in the sampler's progress preview. Unconnected/bypassed preview = off (explicit, not the engine's auto default).
- **Options are self-contained per run**: every render starts with `reset=on` (the engine otherwise merges `tela_set` options into the previous run, leaking toggles like step-cache or old LoRAs across runs).
- **LoRA application**: fold on BF16/INT8 checkpoints; automatically `:branch` on pre-quantized self-contained W4A4/NVFP4 checkpoints (fold is rejected there). Dense AdaLN adapters on curve-form (pruned) checkpoints are ported to `.diff`/`.diff_b` automatically, and ComfyUI metadata blobs in ported files are stripped.
- **VRAM lifecycle**: the engine handle is cached between renders (fast repeats). ComfyUI's *Unload model and cache* button (and OOM recovery) closes it, releasing engine weights without restarting ComfyUI; the next render reopens it.
- **No CFG**: MiniMax H3 has no CFG knob, so there is no `cfg` widget. Supports T2VA, Ref2VA (`minimax_refs`) and FL2VA (`minimax_keyframes`).

`quant_norm`, `attn_gate`, `mlp_gate`, `pdl` are **automatic** engine fusions (no options exist for them, so no widgets).

## Setup

1. **Engine — `python install.py`.** Run with ComfyUI's Python from this folder. Installs `tela.dll` + CUDA/FFmpeg runtime deps into `bin/` (copied from a local Tela install if found, otherwise downloaded from the latest GitHub release with SHA256 verification). The current target is Tela **v0.6.0** (ABI v5; request format unchanged since PR #500); its Windows builds bring the unified RAM/VRAM memory ledger, streaming decode, WDDM/NTFS fixes and H3/quant robustness fixes. Tela v0.6.0's DLL requires the three bundled codec-gazer runtime DLLs (`avcodec-59`, `avformat-59`, `avutil-57`), which `install.py` now copies too. Options: `--download`, `--cuda cu134|cu128` (default `cu134`; `cu128` fallback for older drivers), `--source DIR`, `--dest DIR`, `--force`. The binding looks in `<node>/bin` first; `TELA_DLL`/`TELA_BIN` or a machine-wide install are fallbacks.
2. **Model roots — automatic.** The sampler passes ComfyUI's models root as `models=<root>`, so checkpoints/text-encoder/VAEs/LoRAs resolve with no env vars. `COMFYUI_MODELS`/`TELA_MODELS` still work (auto `models=` then skipped); an explicit `models=` in `extra_options` wins.
3. **TAEH3 preview decoder — automatic.** The Preview node downloads `taeh3_decoder_int8.safetensors` (~10 MB) from HuggingFace into `models/vae_approx` on first use if no valid TAEH3 is found.
4. Restart ComfyUI. Nodes appear under the **tela** category.

## Workflows (`workflows/`)

- `tela_h3_ref2va_base.json` — base Ref2VA workflow (UNETLoader hint → Load Diffusion → LoRA Stack → Sampler → native decode → SaveVideo).
- `obvpm_tela.json` / `obvpm_tela_ic_refiner.json` — OBVPM timeline workflows (2K + 2K IC refine branches).

## Notes & caveats

- **Upgrading older workflows**: the sampler no longer has built-in `sampler_name` / `scheduler` / `steps` / `denoise` / `manual` / `sigmas`(text) / `window_seconds` / `overlap_seconds` widgets. Rewire `Tela H3 Sampler`: `tela_sampler` (from Tela Sampler Selector or the combo), `sigmas` (from Tela Basic Scheduler or any SIGMAS node); move window settings to `Tela H3 Context Windows` between the LoRA stack and the sampler.
- **Request-mode windowing**: Tela's request mode ignores engine `window-*` options (including raw ones in `extra_options`) and does not run per-step MultiDiffusion. `comfy` context windows are rendered as outer-window requests fused with linear overlap ramps; `window_blend` pin/warmup, `sequential_steps`, `carry_frames` and `window_rope` are not applied. `prefix_noise_aug` is sent in the request (supported by Tela v0.6.0 and builds carrying PR #499/#500); older DLLs may reject requests when it is non-zero.
- **Engine build matters**: this pack is aligned with Tela **v0.6.0** (ABI v5; request layout unchanged from PR #500). v0.6.0 is recommended for its host/VRAM admission ledger, streaming decode, Windows/WDDM/NTFS fixes and H3/INT8 quant-loading fixes. Some options also need recent builds (e.g. `step-cache=liteca` is rejected by older `tela.dll`). If an option errors as unknown, update via `install.py --download --force` (or `--source DIR` from a local v0.6.0 build).
- **Noise**: the request seed drives a seeded torch RNG (reproducible per seed, not bit-identical to Tela's philox stream).
- **Loop wrap ties**: a looping cut whose last take holds the first clip at its tail (`wrap_tie`) is not specially handled by this sampler — the two copies are refined as strangers and detail can jump at the wrap.
- **In-process crash isolation**: a fault inside `tela.dll` takes ComfyUI down with it.
- **License**: Tela is BUSL-1.1 (free for personal / sub-\$1M use). This pack does not redistribute Tela; `install.py` fetches it.

## Files

- `nodes.py` — all nodes (loader, LoRA stack, sampler, continue, AV latent save/load, preview, refiner encode, selectors, latent info).
- `av_latent.py` — `tela_av_latent_v1` read/write/slice + H3 grid helpers.
- `tela_binding.py` — ctypes mirror of `engine.h` (ABI v5), persistent-engine cache, struct-size validation, progress/preview plumbing.
- `tela_request.py` — synthesizes a Tela DiT `request.safetensors` (layout/positions/patchify/noise/sigmas) from ComfyUI tensors.
- `windowing.py` — window planning/blending arithmetic (Tela engine window plan + OBVPM frame math).
- `adaln_port.py` — dense→curve AdaLN LoRA porting into the checkpoint's `adaln_t_table` basis.
- `install.py` — installs the Tela engine into `<node>/bin`.
- `__init__.py` — `comfy_entrypoint`, engine soft probe, VRAM-unload hook.
- `docs/NODES.md` — full per-node reference.
- `README.ru.md` — Russian README.
