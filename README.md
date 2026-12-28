# ComfyUI-TelaEngine

**English** | [Русский](README.ru.md)

MiniMax H3 in ComfyUI: the **Tela C++/CUDA engine** inside the normal graph, the **H3 Studio** timeline, and standalone refine nodes.

- TelaEngine nodes run with or without H3 Studio.
- H3 Studio is the `h3studio/` subpackage included in this pack.
- Real ComfyUI screenshots of the nodes live in [`docs/nodes/`](docs/nodes/).
- Full field-by-field tooltips: [`docs/NODES.md`](docs/NODES.md). Studio UI guide: [`h3studio/README.md`](h3studio/README.md).

## Install

1. Install the pack and restart ComfyUI. Nodes appear under **tela** and **H3 Studio**.
2. Open any Tela workflow and use the **Tela H3 Engine Installer** node: click **Install Tela** (download/install progress is shown in the node) or **--force reinstall** to replace the engine with the latest release. Pick `cu134` / `cu128` in the node if needed — no terminal required.
3. Models resolve from ComfyUI's normal `models/` folders automatically; the preview decoder `taeh3_decoder_int8.safetensors` downloads on first use.

CLI fallback: run `python install.py` from this folder (`python install.py --download --force` to reinstall or update).

## Typical graphs

**Tela generation**

```text
Tela H3 Load Diffusion -> Tela H3 Context Windows -> Tela H3 Sampler -> VAEDecode
Tela Basic Scheduler / Sampler Selector / Preview connect to their matching inputs
Tela H3 Continue -> Tela H3 Sampler (optional extend/prepend config)
```

**H3 Studio timeline**

```text
H3StudioTimeline -> H3StudioPlanConditioning -> H3StudioPlanSampler
-> H3DecodeTakes -> H3AutoCut
```


![H3 Studio editor](docs/ui/editor.png)

## Nodes

### TelaEngine core

| Screenshot | Node & purpose | Inputs → Outputs |
|---|---|---|
| <a href="docs/nodes/TelaH3LoadDiffusion.png"><img src="docs/nodes/TelaH3LoadDiffusion.png" width="220" alt="Tela H3 Load Diffusion"></a> | **Tela H3 Load Diffusion** (`TelaH3LoadDiffusion`)<br>Starts the Tela config: checkpoint and engine options. | **In:** `checkpoint` (model), `quant` (`dit=int8/w4a8/w4a4/nvfp4/bf16`), `text_quant`, `spark` (sparse attention), `spark_topk`, `spark_warmup`, `spectral`, `qkv_chunk`, `swiglu_quant`, `cuda_graph`, `step_cache` (`off/reuse/tea/taylor/liteca`), `vram_budget` (e.g. `8gb`), `extra_options`; optional `model` (checkpoint hint).<br>**Out:** `tela` (`TELA_CONFIG`). |
| <a href="docs/nodes/TelaH3LoadLoraStack.png"><img src="docs/nodes/TelaH3LoadLoraStack.png" width="220" alt="Tela H3 Load LoRA Stack"></a> | **Tela H3 Load LoRA Stack** (`TelaH3LoadLoraStack`)<br>Adds LoRA rows to a Tela config. | **In:** `tela`, `loras` (rows: name, strength, enabled).<br>**Out:** `tela` (`TELA_CONFIG`). |
| <a href="docs/nodes/TelaH3ContextWindows.png"><img src="docs/nodes/TelaH3ContextWindows.png" width="220" alt="Tela H3 Context Windows"></a> | **Tela H3 Context Windows** (`TelaH3ContextWindows`)<br>Window settings for long latents; no node/`off` uses automatic 5s/1.25s windows. | **In:** `tela`; `type`: `off` (bypass), `comfy` (`context_length`, `context_overlap`, `window_blend`, `sequential_steps`, `carry_frames`, `window_rope`, `prefix_noise_aug`, `split_cond`, `split_mode`), `obvpm` (`window_seconds`, `overlap_seconds`), `auto`, `single_pass` for H3 Studio (segment-level tasks kept, no chunking inside a segment; single-pass per segment).<br>**Out:** `tela` (`TELA_CONFIG`). |
| <a href="docs/nodes/TelaH3Preview.png"><img src="docs/nodes/TelaH3Preview.png" width="220" alt="Tela H3 Preview"></a> | **Tela H3 Preview** (`TelaH3Preview`)<br>Live step preview (optional). | **In:** `tae` (`auto/off/decoder`), `fps`, `auto_download_if_missing`.<br>**Out:** `TELA_PREVIEW`. |
| <a href="docs/nodes/TelaBasicScheduler.png"><img src="docs/nodes/TelaBasicScheduler.png" width="220" alt="Tela Basic Scheduler"></a> | **Tela Basic Scheduler** (`TelaBasicScheduler`)<br>Builds a standard SIGMAS schedule on the H3 AV grid. | **In:** `scheduler`, `steps`, `denoise`, `video_shift`.<br>**Out:** `SIGMAS`. |
| <a href="docs/nodes/TelaH3Sampler.png"><img src="docs/nodes/TelaH3Sampler.png" width="220" alt="Tela H3 Sampler"></a> | **Tela H3 Sampler** (`TelaH3Sampler`)<br>Runs denoising through Tela (KSampler replacement). | **In:** `tela`, `positive` (CONDITIONING), `latent_image` (LATENT), `seed`, `tela_sampler` (name), `sigmas` (SIGMAS), `video_shift`, `audio_shift`; optional `preview`, `continue_latent`, `model_patch`, `controlnet_strength`, `controlnet_start_percent`, `controlnet_end_percent`, `control_latent`.<br>**Out:** `LATENT` (denoised video + audio latent). |
| <a href="docs/nodes/TelaH3Continue.png"><img src="docs/nodes/TelaH3Continue.png" width="220" alt="Tela H3 Continue"></a> | **Tela H3 Continue** (`TelaH3Continue`)<br>Configures the sampler's `continue_latent` anchor for extends/prepends. | **In:** `tela`, `side` (`tail/head`), `frames` (anchor length), `at` (offset), `audio` (lock audio too), `soft` (keyframe instead of hard lock).<br>**Out:** `tela` (`TELA_CONFIG`). |
| <a href="docs/nodes/TelaH3RefinerEncode.png"><img src="docs/nodes/TelaH3RefinerEncode.png" width="220" alt="Tela H3 2K IC Refiner Encode"></a> | **Tela H3 2K IC Refiner Encode** (`TelaH3RefinerEncode`)<br>Prepares a 2K/IC refine: upscale + per-clip in-context conditioning. | **In:** `latent`, `megapixels` (target MP), `debug`, `clip`, `video_vae`, `prompt`; optional `layout` (join layout), `upscale_model`, `mods` (RefMods).<br>**Out:** `conditioning`, `latent` (upscaled), `layout`. |
| <a href="docs/nodes/TelaH3LatentInfo.png"><img src="docs/nodes/TelaH3LatentInfo.png" width="220" alt="Tela H3 Latent Info"></a> | **Tela H3 Latent Info** (`TelaH3LatentInfo`)<br>Reads frame/width/height info from a latent. | **In:** `latent`, `megapixels` (target size; 0 = unchanged).<br>**Out:** `frames`, `width`, `height`, `width_megapixels`, `height_megapixels`. |
| <a href="docs/nodes/TelaH3SaveAVLatent.png"><img src="docs/nodes/TelaH3SaveAVLatent.png" width="220" alt="Tela H3 Save AV Latent"></a> | **Tela H3 Save AV Latent** (`TelaH3SaveAVLatent`)<br>Saves an AV latent to `tela_av_latent_v1` safetensors. | **In:** `latent`, `path`.<br>**Out:** `path` (written file). |
| <a href="docs/nodes/TelaH3LoadAVLatent.png"><img src="docs/nodes/TelaH3LoadAVLatent.png" width="220" alt="Tela H3 Load AV Latent"></a> | **Tela H3 Load AV Latent** (`TelaH3LoadAVLatent`)<br>Loads an AV latent, e.g. for `continue_latent`. | **In:** `path`.<br>**Out:** `LATENT`. |
| <a href="docs/nodes/TelaSamplerSelector.png"><img src="docs/nodes/TelaSamplerSelector.png" width="220" alt="Tela Sampler Selector"></a> | **Tela Sampler Selector** (`TelaSamplerSelector`)<br>Picks a Tela sampler name. | **In:** `sampler_name`.<br>**Out:** `tela_sampler` (COMBO). |
| <a href="docs/nodes/TelaSchedulerSelector.png"><img src="docs/nodes/TelaSchedulerSelector.png" width="220" alt="Tela Scheduler Selector"></a> | **Tela Scheduler Selector** (`TelaSchedulerSelector`)<br>Picks a scheduler name. | **In:** `scheduler`.<br>**Out:** `scheduler` (COMBO). |

### Refine nodes (standalone, no Studio needed)

| Screenshot | Node & purpose | Inputs → Outputs |
|---|---|---|
| <a href="docs/nodes/TelaH3JointLatent.png"><img src="docs/nodes/TelaH3JointLatent.png" width="220" alt="Tela H3 Joint Latent"></a> | **Tela H3 Joint Latent** (`TelaH3JointLatent`)<br>Joins saved Studio bundles, takes or plain videos into one latent per continuous segment. | **In:** `sequence` (paths, one per line); optional `vae`, `audio_vae` (for raw videos), `width`, `height` (target size).<br>**Out:** `latent`, `layout` (`OBVPM_H3_JOINT`). |
| <a href="docs/nodes/TelaH3JointConditioning.png"><img src="docs/nodes/TelaH3JointConditioning.png" width="220" alt="Tela H3 Joint Conditioning"></a> | **Tela H3 Joint Conditioning** (`TelaH3JointConditioning`)<br>Loads per-clip `.cond` files for a joint layout. | **In:** `layout`; optional `clip`, `prompt` (fallback when a clip has no `.cond`).<br>**Out:** `conditioning`. |
| <a href="docs/nodes/TelaH3JointAudioMask.png"><img src="docs/nodes/TelaH3JointAudioMask.png" width="220" alt="Tela H3 Joint Audio Mask"></a> | **Tela H3 Joint Audio Mask** (`TelaH3JointAudioMask`)<br>Holds audio while refining the picture. | **In:** `latent`, `audio_denoise` (0 = keep audio).<br>**Out:** `latent` (with audio mask). |
| <a href="docs/nodes/TelaH3JointRender.png"><img src="docs/nodes/TelaH3JointRender.png" width="220" alt="Tela H3 Joint Render"></a> | **Tela H3 Joint Render** (`TelaH3JointRender`)<br>Decodes refined joint latent(s) and joins segments into one MP4. | **In:** `samples`, `vae`, `audio_vae`, `base_folder`, `filename_prefix`, `crf`, `window_seconds`; optional `layout`, `source_audio` (use source audio instead of sampled audio).<br>**Out:** `path`. |
| <a href="docs/nodes/TelaH3EncodeVideo.png"><img src="docs/nodes/TelaH3EncodeVideo.png" width="220" alt="Tela H3 Video Encoder"></a> | **Tela H3 Video Encoder** (`TelaH3EncodeVideo`)<br>Turns a plain video into an H3 AV latent + one-clip layout. | **In:** `video_path`, `vae`, `audio_vae`; optional `width`, `height` (0 = auto).<br>**Out:** `latent`, `layout`, `frames`. |

### H3 Studio nodes

| Screenshot | Node & purpose | Inputs → Outputs |
|---|---|---|
| <a href="docs/nodes/H3StudioTimeline.png"><img src="docs/nodes/H3StudioTimeline.png" width="220" alt="H3 Studio Timeline"></a> | **H3 Studio Timeline** (`H3StudioTimeline`)<br>Timeline editor and planner. One prompt clip = one task. | **In:** `timeline_data` (timeline JSON), `width`, `height`, `base_folder`, `filename_prefix`, `overlap_frames`.<br>**Out:** `plan` (`H3_PLAN`), `plan_json`. |
| <a href="docs/nodes/H3StudioPlanConditioning.png"><img src="docs/nodes/H3StudioPlanConditioning.png" width="220" alt="H3 Studio Plan Conditioning"></a> | **H3 Studio Plan Conditioning** (`H3StudioPlanConditioning`)<br>Builds latents, guides, audio and reference conditioning for every planned task. | **In:** `plan`, `clip`, `vae`, `audio_vae`.<br>**Out:** `prepared` (`H3_PREP`). |
| <a href="docs/nodes/H3StudioPlanSampler.png"><img src="docs/nodes/H3StudioPlanSampler.png" width="220" alt="H3 Studio Plan Sampler"></a> | **H3 Studio Plan Sampler** (`H3StudioPlanSampler`)<br>Executes prepared tasks one segment at a time, with core or Tela sampling. | **In:** `prepared`; `controlnet_strength`, `controlnet_start_percent`, `controlnet_end_percent`; optional `model`, `model_patch`, `tela`, `preview`, `sampling`.<br>**Out:** `sequence` (latent bundles), `count`, `plan` (JSON report). |
| <a href="docs/nodes/H3DecodeTakes.png"><img src="docs/nodes/H3DecodeTakes.png" width="220" alt="H3 Decode Takes"></a> | **H3 Decode Takes** (`H3DecodeTakes`)<br>Decodes latent bundles into trimmed MP4 takes + sidecars. | **In:** `sequence`; optional `vae`, `audio_vae`, `model`, `clip` (face refine), `color_lock` (`chain/off`).<br>**Out:** `sequence` (MP4 paths), `count`, `plan`. |
| <a href="docs/nodes/H3AutoCut.png"><img src="docs/nodes/H3AutoCut.png" width="220" alt="H3 AutoCut"></a> | **H3 AutoCut** (`H3AutoCut`)<br>Assembles decoded takes into the final seamless MP4. | **In:** `sequence`, `base_folder`, `filename`, `crf`; optional `level_lock`, `level_lock_frames`, `level_lock_flicker`, `level_lock_local`, `crossfade`, `crossfade_frames`, `audio_declick`.<br>**Out:** `path` (final MP4). |

## Notes

- **VRAM / windows:** no Context Windows node or `off` bypass uses automatic 5s/1.25s windows for long latents. Step/ref caches (`liteca`, `reuse`, `ref-cache`) are skipped in multi-window renders, like Tela does for windowed renders.
- **Studio takes are sticky:** changing prompts/settings does not overwrite an existing take; use `Delete generation` or `Regenerate selected`.
- **Engine version:** aligned with Tela **v0.6.0** (ABI v5). If an option is rejected, update via `install.py --download --force`.
- **License:** Tela is BUSL-1.1 (free for personal / under $1M use); this pack downloads it rather than redistributing it.

## Files

- `nodes.py` — core Tela nodes (loaders, sampler, preview, scheduler, selectors, latent save/load, refiner encode).
- `joint_core.py`, `joint_nodes.py` — independent refine nodes.
- `h3studio/` — H3 Studio timeline, planner/sampler/decoder nodes, web UI, workflows and tests.
- `docs/nodes/` — node screenshots.
- `docs/NODES.md` — full tooltip-level reference.
- `workflows/` — ready workflows.
