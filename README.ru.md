# ComfyUI-TelaEngine

[English](README.md) | **Русский**

MiniMax H3 в ComfyUI: движок **Tela C++/CUDA** прямо внутри обычного графа, таймлайн **H3 Studio** и отдельные ноды для refine.

- Ноды TelaEngine работают как с H3 Studio, так и без неё.
- H3 Studio — подпакет `h3studio/` внутри этого пака.
- Реальные скриншоты нод из ComfyUI лежат в [`docs/nodes/`](docs/nodes/).
- Полные подсказки по каждому полю: [`docs/NODES.md`](docs/NODES.md). Руководство по интерфейсу Studio: [`h3studio/README.ru.md`](h3studio/README.ru.md).

## Установка

1. Установи пак и перезапусти ComfyUI — ноды появятся в категориях **tela** и **H3 Studio**.
2. Открой любой Tela-воркфлоу и найди ноду **Tela H3 Engine Installer**: нажми **Install Tela** (прогресс загрузки/установки виден прямо в ноде) или **--force reinstall**, чтобы заменить движок последним релизом. При необходимости выбери `cu134` / `cu128` в самой ноде — терминал не нужен.
3. Модели берутся из обычных папок `models/`; декодер превью `taeh3_decoder_int8.safetensors` скачивается при первом использовании.

Вручную из терминала: `python install.py` в папке пака (`python install.py --download --force` — переустановить или обновить).

## Типичные графы

**Генерация через Tela**

```text
Tela H3 Load Diffusion -> Tela H3 Context Windows -> Tela H3 Sampler -> VAEDecode
Tela Basic Scheduler / Sampler Selector / Preview подключаются к своим входам
Tela H3 Continue -> Tela H3 Sampler (опционально, настройки extend/prepend)
```

**Таймлайн H3 Studio**

```text
H3StudioTimeline -> H3StudioPlanConditioning -> H3StudioPlanSampler
-> H3DecodeTakes -> H3AutoCut
```


![Редактор H3 Studio](docs/ui/editor.png)

## Ноды

### Базовые ноды TelaEngine

| Скриншот | Нода и назначение | Входы → Выходы |
|---|---|---|
| <a href="docs/nodes/TelaH3LoadDiffusion.png"><img src="docs/nodes/TelaH3LoadDiffusion.png" width="220" alt="Tela H3 Load Diffusion"></a> | **Tela H3 Load Diffusion** (`TelaH3LoadDiffusion`)<br>Создаёт конфиг Tela: чекпоинт и опции движка. | **Входы:** `checkpoint` (модель), `quant` (`dit=int8/w4a8/w4a4/nvfp4/bf16`), `text_quant`, `spark` (sparse attention), `spark_topk`, `spark_warmup`, `spectral`, `qkv_chunk`, `swiglu_quant`, `cuda_graph`, `step_cache` (`off/reuse/tea/taylor/liteca`), `vram_budget` (например `8gb`), `extra_options`; опционально `model` (подсказка чекпоинта).<br>**Выход:** `tela` (`TELA_CONFIG`). |
| <a href="docs/nodes/TelaH3LoadLoraStack.png"><img src="docs/nodes/TelaH3LoadLoraStack.png" width="220" alt="Tela H3 Load LoRA Stack"></a> | **Tela H3 Load LoRA Stack** (`TelaH3LoadLoraStack`)<br>Добавляет LoRA-строки в конфиг Tela. | **Входы:** `tela`, `loras` (строки: имя, сила, вкл).<br>**Выход:** `tela` (`TELA_CONFIG`). |
| <a href="docs/nodes/TelaH3ContextWindows.png"><img src="docs/nodes/TelaH3ContextWindows.png" width="220" alt="Tela H3 Context Windows"></a> | **Tela H3 Context Windows** (`TelaH3ContextWindows`)<br>Окна для длинных латентов; без ноды или c `off` включаются авто-окна 5s/1.25s. | **Входы:** `tela`; `type`: `off` (bypass), `comfy` (`context_length`, `context_overlap`, `window_blend`, `sequential_steps`, `carry_frames`, `window_rope`, `prefix_noise_aug`, `split_cond`, `split_mode`), `obvpm` (`window_seconds`, `overlap_seconds`), `auto`, а также `single_pass` для H3 Studio (чанкинг по сегментам сохраняется, внутри сегмента чанкинга нет; single-pass на сегмент).<br>**Выход:** `tela` (`TELA_CONFIG`). |
| <a href="docs/nodes/TelaH3Preview.png"><img src="docs/nodes/TelaH3Preview.png" width="220" alt="Tela H3 Preview"></a> | **Tela H3 Preview** (`TelaH3Preview`)<br>Живое превью шагов (опционально). | **Входы:** `tae` (`auto/off/decoder`), `fps`, `auto_download_if_missing`.<br>**Выход:** `TELA_PREVIEW`. |
| <a href="docs/nodes/TelaBasicScheduler.png"><img src="docs/nodes/TelaBasicScheduler.png" width="220" alt="Tela Basic Scheduler"></a> | **Tela Basic Scheduler** (`TelaBasicScheduler`)<br>Строит обычный SIGMAS-график на AV-сетке H3. | **Входы:** `scheduler`, `steps`, `denoise`, `video_shift`.<br>**Выход:** `SIGMAS`. |
| <a href="docs/nodes/TelaH3Sampler.png"><img src="docs/nodes/TelaH3Sampler.png" width="220" alt="Tela H3 Sampler"></a> | **Tela H3 Sampler** (`TelaH3Sampler`)<br>Денойзинг через Tela (замена KSampler). | **Входы:** `tela`, `positive` (CONDITIONING), `latent_image` (LATENT), `seed`, `tela_sampler` (имя), `sigmas` (SIGMAS), `video_shift`, `audio_shift`; опционально `preview`, `continue_latent`, `model_patch`, `controlnet_strength`, `controlnet_start_percent`, `controlnet_end_percent`, `control_latent`.<br>**Выход:** `LATENT` (очищенный видео+аудио латент). |
| <a href="docs/nodes/TelaH3Continue.png"><img src="docs/nodes/TelaH3Continue.png" width="220" alt="Tela H3 Continue"></a> | **Tela H3 Continue** (`TelaH3Continue`)<br>Настройки `continue_latent` для extend/prepend-якоря. | **Входы:** `tela`, `side` (`tail/head`), `frames` (длина якоря), `at` (смещение), `audio` (захватывать и аудио), `soft` (мягкий keyframe вместо жёсткого lock).<br>**Выход:** `tela` (`TELA_CONFIG`). |
| <a href="docs/nodes/TelaH3RefinerEncode.png"><img src="docs/nodes/TelaH3RefinerEncode.png" width="220" alt="Tela H3 2K IC Refiner Encode"></a> | **Tela H3 2K IC Refiner Encode** (`TelaH3RefinerEncode`)<br>Готовит 2K/IC refine: апскейл и in-context кондиционирование по клипам. | **Входы:** `latent`, `megapixels` (целевой MP), `debug`, `clip`, `video_vae`, `prompt`; опционально `layout` (раскладка join), `upscale_model`, `mods` (RefMods).<br>**Выходы:** `conditioning`, `latent` (увеличенный), `layout`. |
| <a href="docs/nodes/TelaH3LatentInfo.png"><img src="docs/nodes/TelaH3LatentInfo.png" width="220" alt="Tela H3 Latent Info"></a> | **Tela H3 Latent Info** (`TelaH3LatentInfo`)<br>Показывает кадры/ширину/высоту латента. | **Входы:** `latent`, `megapixels` (целевой размер; 0 = без изменений).<br>**Выходы:** `frames`, `width`, `height`, `width_megapixels`, `height_megapixels`. |
| <a href="docs/nodes/TelaH3SaveAVLatent.png"><img src="docs/nodes/TelaH3SaveAVLatent.png" width="220" alt="Tela H3 Save AV Latent"></a> | **Tela H3 Save AV Latent** (`TelaH3SaveAVLatent`)<br>Сохраняет AV-латент в `tela_av_latent_v1`. | **Входы:** `latent`, `path`.<br>**Выход:** `path` (записанный файл). |
| <a href="docs/nodes/TelaH3LoadAVLatent.png"><img src="docs/nodes/TelaH3LoadAVLatent.png" width="220" alt="Tela H3 Load AV Latent"></a> | **Tela H3 Load AV Latent** (`TelaH3LoadAVLatent`)<br>Загружает AV-латент, например для `continue_latent`. | **Вход:** `path`.<br>**Выход:** `LATENT`. |
| <a href="docs/nodes/TelaSamplerSelector.png"><img src="docs/nodes/TelaSamplerSelector.png" width="220" alt="Tela Sampler Selector"></a> | **Tela Sampler Selector** (`TelaSamplerSelector`)<br>Выбор имени сэмплера Tela. | **Вход:** `sampler_name`.<br>**Выход:** `tela_sampler` (COMBO). |
| <a href="docs/nodes/TelaSchedulerSelector.png"><img src="docs/nodes/TelaSchedulerSelector.png" width="220" alt="Tela Scheduler Selector"></a> | **Tela Scheduler Selector** (`TelaSchedulerSelector`)<br>Выбор имени планировщика. | **Вход:** `scheduler`.<br>**Выход:** `scheduler` (COMBO). |

### Ноды refine (работают без Studio)

| Скриншот | Нода и назначение | Входы → Выходы |
|---|---|---|
| <a href="docs/nodes/TelaH3JointLatent.png"><img src="docs/nodes/TelaH3JointLatent.png" width="220" alt="Tela H3 Joint Latent"></a> | **Tela H3 Joint Latent** (`TelaH3JointLatent`)<br>Склеивает сохранённые бандлы Studio, тейки или обычные видео в один латент на непрерывный сегмент. | **Входы:** `sequence` (пути, по одному на строку); опционально `vae`, `audio_vae` (для сырых видео), `width`, `height` (целевой размер).<br>**Выходы:** `latent`, `layout` (`OBVPM_H3_JOINT`). |
| <a href="docs/nodes/TelaH3JointConditioning.png"><img src="docs/nodes/TelaH3JointConditioning.png" width="220" alt="Tela H3 Joint Conditioning"></a> | **Tela H3 Joint Conditioning** (`TelaH3JointConditioning`)<br>Загружает `.cond` по клипам для joint-раскладки. | **Вход:** `layout`; опционально `clip`, `prompt` (запасной промпт, если у клипа нет `.cond`).<br>**Выход:** `conditioning`. |
| <a href="docs/nodes/TelaH3JointAudioMask.png"><img src="docs/nodes/TelaH3JointAudioMask.png" width="220" alt="Tela H3 Joint Audio Mask"></a> | **Tela H3 Joint Audio Mask** (`TelaH3JointAudioMask`)<br>Удерживает аудио, пока перерисовывается картинка. | **Входы:** `latent`, `audio_denoise` (0 = сохранить аудио).<br>**Выход:** `latent` (с аудио-маской). |
| <a href="docs/nodes/TelaH3JointRender.png"><img src="docs/nodes/TelaH3JointRender.png" width="220" alt="Tela H3 Joint Render"></a> | **Tela H3 Joint Render** (`TelaH3JointRender`)<br>Декодирует refined-латент(ы) и собирает сегменты в один MP4. | **Входы:** `samples`, `vae`, `audio_vae`, `base_folder`, `filename_prefix`, `crf`, `window_seconds`; опционально `layout`, `source_audio` (взять исходное аудио вместо сэмплированного).<br>**Выход:** `path`. |
| <a href="docs/nodes/TelaH3EncodeVideo.png"><img src="docs/nodes/TelaH3EncodeVideo.png" width="220" alt="Tela H3 Video Encoder"></a> | **Tela H3 Video Encoder** (`TelaH3EncodeVideo`)<br>Кодирует обычное видео в H3 AV-латент + раскладку одного клипа. | **Входы:** `video_path`, `vae`, `audio_vae`; опционально `width`, `height` (0 = авто).<br>**Выходы:** `latent`, `layout`, `frames`. |

### Ноды H3 Studio

| Скриншот | Нода и назначение | Входы → Выходы |
|---|---|---|
| <a href="docs/nodes/H3StudioTimeline.png"><img src="docs/nodes/H3StudioTimeline.png" width="220" alt="H3 Studio Timeline"></a> | **H3 Studio Timeline** (`H3StudioTimeline`)<br>Редактор таймлайна и планировщик. Один prompt-клип = один таск. | **Входы:** `timeline_data` (JSON таймлайна), `width`, `height`, `base_folder`, `filename_prefix`, `overlap_frames`.<br>**Выходы:** `plan` (`H3_PLAN`), `plan_json`. |
| <a href="docs/nodes/H3StudioPlanConditioning.png"><img src="docs/nodes/H3StudioPlanConditioning.png" width="220" alt="H3 Studio Plan Conditioning"></a> | **H3 Studio Plan Conditioning** (`H3StudioPlanConditioning`)<br>Готовит латенты, гайды, аудио и референсы для каждого таска плана. | **Входы:** `plan`, `clip`, `vae`, `audio_vae`.<br>**Выход:** `prepared` (`H3_PREP`). |
| <a href="docs/nodes/H3StudioPlanSampler.png"><img src="docs/nodes/H3StudioPlanSampler.png" width="220" alt="H3 Studio Plan Sampler"></a> | **H3 Studio Plan Sampler** (`H3StudioPlanSampler`)<br>Выполняет подготовленные таски по одному сегменту: core или Tela. | **Входы:** `prepared`; `controlnet_strength`, `controlnet_start_percent`, `controlnet_end_percent`; опционально `model`, `model_patch`, `tela`, `preview`, `sampling`.<br>**Выходы:** `sequence` (бандлы латентов), `count`, `plan` (JSON-отчёт). |
| <a href="docs/nodes/H3DecodeTakes.png"><img src="docs/nodes/H3DecodeTakes.png" width="220" alt="H3 Decode Takes"></a> | **H3 Decode Takes** (`H3DecodeTakes`)<br>Декодирует бандлы латентов в обрезанные MP4-тейки + sidecar'ы. | **Входы:** `sequence`; опционально `vae`, `audio_vae`, `model`, `clip` (face refine), `color_lock` (`chain/off`).<br>**Выходы:** `sequence` (пути MP4), `count`, `plan`. |
| <a href="docs/nodes/H3AutoCut.png"><img src="docs/nodes/H3AutoCut.png" width="220" alt="H3 AutoCut"></a> | **H3 AutoCut** (`H3AutoCut`)<br>Собирает декодированные тейки в финальный бесшовный MP4. | **Входы:** `sequence`, `base_folder`, `filename`, `crf`; опционально `level_lock`, `level_lock_frames`, `level_lock_flicker`, `level_lock_local`, `crossfade`, `crossfade_frames`, `audio_declick`.<br>**Выход:** `path` (итоговый MP4). |

## Полезно знать

- **VRAM и окна:** без ноды Context Windows (или при `off`-bypass) длинные латенты автоматически рендерятся окнами 5s/1.25s. Step/ref-кэши (`liteca`, `reuse`, `ref-cache`) в многовиндовом рендере отключаются, как и в самой Tela.
- **Тейки Studio липкие:** правка промпта/настроек не перезаписывает готовый тейк; используй `Delete generation` или `Regenerate selected`.
- **Версия движка:** пак рассчитан на Tela **v0.6.0** (ABI v5). Если опция не принимается — обнови через `install.py --download --force`.
- **Лицензия:** Tela — BUSL-1.1 (бесплатно для личного использования и до $1M оборота); пак её скачивает, а не распространяет.

## Файлы

- `nodes.py` — базовые ноды Tela (лоадеры, сэмплер, превью, планировщик, селекторы, save/load латента, refiner encode).
- `joint_core.py`, `joint_nodes.py` — независимые ноды refine.
- `h3studio/` — таймлайн H3 Studio, планировщик/сэмплер/декодер, веб-интерфейс, воркфлоу и тесты.
- `docs/nodes/` — скриншоты нод.
- `docs/NODES.md` — подробный справочник по полям.
- `workflows/` — готовые воркфлоу.
