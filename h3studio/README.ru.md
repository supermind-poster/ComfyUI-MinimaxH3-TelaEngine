# H3 Studio

[English](README.md) | **Русский**

H3 Studio — аддон-таймлайн внутри `ComfyUI-TelaEngine` (`h3studio/`). Позволяет собрать многосегментный таймлайн MiniMax H3, генерировать его посегментно, смотреть превью тейков и собирать финальный MP4.

- Базовые ноды TelaEngine (лоадеры, сэмплер, refine, joint render и т.д.) описаны в [README пака](../README.ru.md).
- Скриншоты нод лежат в [`../docs/nodes/`](../docs/nodes/); редактор целиком показан ниже.

![Редактор H3 Studio: таймлайн, превью, инспектор Prompt & Cast](../docs/ui/editor.png)

## Установка и запуск

Отдельно ставить не нужно: аддон загружается через `ComfyUI-TelaEngine/__init__.py`; после обновления пака перезапусти ComfyUI. Готовые воркфлоу лежат в `h3studio/workflows/` и синхронизированы в `ComfyUI/user/default/workflows/` (базовые TelaEngine-воркфлоу — в `../workflows/`). В каждом Tela-воркфлоу есть нода **Tela H3 Engine Installer**: нажми в ней **Install Tela** или **--force reinstall**, чтобы скачать/обновить движок с видимым прогрессом (терминал не нужен; см. README пака).

## Ноды Studio

| Нода | Назначение | Входы -> Выходы |
|---|---|---|
| **H3 Studio Timeline** (`H3StudioTimeline`) | Редактор и планировщик (plan only). Одно поле `project_name` (базовая папка) само создаёт все папки и нумерованные выходы. | **Входы:** `timeline_data`, `width`, `height`, `project_name`, `overlap_frames` **Выходы:** `plan`, `plan_json`, `upscale` |
| **H3 Studio Plan Conditioning** (`H3StudioPlanConditioning`) | Готовит латенты, гайды, аудио и референсы по плану. | **Входы:** `plan`, `clip`, `vae`, `audio_vae` **Выход:** `prepared` |
| **H3 Studio Sampling** (`H3StudioSampling`) | Единственная нода настроек сэмплинга. | **Входы:** `seed`, `steps`, `cfg`, `sampler_name`, `scheduler`, `sigmas`, `denoise`, `audio_denoise`, `video_shift`, `audio_shift` **Выход:** `sampling` |
| **H3 Studio ControlNet Loader** (`H3StudioControlNetLoader`) | Загружает патч MiniMax H3 Fun ControlNet вместе с strength/schedule. | **Входы:** `name`, `strength`, `start_percent`, `end_percent` **Выход:** `model_patch` |
| **H3 Studio Plan Sampler** (`H3StudioPlanSampler`) | Сэмплит подготовленные Stage 1 таски (core или Tela) в latent-бандлы. | **Входы:** `prepared`, `sampling`; опционально `model`, `model_patch`, `tela`, `preview` **Выходы:** `sequence`, `count`, `plan` |
| **H3 Studio Plan Upsampler** (`H3StudioPlanUpsampler`) | Stage 2 conditioning + sampling (core или Tela): `2k`, `2k_ic`, `2k_addguide`; опциональный temporal `de_rope` (frame-hold smear + точное восстановление 24 fps при декоде, spatial только если `megapixels` отличается от draft); сохраняет refined latent-бандлы. | **Входы:** `sequence`, `plan`, `mode`, `megapixels`, `auto_vram_windows`, `de_rope`, `sampling`, `clip`, `vae`, `audio_vae`, `prompt`; опционально `model`, `tela`, `upscale_model`, `preview`, `base_video` **Выходы:** `sequence`, `count`, `plan` |
| **H3 Decode Takes** (`H3DecodeTakes`) | Декодирует latent-бандлы в MP4-тейки + `.mctx` sidecar'ы (чанками для upscale-бандлов). | **Входы:** `sequence`; опционально `vae`, `audio_vae`, `model`, `clip`, `color_lock`, `tela`, `preview`, `crf`, `window_seconds` **Выходы:** `sequence`, `count`, `plan` |
| **H3 AutoCut** (`H3AutoCut`) | Собирает тейки в финальный бесшовный MP4, имена берёт из плана Timeline. | **Входы:** `sequence`, `plan`, `crf`; опционально `output` (`final` / `upscale_final`), `level_lock*`, `crossfade*`, `audio_declick` **Выход:** `path` |

## Типичный воркфлоу

```text
H3StudioTimeline -> H3StudioPlanConditioning -> H3StudioPlanSampler
-> H3DecodeTakes -> H3AutoCut
Stage 2:
H3StudioPlanUpsampler -> H3DecodeTakes -> H3AutoCut
```


## Таймлайн кратко

- **Дорожка промптов:** клипы идут без пропусков с кадра 0. На панели: `+ Cut`, `+ Extend`, `+ Prepend`, `Split`, `Delete`. Геометрия extend-цепочек проверяется прямо в редакторе: root/cut-клипы прилипают к сетке H3 `17k+5`, extend-клипы — к блокам `51` кадр (`39f pin + 51k общая AV-сетка`); старые таймлайны с произвольными extend-длительностями чинятся автоматически, показывая новые длины и статус. Стыки extend используют **soft hold** (`mask_ramp_frames=10`, `mask_ramp_edge=0.4`, `mask_hold=0`): первые 26 кадров 39-кадрового контекста остаются закреплёнными, последние 13 кадров частично перерисовываются и отдаются как переход (заменяя последние 13 кадров родителя), а звук получает 8-тиковый half-cosine release ramp перед стыком — поэтому и картинка, и звук переходят в следующий сегмент плавно, без жёсткого скачка. `Delete` и `Delete track` спрашивают подтверждение перед удалением. `Undo` / `Redo` (или `Ctrl+Z` / `Ctrl+Y` в редакторе) откатывают до 80 последних изменений таймлайна, включая удалённые сегменты и удалённые IC Audio-дорожки. Вставка между клипами — зелёный `+` в полосе над дорожкой; `+` перед первым клипом добавляет новый первый сегмент (существующие сдвигаются вправо, длительности не меняются). В диалоге вставки показываются кадры и секунды.
- **Правка клипа:** тело клипа — перетаскивание/сортировка, края — тримминг; `Trim` включает ripple-тримминг: при правке выбранного клипа меняется только его длина, все остальные клипы сохраняют свои длины, а следующие за ним сдвигаются по таймлайну (общая длина меняется). `Lock length` запрещает тримминг; `Lock` (кнопка на панели, `Lock segment` во вкладке промпта или правый клик) защищает сегмент от обрезки, переноса/сортировки, split и удаления до снятия блокировки; `Magnet` прилипает к краям сегментов, плейхеду, концам таймлайна и 0. Правый клик — меню промпта/удаления.
- **Cut mode (неразрушающие обрезки тейка):** кнопка `Cut mode` на панели включает правку воспроизведения уже сгенерированного тейка без перегенерации и без изменения геометрии генерации. `Split` режет часть под плейхедом (`Snap cuts` ON прилипает к легальной сетке клипа: root/cut `17k+5`, extend `17k` локальных кадров); края клипа в Cut mode обрезают начало/конец первой/последней части; `Delete` удаляет только выбранную часть; `Reset cuts` возвращает полный диапазон `[0..gen_length)`. Если удалить все части, клип остаётся как `NO OUTPUT` (0 кадров) и восстанавливается Reset/Undo; сами тейки и их файлы не меняются. Обрезки хранятся в `take_parts` / `gen_length` в состоянии таймлайна и JSON проекта, переживают `Regenerate selected` и входят в Undo/Redo. Следующий новый или явно перегенерированный `extend` якорится на эффективный конец родителя (конец последней активной части); уже готовые дочерние тейки не инвалидируются и не пересчитываются автоматически — при сдвинутой обрезке кэшированный ребёнок просто играет как жёсткий стык. Длительность выхода всегда равна сумме активных частей.
- **Редактор промпта:** двойной клик по клипу (или `Edit prompt…`). Режим `Normal` — шестисекционный H3-промпт; `Talking Heads` (один режим для одного или нескольких спикеров) открывает внутри редактора сегмента общий промпт, Cast & Scene (сцена + canvas кропов, спикеры, общие картинки), IC Audio-дорожки и промпт/диалоги. Билдер запоминает для каждого клипа, в каком виде вводили промпт — `Raw text` или `Sections` — и открывается в том же виде (сохранённый Raw остаётся Raw, даже если в тексте есть метки секций). Картинки/видео/аудио/RefMods клипа — во вкладке `Media & RefMods`.
- **IC Video / IC Audio:** перетаскивай видео/картинки/аудио прямо на таймлайн. IC Video — выровненный control/repaint-гайд; встроенное аудио видео показывается в `IC VIDEO AUDIO`; явные IC Audio-дорожки и голоса спикеров подмешиваются в аудио-гайд. Во вкладке **IC & ControlNet** три независимые галочки (`in ref`, `in latent`, `in controlnet`) направляют дорожку IC Video в любую из 8 комбинаций: `in ref` нарезает общее IC Video по сегментам в `ref_video_1` / `<Video 1>` (собственные видео клипа сдвигаются на `<Video 2>..`); `in latent` кодирует кадры IC Video в целевой repaint-латент / image guide; `in controlnet` подаёт кадры IC Video в HED/Canny/raw-подсказку ControlNet, когда к `H3StudioPlanSampler` подключён `MODEL_PATCH` со strength > 0. `in_controlnet` без `MODEL_PATCH` игнорируется вместе с `in ref` / `in latent` и отклоняется, если это единственный выбранный вариант. Встроенное аудио IC Video остаётся fallback-источником аудио-гайда, если не включён `Mute Audio`; галочка `Anchor IC Video audio (ref_audio_1)` дополнительно прикрепляет его как `ref_audio_1` (аудио-референс-якорь) даже когда `in_latent` выключен. `Off IC Video` / `Mute Audio` отключают без удаления клипов. `Audio mode` (`exact` / `resample`) — одна глобальная настройка.
- **Разрешение:** на карточке таймлайна задаются **соотношение сторон + мегапиксели**, показывается итоговое `ширина×высота` с округлением до кратности 32 (хранятся как обычные width/height). `overlap_frames` по умолчанию 39.
- **Карточка ноды:** всегда показывает мини-таймлайн дорожки промптов, вписанный по ширине, с цветами/подписями сегментов, перетаскиваемым плейхедом и кнопками Play/Pause/Stop. Клик/перетаскивание по мини-таймлайну двигает плейхед; двойной клик или `Open Editor` открывает полный редактор.
- **Превью в редакторе:** Play/Pause, Stop, Loop, seek-бар и режим сравнения Before/After. Готовые тейки играют на своих местах; там, где тейка нет — карточка-заглушка поверх IC Video/Audio.
- **Генерация:** `Generate selected` дозаполняет только отсутствующие клипы выбранных сегментов; `Regenerate selected` делает новый тейк только для выбранных, сохраняя швы вокруг них: собственные extend/prepend флаги клипа остаются, предыдущий клип с prepend заставляет регенерируемый стать extend, а следующий клип с extend — стать prepend (при цепочке подряд учитываются швы, создаваемые по ходу); `Delete generation` очищает активный тейк сегмента; `Restore take` открывает список **всех ранее сгенерированных клипов** в папке проекта — можно выбрать любой клип, он не обязан совпадать ни с номером сегмента, ни с промптом. Тейки «липкие» и неизменяемые: каждая генерация/перегенерация/restore сохраняет новый файл с уникальным именем (`<prefix>_<метка клипа>_<время>_<токен>`), старые генерации остаются в папке и доступны для restore. Правка промптов/настроек никогда не перезаписывает старые клипы.
- **Длинные сегменты и VRAM:** один prompt-клип остаётся одним таском. В Studio Tela-воркфлоу нода `Tela H3 Context Windows` базовой стадии (та, что идёт в `H3StudioPlanSampler.tela`) стоит в `type=single_pass`: посегментные задачи сохраняются, но внутри сегмента чанкинга нет (каждый сегмент — один полный single-pass; может потребоваться больше VRAM). В upscale/refiner-цепочках Tela остаются окна `obvpm` 5s/1.25s.
- **Стадии и апскейл:** Stage 1 генерирует базовые тейки (`Generate selected` / `Regenerate selected`). Stage 2 — один переключатель на карточке ноды таймлайна рядом с `Open Editor` (`Upscale: OFF / ON`): он переключает булев выход `upscale` (3-й выход `H3StudioTimeline`), подключённый к `H3StudioGroupMute` внутри Frame Stage 2 (визуальная рамка-группа, не сабграф). `H3StudioGroupMute` переводит все ноды своей рамки в `Never` (mute), пока значение говорит OFF, и восстанавливает только те ноды, которые заглушил сам; хардкода байпаса по нодам нет. Режим задаёт воркфлоу: `tela_h3_*` — `2k`, `tela_h3_*_2k_ic` — `2k_ic`. Пока Upscale OFF, нода в байпасе и воркфлоу идёт только по базовому пути; пока ON — выполняется refine по уже сгенерированным базовым тейкам (без базового сэмплинга; при нехватке базовых тейков — понятная ошибка). Tela-воркфлоу разложены по трём Frame (визуальные группы, не сабграфы): `1 - Model load`, `2 - Stage 1 - Base generation`, `3 - Stage 2 - Upscale (bypass toggle)`; в core-воркфлоу первые два. В Tela-воркфлоу два refiner-конфига LoRA (`tela` для 2k и `tela_2k_ic` для 2k_ic). Core-воркфлоу `h3_*` остаются чисто core, без апскейла.

## Файлы проекта

Каждый запуск создаёт нумерованный снимок `output/<project_name>/project_NNN.json` (состояние таймлайна, настройки, статусы/план тасков, манифест превью). Номер `NNN` общий для `final_NNN.mp4` и `refined_final_NNN.mp4` этого запуска. Структура проекта создаётся автоматически:

```text
output/<project_name>/
  refs/                     # копии всех входных изображений / аудио / видео (+ _generated кропы)
  stage_one/
    _preps/  _latents/  _conds/  segment_videos/
  stage_two/
    _preps/  _latents/  _conds/  segment_videos/
  project_001.json ...
  final_001.mp4 ...
  refined_final_001.mp4 ...
```

Stage 1 кладёт preps/latents/conds/segment videos в `stage_one`, Stage 2 — в `stage_two`. При наличии обрезок сэмплер пишет `output/<project_name>/stage_one/_preps/_take_cuts.json`; `H3DecodeTakes` читает его и выдаёт obvpm-совместимые строки обрезки (`path @ enter..exit`) для финальной сборки, а проекты без обрезок сохраняют обычные строки путей. HTTP-маршруты Studio — под `/h3studio/timeline/*` (`project`, `preview`, `upload`, `media`, `media_info`, `delete_take`, `restore_take` и т.д.).

## Файлы и тесты

- `nodes_timeline.py` — планировщик, conditioning, sampler, ControlNet loader, plan upsampler (core/Tela, 2K / 2K IC / 2K AddGuide) и маршруты проекта.
- `timeline_model.py`, `extend.py`, `grid.py` — состояние таймлайна, геометрия и аудио-хелперы.
- `web/h3_timeline.js` — редактор таймлайна, мини-таймлайн на карточке ноды, редактор промпта и превью.
- `workflows/` — готовые Studio-воркфлоу.
- `README.md` — английская версия этого файла.

Тесты запускаются из папки пака Python'ом ComfyUI (GPU не нужен):

```powershell
python -X utf8 h3studio/tests/test_timeline.py
python -X utf8 h3studio/tests/test_tela.py
python -X utf8 h3studio/tests/test_refine.py
python -X utf8 h3studio/tests/test_lazy_prep.py
node --check h3studio/web/h3_timeline.js
```
