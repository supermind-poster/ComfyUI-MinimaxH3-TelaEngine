# ComfyUI-TelaEngine

[English](README.md) | **Русский**

Запуск **MiniMax H3** через C++/CUDA-движок [Tela](https://github.com/sfumato-ai/tela) **внутри процесса** ComfyUI, при этом остальной граф (энкодер + штатный `VAEDecode`) остаётся нетронутым. Полный справочник по нодам: [`docs/NODES.md`](docs/NODES.md) (на английском).

## Ноды

| Нода | Назначение |
|---|---|
| `Tela H3 Load Diffusion` | Выпадающий список чекпоинтов + опции оптимизации движка → непрозрачный конфиг. |
| `Tela H3 Load LoRA Stack` | Цепочка строк LoRA (имя/сила/включена), добавляемых в конфиг. |
| `Tela H3 Context Windows` | Настройки окон на конфиге с UI по типу: `off` (пропуск мимо), `comfy` (пошаговые окна движка Tela), `obvpm` (внешние окна с якорением по клипам) или `auto`. |
| `Tela Basic Scheduler` | Аналог BasicScheduler ComfyUI для Tela: scheduler/steps/denoise/`video_shift` → стандартный тензор `SIGMAS`. |
| `Tela H3 Sampler` | Замена KSampler: кондиционирование + AV-латент + `tela_sampler` + `sigmas` → прогон DiT Tela → очищенный AV-латент для штатного `VAEDecode`. |
| `Tela Sampler Selector` / `Tela Scheduler Selector` | Выбор имени; COMBO-выходы для входа сэмплера `tela_sampler` и входа `scheduler` планировщика. |
| `Tela H3 Preview` | Живое превью TAEH3: кадры каждого шага проигрываются анимацией 128px в превью прогресса сэмплера. |
| `Tela H3 2K IC Refiner Encode` | Кодирование OBVPM 2K IC-рефайна: апскейл общего латента + in-context референсы по клипам + joint-таблица. Вход `layout` опционален. |
| `Tela H3 Latent Info` | Геометрия H3-латента: кадры/ширина/высота (+ размеры под мегапиксельный бюджет). |

```
Tela H3 Load Diffusion ──► Tela H3 Load LoRA Stack ──► Tela H3 Context Windows ──► Tela H3 Sampler ──► VAEDecode
Tela Basic Scheduler ────────────────────── SIGMAS ───────────────────────────────►  sigmas
Tela Sampler Selector ────────────────────────────────────────────────────────────►  tela_sampler
Tela H3 Preview ──────────────────────────────────────────────────────────────────►  preview (опционально)
MiniMaxH3ReferenceToVideo / Joint Conditioning ───────────────────────────────────►  positive / latent_image
```

## Возможности сэмплера

- **Расписание — снаружи**: `Tela Basic Scheduler` делает то же, что `BasicScheduler` ComfyUI (список планировщиков `simple`, `sgm_uniform`, `karras`, `exponential`, `ddim_uniform`, `beta`, `normal`, `linear_quadratic`, `kl_optimal`, …; `steps`; `denoise`) на AV flow-сетке H3 с `video_shift` и выдаёт обычный тензор `SIGMAS`. Сэмплер принимает `sigmas` напрямую, поэтому между ними работает любая стандартная нода сигм — `SplitSigmas` / `SplitSigmasDenoise` для low/high-проходов, `ManualSigmas` или сторонние планировщики.
- **Denoise / частичные сигмы**: полное расписание стартует из шума; частичное — из входного латента, зашумлённого до `sigmas[0]`; расписание, заканчивающееся выше 0, получает обратное масштабирование шума как в ComfyUI (`x / (1 - sigma_last)`), чтобы выход high-сигм можно было подать в low-сигмы.
- **Выбор сэмплера тоже снаружи**: вход `tela_sampler` (COMBO; подключите `Tela Sampler Selector` или выберите прямо на ноде).
- **Маски/пины**: `noise_mask` латента (например, пины OBVPM) учитывается — маскированные шаги сохраняются точно, и в видео, и в аудио.
- **Оконный режим** задаётся нодой `Tela H3 Context Windows` на конфиге:
  - *off*: пропускает конфиг мимо без изменений, как будто ноды нет (настройки окон не добавляются).
  - *comfy*: пошаговые окна движка Tela на одном запросе — `context_length`/`context_overlap` в кадрах (`17n+5`), `window_blend` (`auto` / `average` / `pin` / `warmup`), `sequential_steps` / `carry_frames`, `window_rope` (`local`/`global`). `average`/`warmup` требуют 0-history сэмплер; для multistep — `pin`.
  - *obvpm*: внешние окна с якорением по клипам на OBVPM joint-таймлайне (окно/оверлап в секундах, clip-shaped 5k+2 шагов, смена кондиционирования только по held head), обычные скользящие окна для обычного кондиционирования.
  - *auto* (по умолчанию): `obvpm` при multi-clip joint-таблице, иначе `comfy`.
  - Нода показывает только настройки выбранного типа (`off` — ничего, `auto` — обе группы).
  - Без этой ноды сэмплер откатывается к старому авто-режиму: одно окно на клип для multi-clip joint-таймлайна; авто-окна движка только при нехватке VRAM на одиночный проход.
- **Превью**: с подключённым декодером TAEH3 кадры каждого шага проигрываются как живая зацикленная анимация (APNG 128px) в превью прогресса сэмплера. Не подключено/обойдено — превью выключено (явно, а не по авто-умолчанию движка).
- **Опции самодостаточны на каждый запуск**: каждый рендер начинается с `reset=on` (иначе движок объединяет опции `tela_set` с прошлым запуском, и переключатели вроде step-cache или старые LoRA «прилипают»).
- **Применение LoRA**: fold на BF16/INT8 чекпоинтах; автоматически `:branch` на пред-квантованных self-contained W4A4/NVFP4 чекпоинтах (fold там запрещён). Плотные AdaLN-адаптеры на curve-form (pruned) чекпоинтах автоматически портируются в `.diff`/`.diff_b`, а метаданные ComfyUI (*.config) из портированных файлов вырезаются.
- **Жизненный цикл VRAM**: handle движка кэшируется между рендерами (быстрые повторы). Кнопка ComfyUI *Unload model and cache* (и восстановление после OOM) закрывает его, освобождая веса движка без перезапуска ComfyUI; следующий рендер открывает движок заново.
- **Без CFG**: у MiniMax H3 нет ручки CFG, поэтому виджета `cfg` нет. Поддерживаются T2VA, Ref2VA (`minimax_refs`) и FL2VA (`minimax_keyframes`).

`quant_norm`, `attn_gate`, `mlp_gate`, `pdl` — **автоматические** фьюжны движка (опций для них нет, поэтому и виджетов нет).

## Установка

1. **Движок — `python install.py`.** Запускать Python'ом ComfyUI из этой папки. Устанавливает `tela.dll` + CUDA-зависимости в `bin/` (копирует из локальной установки Tela, если найдена, иначе скачивает последний GitHub-релиз с проверкой SHA256). Опции: `--download`, `--cuda cu128`, `--source DIR`, `--dest DIR`, `--force`. Биндинг ищет сначала в `<node>/bin`; `TELA_DLL`/`TELA_BIN` или системная установка Tela — запасные варианты.
2. **Корни моделей — автоматически.** Сэмплер передаёт корень моделей ComfyUI как `models=<root>`, поэтому чекпоинты/текстовый энкодер/VAE/LoRA находятся без переменных окружения. `COMFYUI_MODELS`/`TELA_MODELS` тоже работают (авто-`models=` тогда не добавляется); явный `models=` в `extra_options` имеет приоритет.
3. **Декодер превью TAEH3 — автоматически.** Нода Preview при первом использовании скачивает `taeh3_decoder_int8.safetensors` (~10 МБ) с HuggingFace в `models/vae_approx`, если валидный TAEH3 не найден.
4. Перезапустите ComfyUI. Ноды появляются в категории **tela**.

## Воркфлоу (`workflows/`)

- `tela_h3_ref2va_base.json` — базовый Ref2VA воркфлоу (UNETLoader-подсказка → Load Diffusion → LoRA Stack → Sampler → нативный декод → SaveVideo).
- `obvpm_tela.json` / `obvpm_tela_ic_refiner.json` — таймлайн-воркфлоу OBVPM (ветки 2K + 2K IC refine).

## Заметки и ограничения

- **Переход со старых воркфлоу**: у сэмплера больше нет встроенных виджетов `sampler_name` / `scheduler` / `steps` / `denoise` / `manual` / `sigmas`(текст) / `window_seconds` / `overlap_seconds`. Переподключите `Tela H3 Sampler`: `tela_sampler` (из Tela Sampler Selector или комбо), `sigmas` (из Tela Basic Scheduler или любой SIGMAS-ноды); окна перенесите в `Tela H3 Context Windows` между LoRA-стеком и сэмплером.
- **Версия движка важна**: некоторые опции есть только в свежих сборках Tela (например, `step-cache=liteca` отвергается старым `tela.dll`). Если опция не распознаётся — обновите движок через `install.py --force`.
- **Шум**: seed запроса управляет seeded torch RNG (воспроизводимо по seed, но не бит-в-бит с philox-потоком Tela).
- **Петлевые склейки (wrap tie)**: циклическая склейка, где последний дубль держит первый клип в хвосте (`wrap_tie`), сэмплером специально не обрабатывается — две копии рефайнятся независимо, и детализация на стыке петли может прыгать.
- **Изоляция падений**: сбой внутри `tela.dll` уронит ComfyUI вместе с собой.
- **Лицензия**: Tela — BUSL-1.1 (бесплатно для личного использования / до \$1M выручки). Пак не распространяет Tela; `install.py` её скачивает.

## Файлы

- `nodes.py` — все ноды (лоадер, LoRA-стек, сэмплер, превью, refiner encode, селекторы, latent info).
- `tela_binding.py` — ctypes-зеркало `engine.h` (ABI v5), кэш движка, проверка размеров структур, проводка прогресса/превью.
- `tela_request.py` — синтез `request.safetensors` для DiT Tela (раскладка/позиции/патчи/шум/сигмы) из тензоров ComfyUI.
- `windowing.py` — арифметика скользящих окон и смешивания (математика кадров OBVPM).
- `adaln_port.py` — портирование dense→curve AdaLN LoRA в базис `adaln_t_table` чекпоинта.
- `install.py` — установка движка Tela в `<node>/bin`.
- `__init__.py` — `comfy_entrypoint`, мягкая проверка движка, хук выгрузки VRAM.
- `docs/NODES.md` — полный справочник по нодам (EN).
- `README.md` / `README.ru.md` — описание (EN / RU).
