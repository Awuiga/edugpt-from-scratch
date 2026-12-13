# EduGPT from Scratch

**Русский** · [English](README.en.md)

Учебный decoder-only Transformer на PyTorch для продолжения англоязычных образовательных текстов. В проекте есть byte-level BPE, две реализации каузального внимания и Weight Tying между эмбеддингом токенов и выходной проекцией.

## Мои эксперименты

Я написал [семь файлов проекта](src/). В [benchmark.py](src/benchmark.py) я сравниваю логиты и скорость Manual Attention и SDPA, проверяю, что входной и выходной слои используют один объект весов, и считаю параметры с Weight Tying и без него. Общая матрица сократила их число на **23,30%**.

## Дополнительный запуск с Codex

По моему плану Codex запустил бенчмарк и обучение на **RTX 2070**, проверил сохранённые веса и сравнил 48 генераций. Модель с SDPA и Weight Tying прошла **10 000 шагов за 292,96 с**. Test perplexity составила **370,49**. В [отчёте](reports/report.md) приведены условия замеров и дополнительные проверки.

## Архитектура

```mermaid
flowchart TD
    A["Токены · контекст до 256 позиций"] --> B["Эмбеддинги токенов и позиций · 256"]
    B --> C["6 блоков Transformer · 8 голов на блок"]
    C --> D["LayerNorm и выходная проекция"]
    D --> E["Логиты следующего токена · 8192 варианта"]
    B -. "Общая матрица весов токенов" .-> D
```

В каждом блоке две остаточные ветки с предварительной нормализацией. Первая выполняет каузальное self-attention, вторая — MLP с GELU и скрытым слоем шириной 1024. Ручная версия явно вычисляет оценки, накладывает маску и применяет softmax. Версия SDPA вызывает `scaled_dot_product_attention` с `is_causal=True`.

### Weight Tying

`token_embedding.weight` и `lm_head.weight` ссылаются на один объект `nn.Parameter` размером `[8192, 256]`. В параметрах AdamW он встречается один раз. Bias выходного слоя остаётся отдельным.

| Конфигурация | Обучаемые параметры |
|---|---:|
| Без Weight Tying | 9 002 496 |
| С Weight Tying | 6 905 344 |
| Экономия | **2 097 152 (23,30%)** |

Эксперимент с Weight Tying измеряет экономию параметров. Полное обучение проведено в одной конфигурации с общими весами.

[![Сравнение числа параметров](reports/weight_tying.png)](reports/weight_tying.png)

## Данные и обучение

`src/data.py` читает FineWeb-Edu в потоковом режиме, используя конфигурацию `sample-10BT`. После перемешивания с seed 42 и буфером на 10 000 документов скрипт выделяет до 30 000 документов для обучения и по 1000 для валидации и теста. BPE обучается на train. После каждого закодированного документа добавляется `[EOS]`, поток разбивается на неперекрывающиеся окна по 256 токенов, а цели сдвигаются на один токен. [Карточка FineWeb-Edu и условия использования](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

В эксперименте повторно использованы локальные тензоры.

| Выборка | Токены | Полные окна |
|---|---|---|
| train | 37 394 414 | 146 071 |
| val | 500 000 | 1 953 |
| test | 500 000 | 1 953 |

| Настройка | Значение |
|---|---:|
| Seed | 42 |
| Размер батча | 16 |
| Шаги обучения | 10 000 |
| Оптимизатор | AdamW |
| Максимальный learning rate | 0,0003 |
| Warmup | 500 шагов |
| Learning rate после косинусного спада | 0,00003 |
| Ограничение нормы градиента | 1,0 |
| Точность на CUDA | FP16 autocast с GradScaler |

## Результаты запуска с Codex

| Метрика | SDPA с Weight Tying |
|---|---|
| Обновления AdamW | 9 998 |
| Training loss на шаге 10 | 169,351639 |
| Training loss на шаге 10 000 | 5,917431 |
| Validation loss | 5,972328 |
| Test loss | 5,914830 |
| Test perplexity | 370,4913 |
| Время всего запуска | 292,96 с |

Время включает запуск, загрузку данных, обучение, валидацию и сохранение. Loss на validation и test усреднён по целевым токенам во всех полных окнах. Test perplexity равна `exp(test_loss)`. [Полный отчёт](reports/report.md) · [Точные метрики](reports/metrics.json)

### Кривые обучения

Training loss записывался каждые 10 шагов. Светлая линия показывает значения на отдельных батчах, тёмная — центрированное скользящее среднее по 31 замеру. Ось loss логарифмическая.

[![Training loss по батчам и скользящее среднее](reports/training_loss.png)](reports/training_loss.png)

[![Расписание learning rate](reports/learning_rate.png)](reports/learning_rate.png)

[История обучения в CSV](reports/training_history.csv)

### Мой бенчмарк Manual Attention и SDPA

Обе версии замерены на одинаковых весах и входах `[16, 256]` с Weight Tying. На RTX 2070 взяты средние за 50 прямых проходов и 20 обучающих шагов после 10 разогревочных итераций. В замерах использован FP16 autocast.

| Замер | Manual Attention | SDPA | Ускорение |
|---|---|---|---|
| Прямой проход | 14,606 мс | 6,650 мс | 2,20× |
| Обучающий шаг | 46,335 мс | 26,887 мс | 1,72× |

Максимальная абсолютная разница FP32 logits — **7,63 × 10⁻⁵**. [Проверка эквивалентности и условия замеров](reports/report.md)

[![Время прямого прохода](reports/forward.png)](reports/forward.png)

[![Время обучающего шага](reports/training_step.png)](reports/training_step.png)

### Дополнительное сравнение генераций

На четырёх фиксированных англоязычных промптах проверены temperature `0.3`, `0.7`, `1.0`, `1.3` и top-k `10`, `40`, `100`. Для каждой из 48 генераций seed сбрасывался на 42, лимит — 200 новых токенов.

При temperature 0,3 и top-k 10 модель зацикливалась на фразах вроде «the same time». При 1,3 и top-k 100 повторов словесных триграмм не было, но в тексте преобладали обрывки и выдуманные слова. Ни один из 48 ответов не дал связного объяснения по теме промпта.

Вывод штатного скрипта с настройками `temperature=0.7` и `top_k=40`.

> Machine learning is a branch of the use of the first, and the same time, the other-p.
> The a person is the two-and gatreal of the PD-h.
> The “A” and the the.
> The A. It is a very much as the dress of the people of a pesties. The people of the, or, a few years and the following the the same time that the first two.
> Stand the that the most of the same time. If you are the Passe, the they are many of the same in the first in the some of the their.
> The S.
> The most people have been by the same time of the Sod, the the
> The […]

[Сравнительная таблица](reports/generation_comparison.md) · [Все 48 ответов и оценки](reports/generation.json)

### Ограничения

Модель обучалась предсказывать следующий токен. Генерация может терять тему, повторять формулировки и содержать ошибки в учебных объяснениях. Результаты получены на одном обученном checkpoint, четырёх промптах и одном seed генерации.

## Запуск на Windows

Проверено на RTX 2070 с Python 3.13.2 и PyTorch 2.14.1+cu126. Для запуска на GPU нужна сборка PyTorch с CUDA. [Установка PyTorch](https://pytorch.org/get-started/locally/)

```powershell
git clone https://github.com/Awuiga/edugpt-from-scratch.git
Set-Location edugpt-from-scratch
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/data.py
python src/benchmark.py
python src/train.py
python src/evaluate.py
python src/generate.py
```

`data.py` создаёт токенизатор и тензоры в `data/`. Если файлы уже готовы, пропустите этот шаг. `train.py` пишет `data/checkpoint.pt` и продолжает обучение из него, если файл существует. Для обучения с нуля укажите новый путь или сохраните предыдущий checkpoint отдельно. Параметры `use_sdpa`, `tie_weights` и настройки генерации находятся в `config.yaml`. Для оценки и генерации используйте конфигурацию соответствующего checkpoint.

`benchmark.py` работает на случайных входах без датасета. Для сравнения числа параметров оставьте `tie_weights: true`. Один запуск `generate.py` даёт одно продолжение. В `reports/` сохранены результаты отдельной серии из 48 запусков.
