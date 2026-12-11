# ErrorCorrector

Эксперименты с корректорами ошибок ИИ по статье [arXiv:2106.15416](https://arxiv.org/abs/2106.15416). Это Python-переделка [MATLAB](https://github.com/Mirkes/Error-corrector) и [C++](https://github.com/olgashemagina/BAISim) версий.

**Постановка.** ResNet18 обучается без одного класса (target). Корректор учится отличать признаки нового класса от признаков старых классов. Если корректор срабатывает, предсказание меняется на target. Качество сравнивается с baseline — ResNet18, обученной на всех классах.

**Архитектуры.** Упрощённый корректор — это полный корректор с одним кластером. Поэтому обе архитектуры реализованы одним классом `ErrorCorrector`:

```
признаки avgpool → проекция (PCA / Кайзер / хвост / без) → диспетчер (KMeans по новому классу) → локальный сепаратор кластера
```

`n_clusters=1` даёт упрощённую архитектуру, `n_clusters>1` — полную. Сепаратор выбирается по имени: `fisher`, `lda`, `svm`, `logreg`, `rf`, `xgb`, `knn`.

## Структура

```
src/
  data/        registry.py (датасеты), pool.py (все картинки датасета), splits.py (единый сплит)
  models/      resnet.py (ResNet18, CIFAR-stem), trainer.py, checkpoints.py (локально / MLflow по тегам)
  corrector/   projection.py, dispatcher.py, separators.py, corrector.py (ErrorCorrector)
  features.py  признаки avgpool + кэш в output/features
  metrics.py   F1 по явным labels, P_c, метрики нового класса и «поломки» старых
  experiment.py  общий протокол: prepare_target_data → evaluate_corrector → run_target (логирование)
  report.py    сводные таблицы sweep'а
  plots.py, tracking.py
scripts/       train_backbone.py, run_experiments.py, make_report.py
notebooks/     explore_target.ipynb (картинки для одного target), reference/corrector_from_matlab.ipynb
splits/        сохранённые сплиты (в git)
docs/          cifar_resnet_stem.md, full_architecture_review.md
tests/         сплиты, метрики, корректор на синтетике
```

## Протокол данных

Все картинки датасета (CIFAR-10: train+test, ImageNette: train+val) один раз делятся стратифицированно по классам. Сплит не зависит от target и сохраняется в `splits/<dataset>_seed<seed>.json`:

| часть | доля | используется для |
|---|---:|---|
| `backbone_train` | 70 % | обучения baseline (все классы) и моделей без target |
| `backbone_val` | 10 % | выбора лучшей эпохи |
| `corrector_fit` | 10 % | старых классов при обучении корректора |
| `test` | 10 % | итоговой оценки корректора и baseline |

- Новый класс для обучения корректора — картинки target из всех частей, кроме `test`. Модель без target их не видела.
- В тест попадают все картинки target из `test` плюс подвыборка старых классов из `test`, так что доля target равна `--test-target-share` (по умолчанию 0.4, как раньше; `natural` — без подвыборки).
- Тест не видит ни одна ResNet, включая baseline, и не видит корректор. На нём считаются все метрики: F1, P_c, AUC.

## Метрики

| метрика | смысл |
|---|---|
| `f1_macro`, `f1_class_*` | новый пайплайн (ResNet + корректор), все классы |
| `baseline_f1_macro`, `power_macro`, `power_class_*` | baseline на том же тесте и мощность коррекции $P_c = F1_{new} / F1_{baseline}$ |
| `target_recall`, `target_precision`, `target_f1` | нашёл ли корректор новый класс |
| `old_damage_rate` | доля старых объектов, которые ResNet классифицировала верно, а корректор перевёл в target (подробно ниже) |
| `old_false_alarm_rate`, `old_f1_macro`, `old_f1_macro_delta` | насколько корректор сломал старые классы |
| `sep_auc`, `sep_balanced_accuracy`, `sep_sensitivity`, `sep_specificity` | качество разделения «новый / старые» на тесте; `sep_train_auc` — на обучении, только для сравнения |
| `excluded_old_f1_macro` | модель без target на старых классах (исключённый класс в F1 не входит) |

### Метрики нового класса и «поломки» старых: как считаются

Код: `new_class_metrics` в [`src/metrics.py`](src/metrics.py). Всё считается **только на тестовой выборке** одного target T (новый класс + подвыборка старых классов, доля T = `--test-target-share`).

Для каждого тестового объекта известны три вещи:

| обозначение | что это |
|---|---|
| $y$ | истинный класс |
| $\hat y_{\text{base}}$ | ответ ResNet **без** T (класс T она предсказать не может) |
| $\hat y_{\text{corr}}$ | ответ пайплайна: T, если корректор сработал (score > 0), иначе $\hat y_{\text{base}}$ |

По ним объекты разбиваются на группы:

| группа | условие | что с ней делает корректор |
|---|---|---|
| **N** — новый класс | $y = T$ | должен сработать |
| **O** — старые классы | $y \ne T$ | не должен срабатывать |
| **O✓** — старые, распознанные верно | $y \ne T$ и $\hat y_{\text{base}} = y$ | если сработает, сломает правильный ответ |
| **O✗** — старые, распознанные неверно | $y \ne T$ и $\hat y_{\text{base}} \ne y$ | если сработает, ошибка останется ошибкой (класс другой, но всё равно неверный) |

Срабатывание корректора обозначим $\hat y_{\text{corr}} = T$.

| метрика | формула | смысл |
|---|---|---|
| `target_recall` | $\dfrac{\#\{N:\ \hat y_{\text{corr}}=T\}}{\#N}$ | какую долю нового класса нашли |
| `target_precision` | $\dfrac{\#\{N:\ \hat y_{\text{corr}}=T\}}{\#\{\hat y_{\text{corr}}=T\}}$ | какая доля срабатываний действительно новый класс |
| `target_f1` | $2PR/(P+R)$ | баланс двух предыдущих |
| `old_damage_rate` | $\dfrac{\#\{O✓:\ \hat y_{\text{corr}}=T\}}{\#O✓}$ | **какую долю правильных ответов ResNet на старых классах корректор испортил** |
| `old_false_alarm_rate` | $\dfrac{\#\{O:\ \hat y_{\text{corr}}=T\}}{\#O}$ | доля ложных срабатываний на всех старых объектах (O✓ и O✗) |
| `old_f1_macro` | macro-F1 по старым классам для $\hat y_{\text{corr}}$ | качество старых классов после корректора |
| `old_f1_macro_delta` | `old_f1_macro` − macro-F1 по старым классам для $\hat y_{\text{base}}$ | насколько корректор изменил качество старых классов (обычно < 0) |

**Пример.** В тесте 600 объектов нового класса и 900 старых. ResNet без T верно распознала 810 старых (O✓) и ошиблась на 90 (O✗). Корректор сработал на 560 новых, на 81 объекте из O✓ и на 30 из O✗:

- `target_recall` = 560 / 600 = 0.933;
- `target_precision` = 560 / (560 + 81 + 30) = 0.835;
- `old_damage_rate` = 81 / 810 = **0.100**: 10 % правильных ответов стали ошибками;
- `old_false_alarm_rate` = (81 + 30) / 900 = 0.123.

**Как читать вместе.** `target_recall` и `old_damage_rate` тянут в разные стороны. Чем охотнее корректор срабатывает, тем больше он находит нового класса и тем больше портит старых. Итоговые `f1_macro` и `power_macro` учитывают обе стороны, поэтому методы сравниваются по ним. Пара recall/damage объясняет, за счёт чего получился результат: например, «нашёл почти всё, но сломал 20 % старых» или «почти ничего не сломал, но нашёл половину». `old_damage_rate` не зависит от доли нового класса в тесте, а `target_precision` зависит: при `--test-target-share 0.4` она выше, чем при естественных 10 %.

## Запуск

```bash
conda activate corrector
pip install -e ".[dev]"
```

1. Обучить ResNet (baseline и модели без каждого класса). Для CIFAR-10 используется ResNet18 с изменённым первым слоем для картинок 32×32, подробности в [docs/cifar_resnet_stem.md](docs/cifar_resnet_stem.md). Чекпоинты сохраняются в `models/<split_id>/` и в MLflow, эксперимент `backbone_<dataset>`:

```bash
python -m scripts.train_backbone --dataset cifar10 --all --max-epochs 40 --patience 5
```

2. Прогнать корректоры. По умолчанию это все targets × 7 сепараторов × `n_clusters` 1 и 10, эксперимент `correctors_<dataset>`:

```bash
python -m scripts.run_experiments --dataset cifar10
```

Варианты бывших ноутбуков:

```bash
python -m scripts.run_experiments --projection none                                    # без снижения размерности
python -m scripts.run_experiments --n-components 100 --variance-range 0.60 0.99        # хвост PCA
python -m scripts.run_experiments --n-components 100 --variance-range-sweep 0.98:0.20:-0.01   # перебор хвоста
python -m scripts.run_experiments --threshold balanced                                 # порог по ROC, как в MATLAB
```

3. Собрать таблицы для README и графики:

```bash
python -m scripts.make_report --dataset cifar10 --metrics f1_macro power_macro target_recall old_damage_rate
python -m scripts.make_report --dataset cifar10 --plot tail_variance
```

Тесты: `pytest`. Без pytest: `python -m tests.run_without_pytest`.

MLflow-сервер берётся из `.env` (`MLFLOW_TRACKING_URI` и логин). Для отладки можно писать локально: `MLFLOW_TRACKING_URI=file:./mlruns`.

## Все варианты запуска

### `scripts/train_backbone.py` — обучение ResNet18

| флаг | по умолчанию | что делает |
|---|---|---|
| `--dataset` | `cifar10` | `cifar10` или `imagenette` (см. `src/data/registry.py`) |
| `--baseline` / `--target T [T ...]` / `--all` | обязателен один | baseline на всех классах / модели без каждого T / baseline + без каждого класса |
| `--max-epochs` (`--epochs`) | 15 | **верхняя граница** эпох (см. «Как выбирается лучшая эпоха») |
| `--select-by` | `val_f1_macro` | правило выбора сохраняемой эпохи: `val_f1_macro`, `val_accuracy`, `val_loss`, `last` |
| `--patience N` | выкл. | ранняя остановка, если `--select-by` не улучшается N эпох |
| `--lr`, `--batch-size`, `--num-workers` | 1e-3, 64, 2 | Adam и загрузчики |
| `--augment` | выкл. | случайные кропы и флипы при обучении |
| `--seed` | 42 | seed обучения **и** сплита (`splits/<dataset>_seed<seed>.json`) |
| `--max-batches N` | выкл. | только для отладки: N батчей на эпоху |

Результат: `models/<dataset>_seed<seed>/resnet18_{baseline,without<T>}.pth` и run в MLflow-эксперименте `backbone_<dataset>` с тегами `kind`, `target`, `split_id`, `best_epoch`.

### `scripts/run_experiments.py` — корректоры

Один запуск = один **sweep**. В MLflow (эксперимент `correctors_<dataset>`) он выглядит как дерево из 1 + (число targets) run'ов, а не как run на каждую комбинацию:

```
sweep-run "<sweep_id>"                 ← одна строка в списке; раскрывается в targets
│  params: все аргументы командной строки + настройки архитектур simple.* / full.*
│          (whiten, n_components, fit_on, dispatcher, local_separators, threshold, …)
│  metrics: <architecture>.<separator>.<metric> — среднее по targets (если проекция одна)
│  artifacts: results.csv (всё: target × архитектура × сепаратор × все метрики), report.md,
│             architectures.md (таблица «параметр × simple/full» + отличия от MATLAB и старых ноутбуков)
│
├── target-run "cifar10_t0_airplane"   ← одна «модель без класса 0», как раньше в ноутбуке
│      params: target, чекпоинты, размеры выборок, проекция, simple.* / full.*
│      metrics: baseline_f1_macro, excluded_old_f1_macro,
│               simple.lda.f1_macro, simple.lda.power_macro, full.knn.target_recall, ...
│      artifacts: results.csv этого target, confusion_matrices/<arch>_<sep>.png
├── target-run "cifar10_t1_automobile"
└── ...
```

В MLflow-метрики попадают только ключевые метрики (`KEY_METRICS` в `src/experiment.py`): `f1_macro`, `power_macro`, `target_*`, `old_*`, `sep_auc`, `sep_balanced_accuracy`. Все остальные, включая F1 и P_c по каждому классу и время, лежат в `results.csv`. При переборе хвоста PCA шаг метрики равен `100 × variance_min`, поэтому вкладка Metrics сразу рисует график «метрика от хвоста».

**Какие модели используются.** Для каждого target T нужны две ResNet на сплите `<dataset>_seed<seed>`: модель без T (из неё берутся все признаки) и baseline (только для $P_c$). Поиск (`resolve_checkpoint` в `src/models/checkpoints.py`):
1. локальный файл `models/<dataset>_seed<seed>/resnet18_without<T>.pth` / `resnet18_baseline.pth`, если он есть;
2. иначе последний завершённый run в MLflow-эксперименте `backbone_<dataset>` с тегами `kind=without<T>` / `baseline` и `split_id=<dataset>_seed<seed>`; чекпоинт скачивается в `models/`;
3. если нет ни того, ни другого — ошибка с подсказкой запустить `train_backbone`.

Локальный файл важнее MLflow: чтобы взять модель с сервера, удалите локальную копию. В каждом run корректора параметры `excluded_checkpoint` и `baseline_checkpoint` = `<файл>@<sha>`, sha совпадает с тегом `checkpoint_sha` run'а обучения — так всегда видно, на каких моделях посчитан результат.

| флаг | по умолчанию | что делает |
|---|---|---|
| `--dataset` | `cifar10` | |
| `--targets T [T ...]` | все классы | какие классы считать новыми |
| `--separators` | все: `fisher lda svm logreg rf xgb knn` | методы разделения (`src/corrector/separators.py`) |
| `--n-clusters K [K ...]` | `1 10` | `1` = упрощённый корректор, `>1` = полный (диспетчер на K кластеров) |
| `--threshold` | `native` | `native` — родной `predict` сепаратора, `balanced` — порог по ROC на train (как в MATLAB); у каждого кластера свой |
| `--projection` | `pca` | `pca` или `none` (только центрирование, плюс деление на std при whiten) |
| `--n-components` | `kaiser` | число, `kaiser` или `all` |
| `--no-whiten` | whitening включён | |
| `--fit-on` | `negative` | по каким объектам строится PCA: старые классы / новый класс / все |
| `--variance-range MIN MAX` | выкл. | оставить только компоненты с накопленной дисперсией в [MIN, MAX] («хвост») |
| `--variance-range-sweep START:STOP:STEP` + `--variance-max` | выкл. | перебор нижней границы хвоста, верхняя = `--variance-max` (0.99) |
| `--test-target-share` | `0.4` | доля нового класса в тесте; `natural` — естественные пропорции |
| `--seed` | 42 | какой сплит использовать и random_state сепараторов |
| `--experiment` | `correctors_<dataset>` | имя MLflow-эксперимента |
| `--sweep` | время запуска | имя группы run'ов, по нему собирается отчёт |
| `--no-figures` | картинки включены | не логировать confusion matrix (быстрее для больших сеток) |

Типовые наборы:

```bash
python -m scripts.run_experiments                                            # ваш many_separability_methods, simple + full
python -m scripts.run_experiments --projection none                          # ..._no_dim_reduction
python -m scripts.run_experiments --n-components 100 --variance-range 0.60 0.99          # feature_residual
python -m scripts.run_experiments --n-components 100 --variance-range-sweep 0.98:0.20:-0.01 --n-clusters 1   # plot_res
python -m scripts.run_experiments --n-components 200 --no-whiten --separators fisher --threshold balanced --n-clusters 10   # как MATLAB
python -m scripts.run_experiments --targets 9 --separators lda knn --n-clusters 1 3 5 10 20 --sweep clusters-t9   # влияние числа кластеров
```

### Как анализировать результаты

1. **Быстрый ответ — `report.md` в sweep-run'е** (Artifacts). Там таблицы «новый класс × сепаратор» для `f1_macro`, `power_macro`, `target_recall`, `old_damage_rate`, отдельно для simple и full, с средним в последней строке, в формате таблиц README.
2. **Сравнение методов в UI.** В списке run'ов оставьте только sweep-run'ы (фильтр `tags.level = 'sweep'`) и добавьте колонки `simple.lda.f1_macro`, `full.lda.f1_macro` и т.п. Каждая строка — один sweep, то есть одна настройка эксперимента. Через Compare видно, какая настройка лучше в среднем.
3. **Один новый класс.** Откройте target-run. На вкладке Metrics лежат все сепараторы и обе архитектуры одного класса, в Artifacts — confusion matrix каждого.
4. **Произвольный анализ — `results.csv`**: одна строка = один корректор на одном target, все метрики.

```python
import pandas as pd
df = pd.read_csv("output/reports/correctors_cifar10/<sweep>/results.csv")   # make_report кладёт её сюда
df.pivot_table(index="separator", columns="architecture", values=["f1_macro", "old_damage_rate"])
df.groupby(["architecture", "separator"])[["target_recall", "old_damage_rate"]].mean()
```

5. **Дозапуск.** Если прогон упал, повторите его с тем же `--sweep` и оставшимися `--targets`. `make_report` склеит таблицы всех target-run'ов этого sweep'а, а повторы уберёт.

### `scripts/make_report.py` — таблицы и графики из MLflow

| флаг | по умолчанию | что делает |
|---|---|---|
| `--dataset` / `--experiment` | `correctors_<dataset>` | откуда читать run'ы |
| `--sweep` | последний | какой запуск |
| `--metrics` | `f1_macro power_macro` | любые метрики из таблицы выше, например `target_recall old_damage_rate sep_auc` |
| `--plot PARAM` | выкл. | графики метрик от параметра (например, `tail_variance`); таблицы тогда усредняются по нему |
| `--output` | `output/reports/<experiment>/<sweep>/report.md` | куда записать markdown; рядом всегда кладётся `results.csv` |

### Ноутбук и тесты

- `notebooks/explore_target.ipynb` — один target: проекции, распределение скоров, ROC, confusion matrix, сравнение сепараторов без MLflow.
- `pytest` или `python -m tests.run_without_pytest`.

## Как выбирается лучшая эпоха

Эпоху выбирает `train_model` в [`src/models/trainer.py`](src/models/trainer.py). После каждой эпохи модель оценивается на части `backbone_val`: тест для этого не используется, исключённый класс в F1 не входит. Сохраняется состояние лучшей эпохи по правилу `--select-by`. Именно оно лежит в `.pth` и в MLflow.

Где это видно в MLflow (эксперимент `backbone_<dataset>`):
- параметр `max_epochs` — верхняя граница (то самое «15»);
- метрика и тег `best_epoch` — какая эпоха сохранена (нумерация с 1), `epochs_trained` — сколько эпох реально прошло (меньше `max_epochs` при `--patience`);
- кривые `val_f1_macro`, `val_loss`, `val_accuracy`, `train_loss` по шагам — на вкладке Metrics;
- параметр и тег `select_by` — каким правилом выбирали;
- тег `stop_reason` — почему обучение остановилось: `max_epochs` (прошли все эпохи) или `early_stop` (`--patience N` эпох подряд без улучшения `select_by`; без `--patience` ранней остановки нет);
- артефакт `training_curves.png` — ключевая метрика (`select_by`) и loss по эпохам, пунктиром отмечена сохранённая эпоха, в заголовке — причина остановки.

Своё правило добавляется одной строкой в `SELECTION_RULES` в `src/models/trainer.py`: `"имя": (ключ в записи эпохи, больше_лучше)`. После этого оно сразу доступно как `--select-by имя`. Если нужна метрика, которой ещё нет в записи эпохи, добавьте её в словарь `record` в `train_model`.

## Полная архитектура и диспетчер

Коротко: корректор учится на признаках ResNet **без** target. Baseline (ResNet **с** target) в нём не участвует, она нужна только для $P_c$. Диспетчер — это KMeans по признакам нового класса. Каждый объект отправляется к ближайшему центроиду, и его судьбу решает сепаратор этого кластера («все старые классы против этого подтипа нового класса»). При `n_clusters=1` получается упрощённый корректор.

Подробно, с пошаговым сравнением с ноутбуком MATLAB, ошибками старого ноутбука и тем, где каждый шаг реализован сейчас, — в [docs/full_architecture_review.md](docs/full_architecture_review.md).

## Новый эксперимент: куда и как писать

Главное правило: **логика живёт в `src/`, запуск — в `scripts/`, ноутбуки только смотрят на результат.** Тогда эксперимент воспроизводим и сразу попадает в MLflow в общем формате.

| что придумали | куда писать | что сделать |
|---|---|---|
| новый метод разделения | `src/corrector/separators.py` | добавить фабрику в `SEPARATORS`. Подойдёт любой sklearn-классификатор с `decision_function` или `predict_proba`. Он сразу появится в `--separators` и будет работать в обеих архитектурах |
| новая проекция или предобработка признаков | `src/corrector/projection.py` | поле в `ProjectionConfig` + ветка в `Projector.fit/transform` + флаг в `scripts/run_experiments.py` (`projection_grid`). Параметр сам попадёт в MLflow через `as_params` |
| другой диспетчер (GMM, по всем данным и т.п.) | `src/corrector/dispatcher.py` | класс с `fit(positives)`, `predict(X)`, `labels_`, `cluster_sizes_`; выбор через поле в `CorrectorConfig` |
| новая метрика | `src/metrics.py` | функция + вызов в `evaluate_corrector` (`src/experiment.py`); `make_report --metrics` её подхватит |
| перебор параметра (сетка) | `scripts/run_experiments.py` | ещё один цикл или флаг; значение передавать в `GridPoint(extra=..., step=...)`: оно попадёт колонкой в results.csv (графики `make_report --plot`) и шагом метрик в MLflow |
| **другой протокол** (другие negatives/positives, другие данные), например исходная задача MATLAB «CR против WR» | `src/experiment.py` + новый скрипт в `scripts/` | функция, которая собирает `TargetData` (или свой датакласс) из нужных частей сплита, и скрипт по образцу `run_experiments.py` со своим `--experiment`. Пример ниже |
| новый датасет | `src/data/registry.py`, `src/data/pool.py` | запись в `DATASET_REGISTRY` и ветка в `build_pool`; сплит создастся сам при первом запуске |
| быстрая проверка идеи | `notebooks/` | копия `explore_target.ipynb`; когда идея устоялась, перенести код в `src/` и запускать скриптом |

Пример: протокол «CR против WR» (как в MATLAB) для модели без target на старых классах:

```python
# src/experiment.py
def prepare_cr_wr_data(dataset: str, target: int, **kwargs) -> TargetData:
    data = prepare_target_data(dataset, target, **kwargs)
    neg = data.negative                                   # старые классы из corrector_fit
    correct = neg.preds == neg.labels
    return replace(
        data,
        negative=FeatureSet(neg.indices[correct], neg.features[correct], neg.preds[correct], neg.labels[correct]),
        positive=FeatureSet(neg.indices[~correct], neg.features[~correct], neg.preds[~correct], neg.labels[~correct]),
    )
```

Дальше нужны свои метрики (ошибки ResNet ловятся, а не меняются на target), то есть отдельная `evaluate_cr_wr`, и скрипт `scripts/run_cr_wr.py` с `--experiment cr_wr_<dataset>`. Сам `ErrorCorrector` менять не нужно.

Чего лучше не делать: писать логику в ноутбуке и логировать вручную через `mlflow.log_metric` (именно так появлялись разные имена метрик и чужие картинки в run'ах), а также строить свой `random_split` вместо частей сплита.

## Результаты

Новые таблицы появятся после переобучения моделей (`make_report.py`).
