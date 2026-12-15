# MTS: сессии пользователей на базовых станциях

Данные: сессии подключения пользователей к вышкам, Шанхай, июнь–ноябрь 2014.

## Структура

```
data/raw/            исходные xlsx (не в git)
data/processed/      parquet/csv после подготовки (не в git)
src/mts/             пакет: config, io, geo, pit, features/, t1_session/, t2_load/, t3…t5/
notebooks/00_data/   подготовка данных и EDA
notebooks/t1_session/  задача 1: длительность сессии и следующая вышка
notebooks/t2_load/     задача 2: оценка загруженности вышки
notebooks/t4_anomalies/ задача 4: аномалии переходов между координатами
reports/, models/    результаты по задачам (бинарники моделей не в git)
```

## Запуск

```powershell
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt -e .
```

Положить 12 файлов `data_*.xlsx` из [датасета](https://drive.google.com/file/d/1TWD3QDBrsn90zxbDom94BF4fR-NOp0Pi/view?usp=sharing) в `data/raw/`, затем:

```powershell
# данные: подготовка, признаки, тест на утечки (~2 мин)
.\.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace notebooks\00_data\01_prepare.ipynb
.\.venv\Scripts\python.exe -m mts.features.sessions
.\.venv\Scripts\python.exe -m mts.features.check_sessions

# задача 1 (~1,5 ч)
.\.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\t1_session\01_duration.ipynb
.\.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\t1_session\02_next_tower.ipynb

# задача 2 (~12 мин; свои данные собирает сама, 00_data не нужен)
.\.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\t2_load\01_load_panel.ipynb
.\.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\t2_load\02_load_model.ipynb
```

Задача 2 без ноутбуков (только обучение и метрики): `.\.venv\Scripts\python.exe -m mts.t2_load --raw data/raw --proc data/processed --out reports/t2_load`.

## Задача 1: длительность сессии и следующая вышка

Разбиение по времени: train июнь–сентябрь, valid октябрь, test ноябрь. Все признаки считаются строго по прошлому.

| Задача | Лучший baseline | Модель (LightGBM) |
|---|---|---|
| 1.1 Длительность, MAE | 37,8 мин | **31,1 мин** |
| 1.2 Следующая вышка, Acc@1 (смена вышки) | 0,354 | **0,410** |

Подробно — [reports/t1_session/summary.md](reports/t1_session/summary.md).

## Задача 2: оценка загруженности вышки

Загрузка вышки в час = среднее число одновременно подключённых пользователей (пользователь-часы за час). Модель по данным до часа *t−1* прогнозирует загрузку в час *t*, переводит её в индекс (прогноз / ёмкость вышки; ёмкость = P90 на train, не меньше 1) и в уровень low / medium / high / overload. Записи без координат (10,3 %) не учитываются; вышки: top-600 по загрузке на train. Разбиение и защита от утечек те же, что в задаче 1; тест на утечки — в `02_load_model.ipynb`.

| Метод (test, ноябрь) | MAE | R² |
|---|---|---|
| **Модель (HistGradientBoosting)** | **0,352** | **0,667** |
| Прошлый час | 0,367 | 0,584 |
| Среднее за 24 ч | 0,568 | 0,287 |
| Среднее вышка × день × час | 0,620 | 0,208 |
| Тот же час неделю назад | 0,678 | −0,178 |

Подробно — `notebooks/t2_load/`, `reports/t2_load/metrics.json`.

## Задача 4. Аномалии переходов между координатами

[Ноутбук исследования](notebooks/t4_anomalies/01_movement_anomalies.ipynb) содержит предобработку исходных Excel, сравнение K-Means и DBSCAN до и после поправки на паузу, кластерную псевдоразметку и прогноз следующего сигнала с Random Forest. Графики, метрики и ограничения приведены в ячейках.

Для запуска нужны те же 12 Excel в `data/raw` и установленный пакет MTS. Предварительный запуск задачи 1 не требуется. Ноутбук сохраняет промежуточные таблицы в `data/processed/t4_anomalies`.

```powershell
.\.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\t4_anomalies\01_movement_anomalies.ipynb
```
