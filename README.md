# MTS: сессии пользователей на базовых станциях

Данные: сессии подключения пользователей к вышкам, Шанхай, июнь–ноябрь 2014.

## Структура

```
data/raw/            исходные xlsx (не в git)
data/processed/      parquet после подготовки (не в git)
src/mts/             пакет: config, io, geo, pit, features/, t1_session/, t2…t5/
notebooks/00_data/   подготовка данных и EDA
notebooks/t1_session/  задача 1: длительность сессии и следующая вышка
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
```

## Задача 1: длительность сессии и следующая вышка

Разбиение по времени: train июнь–сентябрь, valid октябрь, test ноябрь. Все признаки считаются строго по прошлому.

| Задача | Лучший baseline | Модель (LightGBM) |
|---|---|---|
| 1.1 Длительность, MAE | 37,8 мин | **31,1 мин** |
| 1.2 Следующая вышка, Acc@1 (смена вышки) | 0,354 | **0,410** |

Подробно — [reports/t1_session/summary.md](reports/t1_session/summary.md).

## Задача 4. Аномалии переходов между координатами

[Ноутбук исследования](notebooks/t4_anomalies/01_movement_anomalies.ipynb) содержит предобработку исходных Excel, сравнение K-Means и DBSCAN до и после поправки на паузу, кластерную псевдоразметку и прогноз следующего сигнала с Random Forest. Графики, метрики и ограничения приведены в ячейках.

Для запуска нужны те же 12 Excel в `data/raw` и установленный пакет MTS. Предварительный запуск задачи 1 не требуется. Ноутбук сохраняет промежуточные таблицы в `data/processed/t4_anomalies`.

```powershell
.\.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\t4_anomalies\01_movement_anomalies.ipynb
```
