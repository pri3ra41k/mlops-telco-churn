# DATASET_CARD

## Источник и лицензия

- Датасет: Telco Customer Churn (Kaggle), https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- Оригинал: образец данных IBM, https://github.com/IBM/telco-customer-churn-on-icp4d
- Файл: `WA_Fn-UseC_-Telco-Customer-Churn.csv` (7043 строки, 21 колонка)
- Лицензия: `<ПРОВЕРИТЬ НА СТРАНИЦЕ ДАТАСЕТА>` (на Kaggle указано, что файлы данных принадлежат авторам оригинала; датасет используется в учебных целях)
- SHA256 исходного файла: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`

Хэш посчитан для файла, который использовался в проекте. Если вы скачаете файл заново с Kaggle, пересчитайте его (`Get-FileHash -Algorithm SHA256 <файл>`) и при отличии обновите значение.

## Признаки и целевая переменная

Исходные признаки (19 шт. + идентификатор + таргет):
- `customerID` - идентификатор клиента (в данных не используется и удаляется)
- `gender` - пол (`Male`, `Female`)
- `SeniorCitizen` - клиент пенсионного возраста (`0`, `1`)
- `Partner` - есть партнёр (`Yes`, `No`)
- `Dependents` - есть иждивенцы (`Yes`, `No`)
- `tenure` - сколько месяцев клиент с оператором
- `PhoneService` - подключена телефонная связь (`Yes`, `No`)
- `MultipleLines` - несколько линий (`Yes`, `No`, `No phone service`)
- `InternetService` - тип интернета (`DSL`, `Fiber optic`, `No`)
- `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` - дополнительные услуги (`Yes`, `No`, `No internet service`)
- `Contract` - тип контракта (`Month-to-month`, `One year`, `Two year`)
- `PaperlessBilling` - электронный счёт (`Yes`, `No`)
- `PaymentMethod` - способ оплаты (4 значения)
- `MonthlyCharges` - ежемесячный платёж
- `TotalCharges` - сумма за всё время (есть пропуски)
- `Churn` - целевая переменная (`Yes` -> `1` - клиент ушёл, `No` -> `0` - остался)

Расчетные признаки в `v2`:
- `n_services` = число подключённых услуг (`PhoneService`, `MultipleLines`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` со значением `Yes`) + 1, если есть интернет
- `avg_monthly_spend` = `TotalCharges / max(tenure, 1)`
- `is_new_customer` = `1`, если `tenure <= 12`, иначе `0`

## Разбиение на train / val / test

1. Удаляются полные дубликаты (их в файле нет: `customerID` уникален) и колонка `customerID`; `TotalCharges` приводится к числу, `Churn` кодируется в `0/1`. Остается 7043 строки.
2. Стратифицированное разбиение по `Churn` с `random_state=42`:
   - `test`: 20% (1409 строк)
   - `val`: 20% от оставшихся = 16% (1127 строк)
   - `train`: 64% (4507 строк в `v1`, 4500 строк в `v2`)
3. Наборы `val` и `test` по строкам совпадают между `v1` и `v2`, `test` не используется для подбора параметров.

## Препроцессинг

- `v1` (`1.0.0`): удаление `customerID` и дубликатов, приведение `TotalCharges` к числу, кодирование таргета, базовый сплит.
- `v2` (`2.0.0`): удаление из `train` строк без `TotalCharges` (7 строк, это клиенты с `tenure=0`) + добавление 3 расчетных признаков.
- В пайплайне модели: медианный `SimpleImputer` + `StandardScaler` для числовых; `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")` для категориальных.

## Ограничения и проблемы данных

- В `TotalCharges` 11 пропусков (0.16%): пустые строки у клиентов с `tenure=0`.
- Дисбаланс классов: уход клиента около 26.5%.
- Нет временных меток, поэтому нельзя сделать разбиение по времени.
- Данные относятся к одному оператору и обезличены, нет информации о периоде сбора.

## Версии в ClearML и SHA256

Версия `v1` (`1.0.0`):
- ClearML Dataset ID: `<DATASET_V1_ID>`
- Ссылка: `<ССЫЛКА НА DATASET V1>`
- Размеры: `train=(4507, 20)`, `val=(1127, 20)`, `test=(1409, 20)`
- `train.csv`: `79e250ffcdd1ea64924bf5cc202ca0d2a382851fb66efad7d49916b17df7dc87`
- `val.csv`: `6669b1a3c33e6ad52cda61baa45756af21bf0e82119b79ad6e4e950d390c2c3f`
- `test.csv`: `cb6dae3646cd589a9742c1ebe66458a243863f8b5a386d5c4a4830ee949841ce`

Версия `v2` (`2.0.0`, родитель `v1`):
- ClearML Dataset ID: `<DATASET_V2_ID>`
- Ссылка: `<ССЫЛКА НА DATASET V2>`
- Размеры: `train=(4500, 23)`, `val=(1127, 23)`, `test=(1409, 23)`
- `train.csv`: `c8d1166ec93b9f36f97b32bdc7a6ed7313db9633c450a8c2409eaea8cf863c2c`
- `val.csv`: `161c47098f0966006405c6f67bcce3e4fede7a799c953ee9c3cbab742c3d7cd5`
- `test.csv`: `7fc9c4c73dcd5bd5d93797e29db7d892c961d120d1b9c817feccd29066977db6`
