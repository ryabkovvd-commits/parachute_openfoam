# Пакет расчётов валидации для статьи (непроницаемый круглый купол 6 м²)

Набор аддитивных сценариев поверх ветки `main` (`coupled.py`, `cs.py`, `fixed_shape_study.py` и `fixed_urans.py` не изменялись). Все новые Slurm-файлы настроены под раздел `compute1` (`-N 1 -n 36`, OpenFOAM 2212, без `#SBATCH --mem=`).

Перед запуском из корня проекта (`~/porousDisk_bundle`):

```bash
export NOS6_PYTHON=/home/016/apps/dashboard/anaconda3/bin/python
```

### Запуск одной командой `sbatch` (≤ 3 узла × 72 ядра + автоархив)

Единый Slurm-массив `cluster/run_all_validation.slurm` (`#SBATCH --array=0-51%3`, `-N 1 -n 72`, `-t 2-00:00:00` на каждую задачу, `--signal=B:TERM@300`):

```bash
sbatch cluster/run_all_validation.slurm                  # ВСЕ 7 этапов (52 задачи, <= 3 x 72)
sbatch --array=0-42%3 cluster/run_all_validation.slurm   # только Волна 1 (43 задачи)
sbatch --array=43-51%3 cluster/run_all_validation.slurm  # только Волна 2 (45–53°, 9 задач)
```

Задачи выполняются по порядку этапов (`0..2` URANS 49° → `3..10` сетка/`L_t` 30° → `11..18` сетка/`L_t` 45° → `19..21` URANS 15/45/50° → `22..42` замороженная форма 0–50° → `43..48` сгущение 45–50° → `49..51` граница 51–53°), не превышая **3 узла × 72 ядра = 216 ядер**. При завершении последнего задания каждого этапа автоматически запускается `collect` и собирается почтовый архив `transfer_val_<JOB>_<этап>/` (`≤ 32 МБ`), а после самого последнего задания — общий `transfer_val_<JOB>_all/` и `campaign_summary.txt`. Отмена всех задач — одним `scancel <JOB>`.

*(Альтернатива через цепочку отдельных `afterany`-заданий: `bash cluster/submit_validation_chain.sh`.)*

### Автоматический последовательный запуск цепочкой (`afterany`)

Чтобы поставить **все этапы строго друг за другом** (`--dependency=afterany`), не превышая **3 узла по 72 ядра** (`216` ядер суммарно), со сборкой таблиц и автоматической упаковкой почтовых архивов `≤ 32 МБ` (после каждого этапа и единого итогового `transfer_<TAG>_all/`):

```bash
bash cluster/submit_validation_chain.sh --dry-run   # предпросмотр без постановки в очередь
bash cluster/submit_validation_chain.sh             # вся цепочка (этапы 1..7 + архивы)
bash cluster/submit_validation_chain.sh --wave1     # только Волна 1 (этапы 1..5 + архивы)
```

Отмена всей цепочки одной командой сохраняется в `run/validation_chains/<TAG>/cancel_chain.sh`, список всех номеров заданий — в `run/validation_chains/<TAG>/chain_manifest.json`. Если нужен **только** один общий архив в самом конце без промежуточных, передайте `PACK_EACH_STAGE=0`.

---

## Сводка проектов и рекомендуемый порядок запуска

### Волна 1 (приоритет для текущей статьи ВАК 2.5.13)

1. **URANS (`pimpleFoam`) при 49° (уже существующий скрипт на `main`):**
   Перезапуск с сохранённой сетки и полей итерации 2000 из `run/fixed_cfd_continue/9121` (3 варианта шага времени и внешних итераций: `dt_coarse`, `dt_fine`, `dt_fine_outer4`, 2 с физ. времени, осреднение 1–2 с):
   ```bash
   sbatch cluster/fixed_urans.slurm run/fixed_cfd_continue/9121
   ```
   См. подробности в `docs/fixed_urans.md`.

2. **Сеточная сходимость + релаксация + неортогональные корректоры + пересчёт $L_t$ (`--array=0-7`):**
   Фиксированная форма (`input_shape.npy`, без обновления геометрии), 4000 итераций `simpleFoam` (по умолчанию), запись `yPlus` (`onEnd`, без объёмных полей) и `checkMesh -allTopology -allGeometry`.

   | Индекс | Вариант | Сетка (фон) | `relax` | `nonOrtho` | $L_t$, м | $\nu_{t,\mathrm{in}}/\nu$ | Назначение |
   |---:|---|---:|---:|---:|---:|---:|---|
   | 0 | `m1.00_base` | 1,00 (`40×40×64`) | 0,9 | 0 | 1,24 | 17 092 | Базовая сетка серии `8928` (~506 тыс. ячеек) |
   | 1 | `m1.25_base` | 1,25 (`50×50×80`) | 0,9 | 0 | 1,24 | 17 092 | Уровень `9105`/`9121` (~982 тыс. ячеек) |
   | 2 | `m1.50_base` | 1,50 (`60×60×96`) | 0,9 | 0 | 1,24 | 17 092 | Прошла тест парности `9115` (~1,7 млн ячеек) |
   | 3 | `m1.75_base` | 1,75 (`70×70×112`) | 0,9 | 0 | 1,24 | 17 092 | Мелкая сетка `9115` (~2,7 млн ячеек, оценка GCI) |
   | 4 | `m1.50_r05` | 1,50 | 0,5 | 0 | 1,24 | 17 092 | Вклад релаксации 0,5 (устранение подрезки $k/\omega$) |
   | 5 | `m1.50_r05_no2` | 1,50 | 0,5 | 2 | 1,24 | 17 092 | Вклад `nNonOrthogonalCorrectors = 2` |
   | 6 | `m1.50_r05_no2_lt100` | 1,50 | 0,5 | 2 | 0,0073 | 100,6 | Верхняя граница трубной турбулентности ($\sim 10^2$) |
   | 7 | `m1.50_r05_no2_lt10` | 1,50 | 0,5 | 2 | 0,00073 | 10,1 | Низкий уровень фоновой вязкости ($\sim 10^1$) |

   Запуск (с автоматической сборкой `grid_lt_table.csv`, `grid_lt_summary.json` и `summary.md` после завершения массива):
   ```bash
   bash cluster/submit_article_grid_lt.sh run/nos6wall/8928/a30 4000
   # при желании аналогично для 45°:
   bash cluster/submit_article_grid_lt.sh run/nos6wall/8928/a45 4000
   ```

3. **Универсальный URANS (`pimpleFoam`) для опорных углов серии `8928` (`15, 45, 50°`):**
   Строит изолированную сетку (`NOS6_URANS_MESH=1.5` по умолчанию), проверяет равенство числа граней `canopy`/`canopy_slave` после `splitMeshRegions -largestOnly`, выполняет предварительный прогрев `simpleFoam` (`1000` итер., `relax 0.5`), обнуляет физическое время ($t = 0$) и считает `pimpleFoam` (`2,0 с`, осреднение `1,0–2,0 с`, `nNonOrthogonalCorrectors = 2`, с учётом объёмной силы `cordDrag`, записью `pMean`/`UMean` и `yPlus`).
   ```bash
   sbatch cluster/article_urans_angles.slurm run/nos6wall/8928
   ```
   Опционально добавить `0°` или заменить $L_t$:
   ```bash
   NOS6_URANS_ANGLES="0 15 45 50" NOS6_URANS_LT=0.0073 \
     sbatch --array=0-3 cluster/article_urans_angles.slurm run/nos6wall/8928
   ```

4. **Парное сравнение с замороженной формой (`0–50°`, 21 состояние, `--mesh=1.5`):**
   Обёртка над существующим `cluster/submit_fixed_shape_study.sh` (см. `docs/fixed_shape_study.md`), использующая множитель сетки `1.5`, прошедший проверку `9115`:
   ```bash
   bash cluster/submit_fixed_shape_m15.sh run/nos6wall/8928
   ```
   *(Если нужно лишь продлить старую серию `9016` с 200 до 2000 итераций на `mesh=1.25`, используйте `bash cluster/submit_extend_fixed_shape_study.sh run/fixed_shape_study/9016`.)*

---

### Волна 2 (запускать ПОСЛЕ анализа URANS и контроля сетки/$L_t$)

5. **Сгущение углов `45–50°` с шагом `1°` на сетке `--mesh=1.5`:**
   Включает `relax = 0.5`, `nNonOrthogonalCorrectors = 2`, явный контроль шага момента (`--mz-tol=0.001 --mz-rel-tol=0.02`, запись `mz_change` и `mz_rel_change` на каждом проходе), `yPlus`, `checkMesh` и автоматический аудит парности граней и самопересечений триангуляции (`self_intersection_audit.json`).
   ```bash
   # Полный массив 45..50° (45 и 50 — контроли):
   sbatch cluster/nos6_wall_refine_m15.slurm
   # Только промежуточные углы 46..49°:
   sbatch --array=46-49 cluster/nos6_wall_refine_m15.slurm
   # При необходимости скорректировать L_t по итогам волны 1:
   NOS6_LT=0.0073 sbatch cluster/nos6_wall_refine_m15.slurm
   ```

6. **Диагностическая проверка границы статического равновесия `51–53°`:**
   > **Ограничение:** стационарное последовательное сопряжение **не моделирует** динамический процесс складывания купола при 55–60° (нет инерции ткани, присоединённой массы, вытеснения воздуха и динамического провисания строп). Сценарий предназначен только для проверки потери наполненного равновесия, роста самопересечений треугольников и появления ослабленных строп ($l \le l_0$) рядом с экспериментальным углом складывания Носарева ($\alpha_{\text{ск}} \approx 51\text{–}52^\circ$ для $W = 0$, $L/D_0 = 1$).
   ```bash
   sbatch cluster/nos6_collapse_boundary.slurm
   ```
   Если на кластере дополнительно применён пакет самоконтакта (`nos6-self-contact-update.zip`) и установлен `scipy`:
   ```bash
   NOS6_SELF_CONTACT_GAP=0.0001 sbatch cluster/nos6_collapse_boundary.slurm
   ```
   *(На чистой ветке `main` флага `--self-contact` нет; скрипт остановится с явной диагностикой на этапе проверки, не запуская молчаливый расчёт без контакта.)*

---

## Упаковка результатов для переноса по почте (лимит ~32 МБ)

Единый упаковщик `cluster/pack_article_validation.sh` собирает только компактные расчётные и диагностические файлы (`.json`, `.csv`, `.md`, `.txt`, `.dat`, `.npy`, `log.*`, `system/*`, `constant/{cords,transportProperties,turbulenceProperties}`, `boundary.*Split`, `surfacePressure/{master,slave}.vtp` и совпадающие Slurm-логи `*.out`), **исключая** объёмные поля, `polyMesh`, `processor*` и `.stl`.

```bash
# Пример для одного задания:
bash cluster/pack_article_validation.sh grid_a30_9301 run/article_grid_lt/9301_a30

# Пример для нескольких заданий сразу:
bash cluster/pack_article_validation.sh wave1 \
  run/fixed_urans/9300 \
  run/article_grid_lt/9301_a30 \
  run/article_urans/9302

# Если поверхностные .vtp делают архив слишком большим, их можно исключить:
PACK_INCLUDE_VTP=0 bash cluster/pack_article_validation.sh wave1_novtp run/article_urans/9302
```

Формат готовых вложений в папке `transfer_<TAG>/`:
- если внутренний `<TAG>_data.tar.gz` ≤ 32 МБ — создаётся **один внешний архив** `<TAG>_mail.zip`, содержащий `<TAG>_data.tar.gz` и `SHA256SUMS.txt`;
- если > 32 МБ — создаются **пронумерованные внешние архивы** `<TAG>_mail_part001_of_NNN.zip`, в каждом лежит только своя часть `.partXXX` и собственный файл `SHA256SUMS_<TAG>_partXXX.txt` (отдельный файл контрольных сумм отправлять не нужно).

На рабочем компьютере внешний `.zip` **не распаковывать** — отправлять по почте как готовое вложение. На домашнем ноутбуке распаковать `.zip`, проверить SHA-256 и при необходимости склеить части (`cat *_data.tar.gz.part* > data.tar.gz`).

---

## Новые файлы

- `coupled/validation_flags.py` — патч-модуль `cs.py` (`--relax`, `--non-ortho`, `--tight-linear`, `--mz-tol`, `--mz-rel-tol`, `--write-yplus`, `--write-checkmesh`).
- `coupled/article_validation.py` — драйверы `grid-lt`, `collect-grid-lt`, `urans-prepare`, `urans-check-mesh`, `urans-activate`, `urans-audit`, `check-intersections`.
- `cluster/article_grid_lt_study.slurm`, `cluster/submit_article_grid_lt.sh`.
- `cluster/article_urans_angles.slurm`.
- `cluster/submit_fixed_shape_m15.sh`.
- `cluster/nos6_wall_refine_m15.slurm`.
- `cluster/nos6_collapse_boundary.slurm`.
- `cluster/pack_article_validation.sh`.
- `cluster/submit_validation_chain.sh` — последовательная цепочка `afterany` (≤ 3 узла × 72 ядра) с автоархивацией.
- `cluster/run_all_validation.slurm` — запуск всех 7 этапов (52 задачи) **одной командой `sbatch`** (`--array=0-51%3`, `-N 1 -n 72`, автосборка и автоархивы ≤ 32 МБ).
- `tests/test_article_validation.py`.
