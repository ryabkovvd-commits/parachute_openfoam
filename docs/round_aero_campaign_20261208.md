# План расчётов для кластера (закрытие пробелов аэродинамики для 6DOF-модели)

**Дата:** 8 декабря 2026 г.  
**Статус:** скрипты подготовлены и проверены локально; **перенос и запуск на кластере НЕ выполнялись**.  
**Готовый пакет для отправки по почте:** `перенос/round_aero_campaign_20261208.zip` (один внешний ZIP с внутренним `.tar.gz` и `SHA256SUMS.txt` — на рабочем ПК **не распаковывать**!).

> **Важно:** ни один из существующих файлов репозитория на кластере (`coupled/cs.py`, `coupled/fixed_urans.py`, `cluster/sector_trim.py`, `cluster/sector_recover.py`) не изменяется — добавляются только новые самостоятельные файлы в `cluster/`.

---

## 1. Состав кампании (3 волны, 42 расчётные задачи)

| Волна | Slurm-скрипт | Задачи (индексы) | Приоритет / пробел | Сетка | Ядер / задачу | Что даёт для 6DOF-модели |
|---|---|---:|:---:|---|---:|---|
| **1A** | `cluster/wave1_urans_nonorth.slurm` | **4** (`0–3`) | **P0** / `G2` | `9121` (982 тыс.) | 36 | URANS `pimpleFoam` 2 с на α = 49° (`dt/Co/outer` + **новый `nonOrth=1`**) |
| **1B** | `cluster/wave1_trim_points.slurm` | **6** (`0–5%3`) | **P0** / `G1` | `m1.5` (~1,69 млн) | 36 | Закрытие `45°, 50°` × `{neutral, front6 2%, rear6 2%}` (`--robust` + `mesh_gate`; на `50° front6` — `--self-contact=0.0001`) |
| **2A** | `cluster/wave2_6dof_aero_matrix.slurm` | **10** (`0–9%4`) | **P0** / `G3` | `m1.25` (~981 тыс.) | 36 | Промежуточные углы **`10°, 20°`** × `{neutral, front6 2/4%, rear6 2/4%}` (закрытие пробела `0–30°`) |
| **2B** | `cluster/wave2_6dof_aero_matrix.slurm` | **10** (`10–19%4`) | **P0** / `G4` | `m1.25` (~981 тыс.) | 36 | **Боковой сектор `left6` (`5..10`, φ ≈ +97,5°)** при `0, 15, 30, 35, 40°` × `{2%, 4%}` — реальные $C_z, m_x, m_y$ |
| **3A** | `cluster/wave3_sensitivity_and_collapse.slurm` | **6** (`0–5%2`) | **P1** / `G5, G6` | `m1.25` (~981 тыс.) | 36 | Входная турбулентность $\nu_{t,\text{in}}/\nu \approx 100$ (`30, 40°`, 2 пары `I, L_t`) и низкая скорость **`V = 15 м/с`** (~60 кг) |
| **3B** | `cluster/wave3_sensitivity_and_collapse.slurm` | **4** (`6–9%2`) | **P1** / `G7` | `m1.5` (~1,69 млн) | 36 | Граница складывания **`52°, 55°`** × `{neutral, rear6 2%}` с `--self-contact=0.0001 --attitude=inner --robust` |
| **3C** | `cluster/wave3c_urans_breathing.slurm` | **2** (`0–1`) | **P1** / `G8` | `m1.0` (~506 тыс.) | 36 | URANS `pimpleFoam` 2 с на **`0°, 15°`** (~18 периодов пульсаций Носарева $T \approx 0{,}11\text{ с}$) |

**Ограничение `snappyHexMesh` в Волнах 1B / 3B:** по опыту задания `9218` (`29/36` отказов `mesh_gate_failed` даже на `m1.5`) часть точек при 45–55° может остановиться до старта CFD из-за потери 6–22 граней после `splitMeshRegions -largestOnly`. При наличии `coupled/sector_recovery_mesh.py` и `cluster/sector_recover.py` драйвер `round_aero_matrix.py` автоматически активирует предварительный контроль сетки и сохраняет `input_shape.npy` для последующего резервного построения конформной тетраэдральной сетки (`coupled/meshrepair/gmsh_canopy.py`, успешность **59/64 = 92,2 %** на отказах `9138`/`9218`).

**Зависимости для задач с `--self-contact` (Волна 1B задача `4`, Волна 3B задачи `6–9`):** требуется установленный `scipy` в кластерном Python (`python -c "import numpy, scipy; print(scipy.__version__)"`). Для Волны 1A требуется наличие на кластере `coupled/fixed_urans.py` (из `fixed_urans_cluster_update_20261129.zip`) и завершённого эталона `run/fixed_cfd_continue/9121`.

---

## 2. Инструкция переноса и запуска на кластере

### Шаг 1. Распаковка на кластере (в корне репозитория `nos6-openfoam`)
```bash
unzip -o round_aero_campaign_20261208.zip
sha256sum -c SHA256SUMS.txt
tar -xzf round_aero_campaign_20261208.tar.gz
chmod +x cluster/wave*.slurm cluster/pack_round_aero_results.sh
python3 cluster/round_aero_matrix.py --list
```

### Шаг 2. Проверка зависимостей и запуск по приоритету
```bash
P=${NOS6_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
"$P" -c "import numpy; print('numpy', numpy.__version__)"
"$P" -c "import scipy; print('scipy', scipy.__version__)"  # нужен для self-contact

# Волна 1A (P0): URANS на 49° (включая nonOrth=1)
sbatch cluster/wave1_urans_nonorth.slurm run/fixed_cfd_continue/9121

# Волна 1B (P0): 6 опорных точек балансировки 45° и 50°
sbatch cluster/wave1_trim_points.slurm

# Волна 2A (P0): промежуточные углы 10° и 20° (высокая надёжность сетки!)
sbatch --array=0-9%4 cluster/wave2_6dof_aero_matrix.slurm

# Волна 2B (P0): боковой сектор left6 (3D-управление курсом и кручением)
sbatch --array=10-19%4 cluster/wave2_6dof_aero_matrix.slurm

# Волна 3 (P1): турбулентность, V=15 м/с, граница складывания 52–55°
sbatch --array=0-5%2 cluster/wave3_sensitivity_and_collapse.slurm
sbatch --array=6-9%2 cluster/wave3_sensitivity_and_collapse.slurm

# Волна 3C (P1): URANS автоколебаний 0° и 15°
sbatch cluster/wave3c_urans_breathing.slurm
```

### Шаг 3. Упаковка завершённого расчёта для переноса по почте (лимит ≤ 32 МБ)
```bash
bash cluster/pack_round_aero_results.sh run/round_aero/wave2_<JOBID>
# или для URANS:
bash cluster/pack_round_aero_results.sh run/fixed_urans/<JOBID> urans_<JOBID>
```
Скрипт создаст каталог `transfer_<TAG>/` с одним готовым файлом `round_aero_<TAG>_mail.zip` (если внутренний `.tar.gz` ≤ 32 МБ) либо с пронумерованными `round_aero_<TAG>_mail_part000.zip`, `part001.zip`, … (~31 МБ каждый). **Внутри каждого `.zip` уже лежит его файл контрольной суммы SHA-256.** На рабочем компьютере `.zip` **не распаковывать**, отдельный `SHA256SUMS.txt` по почте не отправлять.

---

## 3. Порядок обновления 6DOF-модели после возврата архивов

1. На домашнем ноутбуке распаковать внешний `.zip`, проверить SHA-256 (и собрать `.part*` при наличии нескольких частей).
2. Добавить извлечённые `nos6_held.json` в `build_audit_dataset.py` (с сохранением метки `mesh_factor` и проверкой `100 %` парности и порога по `m_z`).
3. Заменить в `round_parachute_6dof.py`:
   - линейную интерполяцию `(0°, 30°)` — фактическими данными Волны 2A (`10°, 20°`);
   - гипотезы `lateral_gain = 1.0` и `spin_moment_gain = 0.0` — фактическими $C_z, m_x, m_y$ из Волны 2B (`left6`);
   - экстраполяцию наклонов на `45–50°` и оценку $\alpha_{\text{б}}(u)$ — принятыми точками Волны 1B и средними URANS Волны 1A;
   - предел `alpha_guard_deg = 47°` — уточнённой границей складывания Волны 3B.
