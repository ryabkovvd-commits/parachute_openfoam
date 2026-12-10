# Продолжение прерванного сопряжённого расчёта (`resume_coupled_case`)

Скрипт `cluster/resume_coupled_case.slurm` (диспетчер `cluster/resume_coupled_case.py`) предназначен для безопасного продолжения незавершённого сопряжённого расчёта `nos6_held` в той же расчётной папке — в первую очередь для `run/validation_all/9296/06_refine_45_50/a49`, который при 400 мин/проход не укладывается в 48-часовой лимит одного узла.

## Как устроен перезапуск

- Автоматически читает `out/nos6_held_config.json` и `out/nos6_held.json` и восстанавливает **точные флаги** запуска `cs.py` (совпадающие с проверкой `run_guard.begin_run`), включая число итераций на проход (`3000`) и все параметры сетки/решателя (`--mesh`, `--relax`, `--non-ortho`, `--turbulence-length`, `--mz-tol`, `--mz-rel-tol` и др.).
- Перед стартом OpenFOAM сверяет SHA-256 файлов в замороженной папке `code/` с `source_sha256` из конфигурации.
- Если в истории уже накоплено `>= TARGET_PASSES` проходов, повторно решатель не запускается (`status: already_complete`), но выполняются постпроверки и упаковка архива.
- Выделяет **1 узел × 72 ядра** (`-N 1 -n 72`, без `#SBATCH --mem=`) и лимит времени **4 суток** (`-t 4-00:00:00`; раздел `compute1` имеет `MaxTime=UNLIMITED`).
- Перехватывает `SIGTERM` (`#SBATCH --signal=B:TERM@300` за 5 минут до лимита), останавливает группу процессов решателя, записывает `resume_status.json` (`status: timeout_sigterm`, `rc: 143`) и всё равно собирает почтовый архив.
- По завершении запускает `check_surface_pairs.py`, `article_validation.py check-intersections`, `nos6_results.py` и собирает готовый к пересылке по почте внешний `.zip` (≤ 32 МБ с внутренним `.tar.gz` и `SHA256SUMS.txt`, либо пронумерованные части по 31 МБ с уникальными `SHA256SUMS_*`) в папке `transfer_resume_<...>/`.

## Запуск на кластере одной командой

После скачивания обновлённого архива с GitHub на рабочий компьютер и ручного переноса/распаковки на кластер (как поверх `~/parachute_openfoam-round-aero-20261209`, так и в отдельную папку рядом — скрипт сам найдёт `run/validation_all/9296/06_refine_45_50/a49`, `chmod +x` не требуется):

```bash
# Пока 9296_47 ещё идёт — поставить продолжение ровно вслед за ним (1 узел; с 9393%2 суммарно ≤ 3 узла):
sbatch --dependency=afterany:9296_47 cluster/resume_coupled_case.slurm
```

Если `9296_47` уже завершился и исчез из `squeue` — запускайте без `--dependency`:

```bash
sbatch cluster/resume_coupled_case.slurm
```

При необходимости продолжить другой случай (например, `a50` до 12 проходов):

```bash
sbatch cluster/resume_coupled_case.slurm run/validation_all/9296/06_refine_45_50/a50 12
```

Дополнительные режимы (только при необходимости диагностики):

```bash
# Проверка плана без запуска OpenFOAM:
/home/016/apps/dashboard/anaconda3/bin/python -B cluster/resume_coupled_case.py --dry-run

# Ручная доупаковка уже готовых данных:
/home/016/apps/dashboard/anaconda3/bin/python -B cluster/resume_coupled_case.py \
  --pack-only --case run/validation_all/9296/06_refine_45_50/a49 --tag a49_manual
```

После завершения заберите внешний `.zip` из `transfer_resume_.../` и отправляйте его по почте **не распаковывая на рабочем компьютере**.
