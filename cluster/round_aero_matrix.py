"""Self-contained aerodynamic matrix definitions for the 6 m² impermeable round parachute.

Covers all P0/P1 data gaps identified in 01_audit_and_aero_gaps.md without mutating
existing scripts in перенос/nos6-openfoam:
  - wave1b : 6 trim-bracket points at 45 & 50 deg (neutral, front6 2%, rear6 2%) on m1.5 + --robust
  - wave2a : 10 intermediate-angle points at 10 & 20 deg (filling the 0..30 deg gap) on m1.25
  - wave2b : 10 lateral-sector points (left6 = lines 5..10, phi ~ +97.5 deg) at 0,15,30,35,40 deg
  - wave3a : 6 verification/sensitivity points at 30 & 40 deg (inlet turbulence, V=15 m/s)
  - wave3b : 4 collapse-boundary points at 52 & 55 deg with --self-contact=0.0001 --attitude=inner
  - wave3c : 2 unsteady URANS breathing checks at 0 & 15 deg (pimpleFoam 2.0 s, ~18 TsAGI periods)

Usage:
  python round_aero_matrix.py --list [--wave wave2a]
  python round_aero_matrix.py --wave wave2a --task 0 --repo /path/to/repo --dry-run
  python round_aero_matrix.py --wave wave2a --task 0 --repo /path/to/repo --run-root run/round_aero/JOBID
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

# Verified line quadrants from cluster/sector_pilot.py (+7.5 deg offset from line 1 at 0 deg)
GROUPS: dict[str, tuple[int, ...]] = {
    "neutral": (),
    "front6": (23, 24, 1, 2, 3, 4),    # mean azimuth +7.5 deg
    "left6": (5, 6, 7, 8, 9, 10),      # mean azimuth +97.5 deg
    "rear6": (11, 12, 13, 14, 15, 16), # mean azimuth +187.5 deg
    "right6": (17, 18, 19, 20, 21, 22),# mean azimuth +277.5 deg
}


@dataclass(frozen=True)
class AeroCase:
    wave: str
    task_id: int
    case_id: str
    priority: str
    gap_id: str
    angle_deg: float
    group: str
    take_up_pct: float
    mesh_factor: float
    speed_ms: float
    passes: int
    iters: int
    robust: bool = False
    self_contact_gap: float | None = None
    contact_iters: int = 8000
    turbulence_intensity: float | None = None
    turbulence_length_m: float | None = None
    urans_s: float | None = None
    use_mesh_gate: bool = False
    note: str = ""

    def line_ids(self) -> tuple[int, ...]:
        return GROUPS[self.group]

    def build_argv(self, python_exe: str, repo_root: Path, *, enable_mesh_gate: bool = True) -> list[str]:
        cs_py = repo_root / "coupled" / "cs.py"
        ids = self.line_ids()
        patches = ["nos6", "cords"]
        if ids and self.take_up_pct > 0.0:
            patches.append("sector_pull")
        elif self.wave in ("wave1b", "wave2a", "wave2b", "wave3b"):
            # Include sector_pull even for neutral so full 3D force/moment vectors and tensions are recorded
            patches.append("sector_pull")
        if self.use_mesh_gate and enable_mesh_gate:
            patches.append("sector_recovery_mesh")

        argv = [
            python_exe, "-B", "-u", str(cs_py),
            "nos6_held", "0", "0", str(self.iters), str(self.passes),
            "--patch=" + ",".join(patches),
            "--cord-mm=3.2",
            f"--угол={self.angle_deg:g}",
            "--полотнищ=96",
            "--шаг=4",
            "--сдвиг=0.02",
            f"--V={self.speed_ms:g}",
            "--nu=1.46e-5",
            f"--mesh={self.mesh_factor:g}",
        ]
        if "sector_pull" in patches:
            if ids and self.take_up_pct > 0.0:
                argv.append("--line-ids=" + ",".join(map(str, ids)))
                argv.append(f"--take-up={self.take_up_pct / 100.0:g}")
            else:
                argv.append("--line-ids=")
                argv.append("--take-up=0")
        if self.robust and self.urans_s is None:
            argv.append("--robust")
        if self.self_contact_gap is not None:
            argv.extend([
                f"--self-contact={self.self_contact_gap:g}",
                "--attitude=inner",
                f"--contact-iterations={self.contact_iters}",
            ])
        if self.turbulence_intensity is not None:
            argv.append(f"--turbulence-intensity={self.turbulence_intensity:g}")
        if self.turbulence_length_m is not None:
            argv.append(f"--turbulence-length={self.turbulence_length_m:g}")
        if self.urans_s is not None:
            argv.append(f"--urans={self.urans_s:g}")
        return argv


def build_all_cases() -> dict[str, list[AeroCase]]:
    waves: dict[str, list[AeroCase]] = {}

    # Wave 1B (P0, Gap G1): 6 trim-bracket points at 45 & 50 deg on m1.5 + --robust
    w1b = []
    idx = 0
    for ang in (45.0, 50.0):
        for grp, pct in (("neutral", 0.0), ("front6", 2.0), ("rear6", 2.0)):
            cid = f"w1b_a{int(ang):02d}_{grp}_{int(round(pct*100)):03d}"
            w1b.append(AeroCase(
                wave="wave1b", task_id=idx, case_id=cid, priority="P0", gap_id="G1",
                angle_deg=ang, group=grp, take_up_pct=pct, mesh_factor=1.5, speed_ms=30.0,
                passes=16, iters=2000, robust=True,
                self_contact_gap=(0.0001 if ang >= 50.0 and grp == "front6" else None),
                use_mesh_gate=True,
                note="Trim bracket around alpha_b (45-50 deg); --robust adds nNonOrthogonalCorrectors=1",
            ))
            idx += 1
    waves["wave1b"] = w1b

    # Wave 2A (P0, Gap G3): 10 intermediate-angle points (10 & 20 deg) filling (0, 30) gap
    w2a = []
    idx = 0
    for ang in (10.0, 20.0):
        for grp, pct in (("neutral", 0.0), ("front6", 2.0), ("front6", 4.0), ("rear6", 2.0), ("rear6", 4.0)):
            cid = f"w2a_a{int(ang):02d}_{grp}_{int(round(pct*100)):03d}"
            w2a.append(AeroCase(
                wave="wave2a", task_id=idx, case_id=cid, priority="P0", gap_id="G3",
                angle_deg=ang, group=grp, take_up_pct=pct, mesh_factor=1.25, speed_ms=30.0,
                passes=12, iters=2000, robust=False, use_mesh_gate=True,
                note="Fill missing 0..30 deg longitudinal control derivative range (same m1.25 as 9138)",
            ))
            idx += 1
    waves["wave2a"] = w2a

    # Wave 2B (P0, Gap G4): 10 lateral-sector points (left6, lines 5..10, phi~+97.5 deg)
    w2b = []
    idx = 0
    for ang in (0.0, 15.0, 30.0, 35.0, 40.0):
        for pct in (2.0, 4.0):
            cid = f"w2b_a{int(ang):02d}_left6_{int(round(pct*100)):03d}"
            w2b.append(AeroCase(
                wave="wave2b", task_id=idx, case_id=cid, priority="P0", gap_id="G4",
                angle_deg=ang, group="left6", take_up_pct=pct, mesh_factor=1.25, speed_ms=30.0,
                passes=12, iters=2000, robust=False, use_mesh_gate=True,
                note="3D lateral control (Cz, mx, my spin moment); a=0 verifies 90-deg rotational symmetry",
            ))
            idx += 1
    waves["wave2b"] = w2b

    # Wave 2 combined (0..19) for single Slurm array submission
    w2 = []
    for i, c in enumerate(w2a + w2b):
        d = asdict(c)
        d["wave"] = "wave2"
        d["task_id"] = i
        w2.append(AeroCase(**d))
    waves["wave2"] = w2

    # Wave 3A (P1, Gaps G5 & G6): turbulence ratio nu_t/nu ~ 100 and V=15 m/s deformation check
    w3a = [
        AeroCase("wave3a", 0, "w3a_a30_turb_i025_lt003", "P1", "G5", 30.0, "neutral", 0.0, 1.25, 30.0, 12, 2000,
                 turbulence_intensity=0.0025, turbulence_length_m=0.03, use_mesh_gate=True,
                 note="Wind-tunnel turbulence level: nu_t/nu = 103.4 vs 17092 baseline"),
        AeroCase("wave3a", 1, "w3a_a40_turb_i025_lt003", "P1", "G5", 40.0, "neutral", 0.0, 1.25, 30.0, 12, 2000,
                 turbulence_intensity=0.0025, turbulence_length_m=0.03, use_mesh_gate=True,
                 note="Wind-tunnel turbulence level: nu_t/nu = 103.4 vs 17092 baseline"),
        AeroCase("wave3a", 2, "w3a_a30_turb_i100_lt00073", "P1", "G5", 30.0, "neutral", 0.0, 1.25, 30.0, 12, 2000,
                 turbulence_intensity=0.01, turbulence_length_m=0.0073, use_mesh_gate=True,
                 note="Same I=1%, reduced L_t=7.3 mm: nu_t/nu = 100.6"),
        AeroCase("wave3a", 3, "w3a_a40_turb_i100_lt00073", "P1", "G5", 40.0, "neutral", 0.0, 1.25, 30.0, 12, 2000,
                 turbulence_intensity=0.01, turbulence_length_m=0.0073, use_mesh_gate=True,
                 note="Same I=1%, reduced L_t=7.3 mm: nu_t/nu = 100.6"),
        AeroCase("wave3a", 4, "w3a_a30_v15_neutral", "P1", "G6", 30.0, "neutral", 0.0, 1.25, 15.0, 12, 2000,
                 use_mesh_gate=True, note="V=15 m/s (q/4, Re=2.84e6, equiv. payload ~60 kg)"),
        AeroCase("wave3a", 5, "w3a_a40_v15_neutral", "P1", "G6", 40.0, "neutral", 0.0, 1.25, 15.0, 12, 2000,
                 use_mesh_gate=True, note="V=15 m/s (q/4, Re=2.84e6, equiv. payload ~60 kg)"),
    ]
    waves["wave3a"] = w3a

    # Wave 3B (P1, Gap G7): collapse boundary 52 & 55 deg with self-contact enabled
    w3b = [
        AeroCase("wave3b", 0, "w3b_a52_neutral_sc", "P1", "G7", 52.0, "neutral", 0.0, 1.5, 30.0, 14, 2000,
                 robust=True, self_contact_gap=0.0001, use_mesh_gate=True,
                 note="Collapse boundary check (Nosarev fig. 34: ~51-52 deg) with self-contact"),
        AeroCase("wave3b", 1, "w3b_a52_rear6_200_sc", "P1", "G7", 52.0, "rear6", 2.0, 1.5, 30.0, 14, 2000,
                 robust=True, self_contact_gap=0.0001, use_mesh_gate=True,
                 note="Does rear6 2% improve margin near collapse?"),
        AeroCase("wave3b", 2, "w3b_a55_neutral_sc", "P1", "G7", 55.0, "neutral", 0.0, 1.5, 30.0, 14, 2000,
                 robust=True, self_contact_gap=0.0001, use_mesh_gate=True,
                 note="Post-52 deg neutral collapse check with self-contact"),
        AeroCase("wave3b", 3, "w3b_a55_rear6_200_sc", "P1", "G7", 55.0, "rear6", 2.0, 1.5, 30.0, 14, 2000,
                 robust=True, self_contact_gap=0.0001, use_mesh_gate=True,
                 note="Post-52 deg rear6 2% collapse check with self-contact"),
    ]
    waves["wave3b"] = w3b

    w3 = []
    for i, c in enumerate(w3a + w3b):
        d = asdict(c)
        d["wave"] = "wave3"
        d["task_id"] = i
        w3.append(AeroCase(**d))
    waves["wave3"] = w3

    # Wave 3C (P1, Gap G8): URANS low-alpha breathing check (0 & 15 deg, 2 s ~ 18 periods of T=0.11 s)
    waves["wave3c"] = [
        AeroCase("wave3c", 0, "w3c_a00_urans_2s", "P1", "G8", 0.0, "neutral", 0.0, 1.0, 30.0, 6, 2000,
                 urans_s=2.0, use_mesh_gate=False,
                 note="URANS breathing check at alpha=0 (Nosarev Sh=VT/D0~1.17-1.22, T~0.11 s)"),
        AeroCase("wave3c", 1, "w3c_a15_urans_2s", "P1", "G8", 15.0, "neutral", 0.0, 1.0, 30.0, 6, 2000,
                 urans_s=2.0, use_mesh_gate=False,
                 note="URANS breathing check at alpha=15 (near Nosarev Cx maximum)"),
    ]
    return waves


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print cases in JSON or table form")
    parser.add_argument("--json", action="store_true", help="Emit JSON manifest")
    parser.add_argument("--wave", choices=sorted(build_all_cases().keys()))
    parser.add_argument("--task", type=int, help="Zero-based task index within --wave")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Cluster repo root containing coupled/cs.py")
    parser.add_argument("--run-root", type=Path, help="Output root directory for executing a task")
    parser.add_argument("--python", default=sys.executable, help="Python executable for cs.py")
    parser.add_argument("--dry-run", action="store_true", help="Print command without executing")
    args = parser.parse_args(argv)

    waves = build_all_cases()
    if args.list:
        selected = [args.wave] if args.wave else ["wave1b", "wave2a", "wave2b", "wave3a", "wave3b", "wave3c"]
        items = [c for w in selected for c in waves[w]]
        if args.json:
            print(json.dumps([asdict(c) for c in items], ensure_ascii=False, indent=2))
        else:
            print(f"{'wave':<7} {'id':>2} {'pri':<3} {'gap':<3} {'case_id':<28} {'a°':>4} {'group':<8} {'u%':>4} {'mesh':>4} {'V':>4} {'p':>2}  flags")
            for c in items:
                fl = []
                if c.robust: fl.append("robust")
                if c.self_contact_gap: fl.append(f"sc={c.self_contact_gap}")
                if c.turbulence_length_m: fl.append(f"I={c.turbulence_intensity},Lt={c.turbulence_length_m}")
                if c.urans_s: fl.append(f"urans={c.urans_s}s")
                if c.use_mesh_gate: fl.append("gate")
                print(f"{c.wave:<7} {c.task_id:>2} {c.priority:<3} {c.gap_id:<3} {c.case_id:<28} {c.angle_deg:4.0f} {c.group:<8} {c.take_up_pct:4.1f} {c.mesh_factor:4.2f} {c.speed_ms:4.0f} {c.passes:2d}  {','.join(fl)}")
            print(f"Total unique cases: {len(items)}")
        return 0

    if args.wave is None or args.task is None:
        parser.error("Specify --list or both --wave and --task")
    cases = waves[args.wave]
    if not 0 <= args.task < len(cases):
        parser.error(f"Task {args.task} out of range 0..{len(cases)-1} for {args.wave}")

    case = cases[args.task]
    repo = args.repo.resolve()
    has_gate = (repo / "coupled" / "sector_recovery_mesh.py").is_file() and (repo / "cluster" / "sector_recover.py").is_file()
    cmd = case.build_argv(args.python, repo, enable_mesh_gate=has_gate)

    if args.dry_run:
        print(json.dumps({"case": asdict(case), "mesh_gate_available": has_gate, "argv": cmd}, ensure_ascii=False, indent=2))
        return 0

    if args.run_root is None:
        parser.error("Specify --run-root when executing")
    work = (args.run_root / case.case_id).resolve()
    (work / "pics").mkdir(parents=True, exist_ok=True)
    (work / "case_manifest.json").write_text(
        json.dumps({"case": asdict(case), "mesh_gate_available": has_gate, "argv": cmd}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    if case.use_mesh_gate and has_gate:
        env["NOS6_RECOVERY_PYTHON"] = args.python
        env["NOS6_RECOVERY_DRIVER"] = str(repo / "cluster" / "sector_recover.py")
    with (work / "driver.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
