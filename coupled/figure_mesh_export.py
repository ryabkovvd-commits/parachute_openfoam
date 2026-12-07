"""Export an existing volume mesh; inspect a private copy, never run CFD.

Standard library only. Keep native OpenFOAM polyhedra, including baffles.
No remeshing, smoothing, field reconstruction, or solver invocation.
"""
from pathlib import Path, PurePosixPath
from decimal import Decimal, InvalidOperation
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def numeric_time(name):
    try:
        value = Decimal(name)
        return value if value.is_finite() and value >= 0 else None
    except InvalidOperation:
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Run directory containing case/ and fields/')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--reference', type=Path, help='Optional independent private reference JSON')
    parser.add_argument('--time', type=str, default='2000')
    parser.add_argument('--expected-cells', type=int, default=None)
    parser.add_argument('--mail-mib', type=float, default=35,
                        help='Warn if the ONE complete archive exceeds this size; never trim it')
    args = parser.parse_args(argv)
    if sys.version_info < (3, 7):
        raise ValueError('Python 3.7+ required; set NOS6_DIAG_PYTHON to a suitable interpreter')
    source = args.source.resolve(strict=True)
    case = source / 'case'
    output = args.output.resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError('Output and source must not contain one another')
    if output.exists():
        raise FileExistsError('Keep existing exports; choose a NEW output directory')
    if args.mail_mib <= 0:
        raise ValueError('mail-mib must be positive')
    if args.reference:
        reference = json.loads(args.reference.read_text(encoding='utf-8'))
    else:
        # A runtime baseline detects changes during copying, not identity with
        # an independent earlier export. Cross-check that identity after transfer.
        history = json.loads((source / 'out/nos6_held.json').read_text(encoding='utf-8'))
        last_pass = int(history[-1]['pass'])
        if last_pass < 1:
            raise ValueError('Invalid last completed pass')
        shape = 'fields/nos6_held/pass%02d/input_shape.npy' % last_pass
        names = ('case/system/snappyHexMeshDict', shape,
                 'case/postProcessing/forces/0/force.dat',
                 'case/postProcessing/forces/0/moment.dat')
        reference = dict(time=args.time, expected_cells=args.expected_cells,
                         last_completed_pass=last_pass,
                         reference_origin='Runtime baseline; independent identity check pending',
                         sha256={name: sha(source / name) for name in names})
    target_time = Decimal(str(reference['time']))
    if not target_time.is_finite() or target_time < 0:
        raise ValueError('Requested time must be finite and nonnegative')
    verified = {}
    for relative, expected in reference['sha256'].items():
        name = PurePosixPath(relative)
        if name.is_absolute() or '..' in name.parts:
            raise ValueError('Invalid reference path')
        path = source.joinpath(*name.parts)
        if not path.is_file() or source not in path.resolve().parents:
            raise ValueError('Missing/out-of-source reference: ' + relative)
        actual = sha(path)
        if actual != expected:
            raise ValueError('Different source data, export stopped: ' + relative +
                             '\nexpected ' + expected + '\nactual   ' + actual)
        verified[relative] = actual

    # Record all mesh instances up to the requested time: points and topology can
    # live in different time directories. Preserve their original instance names.
    mesh_dirs = [case / 'constant/polyMesh']
    for folder in sorted(case.iterdir()):
        value = numeric_time(folder.name)
        if folder.is_dir() and value is not None and value <= target_time:
            if (folder / 'polyMesh').is_dir():
                mesh_dirs.append(folder / 'polyMesh')
    mesh_dirs = [p for p in mesh_dirs if p.is_dir()]
    if not mesh_dirs:
        raise ValueError('No reconstructed serial polyMesh; no automatic reconstruction will run')
    mesh_files = [f for p in mesh_dirs for f in sorted(p.rglob('*')) if f.is_file()]
    required = ('points', 'faces', 'owner', 'neighbour', 'boundary')
    for name in required:
        if not any((p / name).is_file() or (p / (name + '.gz')).is_file() for p in mesh_dirs):
            raise ValueError('Incomplete serial mesh: missing ' + name)

    for f in mesh_files:
        if case not in f.resolve().parents:
            raise ValueError('Mesh symlink outside source case: ' + str(f))
    check_exe = shutil.which('checkMesh')
    if not check_exe:
        raise ValueError('checkMesh not found; load the OpenFOAM module first')

    output.mkdir(parents=True)
    payload = output / 'payload'
    mesh_case = payload / 'mesh_case'
    provenance = payload / 'provenance'
    provenance.mkdir(parents=True)
    (mesh_case / 'system').mkdir(parents=True)
    (mesh_case / str(reference['time'])).mkdir(exist_ok=True)
    copied = []

    def copy_file(src, dst):
        before = sha(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if sha(dst) != before or sha(src) != before:
            raise ValueError('Source changed during copy: ' + str(src))
        copied.append(dict(source=str(src), path=dst.relative_to(payload).as_posix(),
                           bytes=dst.stat().st_size, sha256=before))

    for f in mesh_files:
        copy_file(f, mesh_case / f.relative_to(case))
    # Configurations are provenance only: no source includes/functions are run.
    for f in sorted((case / 'system').glob('*')):
        if f.is_file():
            copy_file(f, provenance / 'original_system' / f.name)
    for relative in verified:
        f = source / relative
        if not relative.startswith('case/system/'):
            copy_file(f, provenance / 'source_data' / relative)
    for relative in ('constant/cords', 'constant/triSurface/canopy.stl',
                     'log.snappyHexMesh', 'log.split'):
        f = case / relative
        if f.is_file():
            copy_file(f, provenance / 'original_case' / relative)

    # A geometry-only case, safe even if the original controlDict had functions.
    header = ('FoamFile { version 2.0; format ascii; class dictionary; '
              'object %s; }\n')
    (mesh_case / 'system/controlDict').write_text(
        header % 'controlDict' +
        'application checkMesh; startFrom startTime; startTime ' + str(reference['time']) +
        '; stopAt endTime; endTime ' + str(reference['time']) +
        '; deltaT 1; writeControl timeStep; writeInterval 1; purgeWrite 0;\n'
        'writeFormat binary; writePrecision 12; writeCompression off;\n'
        'timeFormat general; timePrecision 12; runTimeModifiable false; functions {}\n',
        encoding='ascii')
    (mesh_case / 'system/fvSchemes').write_text(
        header % 'fvSchemes' +
        'ddtSchemes { default steadyState; }\n'
        'gradSchemes { default Gauss linear; }\n'
        'divSchemes { default none; }\n'
        'laplacianSchemes { default Gauss linear corrected; }\n'
        'interpolationSchemes { default linear; }\n'
        'snGradSchemes { default corrected; }\n'
        'fluxRequired { default no; }\n', encoding='ascii')
    (mesh_case / 'system/fvSolution').write_text(
        header % 'fvSolution' + 'solvers {}\n', encoding='ascii')
    (mesh_case / 'mesh.foam').touch()
    env = os.environ.copy()
    env['FOAM_FILEHANDLER'] = 'uncollated'
    command = [check_exe, '-case', str(mesh_case), '-time', str(reference['time']),
               '-allGeometry', '-allTopology']
    log_path = provenance / 'log.checkMesh'
    with log_path.open('wb') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    text = log_path.read_text(encoding='utf-8', errors='replace')
    counts = re.findall(r'^\s*cells:\s*(\d+)\s*$', text, re.M)
    cells = int(counts[-1]) if counts else None
    quality_ok = result.returncode == 0 and bool(re.search(r'^Mesh OK\.\s*$', text, re.M))
    expected_cells = reference.get('expected_cells')
    same_count = (cells == expected_cells) if expected_cells is not None else None

    # Inspectors may create files in the private copy; keep original geometry and
    # all diagnostics. Verify original sources still have the copied bytes.
    for row in copied:
        if sha(Path(row['source'])) != row['sha256']:
            raise ValueError('Source changed during inspection: ' + row['source'])
        if sha(payload / row['path']) != row['sha256']:
            raise ValueError('Copied source was altered: ' + row['path'])
    manifest = dict(
        created_utc=datetime.now(timezone.utc).isoformat(), source_run=str(source),
        source_case=str(case), reference=reference, verified_reference_sha256=verified,
        mesh_instances=[p.relative_to(case).as_posix() for p in mesh_dirs],
        solver_run=False, remeshing=False, geometry_smoothing=False,
        source_files_unchanged=True, native_polyhedra_preserved=True,
        check_mesh_command=command, check_mesh_exit=result.returncode,
        check_mesh_quality_ok=quality_ok, observed_cells=cells,
        expected_cell_count_matches=same_count,
        openfoam_version=env.get('WM_PROJECT_VERSION'),
        note='Quality result belongs to this checkMesh version. Cell count and reference hashes '
             'are identity checks, not a certificate of mesh quality.',
        copied_source_files=copied,
        transfer_scope='Complete serial volume mesh instances through requested time, '
                       'input shape, original system dictionaries and available mesh logs. '
                       'No volume flow fields: they are unnecessary for geometric sections.')
    write_json(payload / 'manifest.json', manifest)
    inventory = {p.relative_to(payload).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
                 for p in sorted(payload.rglob('*')) if p.is_file()}
    write_json(payload / 'checksums.json', inventory)
    archive = output / 'article_all.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9, allowZip64=True) as z:
        for p in sorted(payload.rglob('*')):
            if p.is_file() or p.is_dir():
                z.write(p, p.relative_to(payload).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('ZIP integrity check failed')
    size = archive.stat().st_size
    oversized = size > args.mail_mib * 1024 * 1024
    receipt = dict(archive=str(archive), bytes=size, mib=size / 1024 ** 2,
                   sha256=sha(archive), mail_limit_mib=args.mail_mib,
                   exceeds_mail_target=oversized, all_selected_data_in_one_archive=True,
                   check_mesh_quality_ok=quality_ok, expected_cell_count_matches=same_count)
    write_json(output / 'receipt.json', receipt)
    print('ONE COMPLETE ARCHIVE:', archive, flush=True)
    print('SIZE: %.2f MiB (%d bytes)' % (receipt['mib'], size), flush=True)
    print('CELLS:', cells, 'EXPECTED:', expected_cells if expected_cells is not None else 'not supplied', flush=True)
    print('CHECKMESH:', 'Mesh OK' if quality_ok else 'INSPECT provenance/log.checkMesh', flush=True)
    if oversized:
        print('MAIL TARGET EXCEEDED: keep the complete archive; arrange another transfer method.', flush=True)
    # Diagnostic failures remain available in the complete archive, not discarded.
    return 2 if same_count is False or not quality_ok else 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        print('EXPORT STOPPED:', error, file=sys.stderr, flush=True)
        raise SystemExit(1)
