"""Check recovery meshes before CFD and retain the actual input even on solver failure."""

before = 'cp constant/polyMesh/boundary boundary.recovery.before || exit 21\n'
audit = (
    'recovery_check_ret=0\n'
    'checkMesh -allTopology -allGeometry > log.checkMesh.recovery 2>&1 || recovery_check_ret=$?\n'
    '"$NOS6_RECOVERY_PYTHON" "$NOS6_RECOVERY_DRIVER" --check-mesh "$KEEP_ROOT" '
    '--mesh-exit-code "$recovery_check_ret" || exit 21'
)
if "--mesh-from" in FLAG:
    baseline = 'checkMesh > log.checkMesh.fixed 2>&1 || exit 12'
    sub(baseline, before + audit)
    sub("log.checkMesh.fixed | head -1", "log.checkMesh.recovery | head -1")
else:
    split = 'splitMeshRegions -largestOnly -overwrite > log.split 2>&1        || exit 15'
    sub(split, before + split + '\n' + audit)

sub('\n    how, iters = "snappy", ITERS\n',
    '\n    recovery_input = FIELDS / NAME / f"pass{step:02d}"\n'
    '    recovery_input.mkdir(parents=True, exist_ok=True)\n'
    '    np.save(recovery_input / "input_shape.npy", mesh.position)\n'
    '    how, iters = "snappy", ITERS\n')
MODE.append("Recovery mesh precheck: connected region, positive cell volumes and equal patch counts")
