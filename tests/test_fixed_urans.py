"""Input-integrity and adaptive-time statistics tests; fixtures are not CFD results."""
from pathlib import Path
import contextlib,io,json,math,sys,tempfile,unittest

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'coupled'))
import fixed_urans as u

def put(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(value,encoding='utf-8')

class FixedUransTests(unittest.TestCase):
    def reference(self,root,cluster=False):
        ref=root/'reference';case=ref if cluster else ref/'case';time='2000' if cluster else '0'
        for name in ['points','faces','owner','neighbour','boundary']:put(case/'constant/polyMesh'/name,'fixed '+name)
        put(case/'constant/triSurface/canopy.stl','fixed STL')
        put(case/'constant/cords','fixed cord geometry')
        for name in u.FIELDS:put(case/time/name,'saved field '+name)
        put(case/time/'uniform/time','old steady iteration metadata, not physical time')
        put(case/'system/fvSchemes','ddtSchemes { default steadyState; } divSchemes { div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,k) bounded Gauss limitedLinear 1; div(phi,omega) bounded Gauss limitedLinear 1; }')
        put(case/'system/fvOptions','unchanged cord source')
        put(case/'system/controlDict','application simpleFoam; endTime 6000; functions { forces { rhoInf 1.225; } }')
        put(case/'system/fvSolution','SIMPLE { consistent yes; }')
        meta=dict(qS0=3307.5,D0=2.763953195770684,source_time='0')
        if cluster:
            meta.update(solver_pipeline_exit_code=0,complete_finite_log=True,mesh_unchanged=True,STL_unchanged=True,
                source_mesh_sha256=u.meshes(case),source_STL_sha256=u.sha(case/'constant/triSurface/canopy.stl'),
                source_restart_field_sha256={p.name:u.sha(p) for p in (case/time).iterdir() if p.is_file()},
                source_time_folder=time,start_iteration=2000)
        put(ref/('continuation_report.json' if cluster else 'local_reference.json'),json.dumps(meta))
        return ref,case

    def prepare(self,root,cluster=False):
        ref,case=self.reference(root,cluster);out=root/'urans'
        with contextlib.redirect_stdout(io.StringIO()):u.prepare(ref,out,duration=.2,average_start=.1,max_dt=.01,cores=2,smoke=not cluster)
        return ref,case,out

    def outputs(self,out,times=(.05,.1,.17,.2)):
        for name in ['force.dat','moment.dat']:
            put(out/'postProcessing/forces/0'/name,'# test fixture\n'+''.join(' '.join(map(str,[t,t,2*t,3*t,t,2*t,3*t,0,0,0]))+'\n' for t in times))
        put(out/'log.pimpleFoam',''.join('Courant Number mean: 0.01 max: 0.2\nTime = '+str(t)+'\n' for t in times)+'ExecutionTime = 1 s ClockTime = 2 s\nEnd\n')
        for field in ['pMean','UMean']:put(out/str(times[-1])/field,'test field fixture')
        for side in ['master','slave']:put(out/'postProcessing/surfacePressure'/str(times[-1])/(side+'.vtp'),'<DataArray Name="p">1</DataArray><DataArray Name="pMean">1</DataArray>')

    def test_linear_signal_statistics_use_time_not_sample_count(self):
        s=u.weighted_stats([(0,0),(.1,.1),(1,1)],0,1)
        self.assertAlmostEqual(s['mean'],.5);self.assertAlmostEqual(s['std'],math.sqrt(1/12))
        self.assertEqual(s['range'],1)
        s=u.weighted_stats([(0,0),(.1,.1),(1,1)],.2,.8)
        self.assertAlmostEqual(s['mean'],.5);self.assertAlmostEqual(s['std'],.6/math.sqrt(12))

    def test_incomplete_average_and_reversed_times_rejected(self):
        with self.assertRaises(ValueError):u.weighted_stats([(.1,1),(1,2)],0,1)
        with self.assertRaises(ValueError):u.weighted_stats([(0,1),(0,2),(1,3)],0,1)

    def test_cluster_restart_is_reset_without_source_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ref,case=self.reference(root,True);before=u.snapshot(ref);out=root/'urans'
            u.prepare(ref,out,duration=.2,average_start=.1,max_dt=.01,cores=2)
            self.assertEqual(before,u.snapshot(ref))
            self.assertEqual((out/'0/U').read_bytes(),(case/'2000/U').read_bytes())
            self.assertFalse((out/'2000').exists());self.assertFalse((out/'0/uniform').exists())
            self.assertEqual(u.meshes(out),u.meshes(case))
            self.assertIn('startTime 0;',(out/'system/controlDict').read_text())
            self.assertIn('default backward;',(out/'system/fvSchemes').read_text())
            self.assertNotIn('bounded Gauss',(out/'system/fvSchemes').read_text())
            self.assertEqual((out/'system/fvOptions').read_bytes(),(case/'system/fvOptions').read_bytes())
            with self.assertRaises(FileExistsError):u.prepare(ref,out)

    def test_changed_cluster_restart_or_mesh_rejected_before_staging(self):
        for path in ['2000/U','constant/polyMesh/points']:
            with self.subTest(path=path),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);ref,case=self.reference(root,True);put(case/path,'changed')
                with self.assertRaises(ValueError):u.prepare(ref,root/'urans')
                self.assertFalse((root/'urans').exists())

    def test_no_moving_mesh_or_invalid_time_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ref,case=self.reference(root)
            with self.assertRaises(ValueError):u.prepare(ref,root/'urans',average_start=2,smoke=True)
            put(case/'constant/dynamicMeshDict','moving mesh')
            with self.assertRaises(ValueError):u.prepare(ref,root/'urans',smoke=True)

    def test_complete_transient_audit_reports_diagnostics_not_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,_,out=self.prepare(Path(tmp));self.outputs(out)
            with contextlib.redirect_stdout(io.StringIO()):status=u.audit(out,0)
            self.assertEqual(status,0)
            r=json.loads((out/'urans_report.json').read_text())
            self.assertTrue(r['run_checks_passed']);self.assertTrue(all(r['integrity'].values()))
            self.assertEqual(r['steps'],4)
            self.assertAlmostEqual(r['averages']['Cx_canopy']['mean'],3*.15/3307.5)
            self.assertIn('not automatically certified',r['statistics_scope'])

    def test_early_failure_writes_report_but_does_not_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,_,out=self.prepare(Path(tmp));self.outputs(out,(.05,.1))
            with contextlib.redirect_stdout(io.StringIO()):status=u.audit(out,9)
            self.assertEqual(status,9)
            self.assertFalse(json.loads((out/'urans_report.json').read_text())['run_checks_passed'])

    def test_missing_force_step_or_mesh_mutation_rejected(self):
        for defect in ['missing_step','mesh_change']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                _,_,out=self.prepare(Path(tmp));self.outputs(out)
                if defect=='mesh_change':put(out/'constant/polyMesh/points','changed')
                else:
                    p=out/'postProcessing/forces/0/force.dat'
                    put(p,'\n'.join(line for line in p.read_text().splitlines() if not line.startswith('0.17 '))+'\n')
                with contextlib.redirect_stdout(io.StringIO()):status=u.audit(out,0)
                self.assertEqual(status,3)

    def test_missing_mean_pressure_prevents_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,_,out=self.prepare(Path(tmp));self.outputs(out)
            (out/'0.2/pMean').unlink()
            with contextlib.redirect_stdout(io.StringIO()):status=u.audit(out,0)
            self.assertEqual(status,3)

    def test_exact_tenth_time_step_accepts_decimal_roundoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ref,_=self.reference(root)
            with contextlib.redirect_stdout(io.StringIO()):
                r=u.prepare(ref,root/'urans',duration=.0003,average_start=.00015,max_dt=.00003,cores=1,smoke=True)
            self.assertEqual(r['duration'],.0003)

if __name__=='__main__':unittest.main()
