"""Transport integrity, evidence selection, and sensitivity controls; synthetic fixtures only."""
from pathlib import Path
import contextlib,io,json,os,runpy,sys,tempfile,unittest,zipfile

CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE/'coupled'))
import article_data as a
import article_sensitivity as s

def put(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes(data if isinstance(data,bytes) else data.encode('utf-8'))

class TransferTests(unittest.TestCase):
    def fixture(self,root):
        series=root/'8928';work=series/'a45'
        put(work/'out/nos6_held.json',json.dumps([dict(**{'pass':2},settled=False)]))
        put(work/'out/nos6_held.failed',json.dumps(dict(last_completed_pass=2)))
        put(work/'out/кадры/nos6_held_проход01.npy',b'synthetic coordinates')
        put(work/'fields/nos6_held/pass02/input_shape.npy',b'CFD input coordinates')
        put(work/'fields/nos6_held/pass02/postProcessing/surfacePressure/2000/master.vtp',b'accepted snapshot fixture')
        put(work/'fields/nos6_held/pass03/postProcessing/surfacePressure/2000/master.vtp',b'failed next snapshot')
        put(work/'case/constant/polyMesh/points',b'heavy volume mesh must stay')
        put(work/'case/constant/triSurface/canopy.stl',b'large redundant STL must stay')
        put(work/'out/nos6_held.png',b'no rendered images')
        put(work/'out/private.env',b'no unrelated files')
        return series,work

    def collect(self,source,out,**kwargs):
        with contextlib.redirect_stdout(io.StringIO()):return a.collect([source],out,**kwargs)

    def test_only_numeric_evidence_and_completed_pressure_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            series,_=self.fixture(Path(tmp));files,notes,cases=a.choose(series,(45,))
            names='\n'.join(files)
            self.assertIn('кадры/nos6_held_проход01.npy',names)
            self.assertIn('pass02/postProcessing/surfacePressure',names)
            self.assertNotIn('pass03/postProcessing/surfacePressure',names)
            for x in ['polyMesh','canopy.stl','.png','.env']:self.assertNotIn(x,names)
            self.assertTrue(cases[0]['failed_marker']);self.assertFalse(cases[0]['reported_settled'])

    def test_streamed_part_limits_and_exact_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);series,work=self.fixture(root)
            # Incompressible payload tests transport, not a scientific NPZ parser.
            payload=os.urandom(2*1024**2+12000);put(work/'out/transport_fixture.npz',payload)
            original={p.relative_to(series).as_posix():p.read_bytes() for p in series.rglob('*') if p.is_file()}
            result=self.collect(series,root/'mail',part_mib=1)
            self.assertGreaterEqual(len(result['parts']),3)
            self.assertTrue(all(p['bytes']<=1024**2 for p in result['parts']))
            with contextlib.redirect_stdout(io.StringIO()):a.restore(root/'mail/transfer_index.json',root/'restored')
            self.assertEqual((root/'restored/datasets/00_8928/a45/out/transport_fixture.npz').read_bytes(),payload)
            self.assertEqual(original,{p.relative_to(series).as_posix():p.read_bytes() for p in series.rglob('*') if p.is_file()})
            self.assertTrue((root/'restored/RESTORE_VERIFIED.json').exists())

    def test_corrupt_part_rejected_before_destination_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);series,_=self.fixture(root);r=self.collect(series,root/'mail')
            p=root/'mail'/r['parts'][0]['name'];b=p.read_bytes();p.write_bytes(bytes([b[0]^1])+b[1:])
            with self.assertRaises(ValueError):a.restore(root/'mail/transfer_index.json',root/'restored')
            self.assertFalse((root/'restored').exists())

    def test_one_mail_archive_contains_complete_set_and_restores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);series,work=self.fixture(root)
            put(work/'out/transport_fixture.npz',os.urandom(2*1024**2+12000))
            r=self.collect(series,root/'mail',part_mib=1)
            put(root/'mail/mesh_export_00/huge_unused.vtk',b'not for outer archive')
            with contextlib.redirect_stdout(io.StringIO()):target=a.mail_archive(root/'mail')
            with zipfile.ZipFile(target) as z:
                self.assertEqual(z.namelist(),['transfer_index.json']+[p['name'] for p in r['parts']])
                self.assertIsNone(z.testzip());z.extractall(root/'received')
            with contextlib.redirect_stdout(io.StringIO()):a.restore(root/'received/transfer_index.json',root/'restored')
            self.assertTrue((root/'restored/RESTORE_VERIFIED.json').exists())
            with self.assertRaises(FileExistsError):a.mail_archive(root/'mail')

    def test_mail_archive_refuses_corrupt_or_incomplete_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);series,_=self.fixture(root);r=self.collect(series,root/'mail')
            put(root/'mail/INCOMPLETE','not complete')
            with self.assertRaises(ValueError):a.mail_archive(root/'mail')
            (root/'mail/INCOMPLETE').unlink()
            part=root/'mail'/r['parts'][0]['name'];part.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):a.mail_archive(root/'mail')
            self.assertFalse((root/'mail/article_all.zip').exists())

    def test_existing_output_and_source_nested_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);series,_=self.fixture(root)
            with self.assertRaises(ValueError):self.collect(series,series/'mail')
            self.collect(series,root/'mail')
            with self.assertRaises(FileExistsError):self.collect(series,root/'mail')

    def test_missing_data_are_recorded_without_inventing_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);series,_=self.fixture(root);r=self.collect(series,root/'mail')
            self.assertTrue(any('missing' in n for n in r['manifest']['notes']))
            self.assertFalse(r['manifest']['datasets'][0]['cases'][0]['reported_settled'])

    def test_urans_final_surfaces_only_no_volume_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'urans';put(source/'dt_fine/urans_report.json','{}')
            for t in ['1','2']:put(source/f'dt_fine/postProcessing/surfacePressure/{t}/master.vtp',b'fixture')
            put(source/'dt_fine/2/pMean',b'heavy volume field')
            files,_,_=a.choose(source,(45,));names='\n'.join(files)
            self.assertIn('/surfacePressure/2/master.vtp',names)
            self.assertNotIn('/surfacePressure/1/master.vtp',names);self.assertNotIn('/2/pMean',names)

    def test_case_pressure_fallback_is_explicit_and_disabled_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);series,work=self.fixture(root)
            put(work/'case/postProcessing/surfacePressure/2000/slave.vtp',b'current fixture')
            files,_,_=a.choose(series,(45,))
            self.assertNotIn('a45/case/postProcessing/surfacePressure/2000/slave.vtp',files)
            (work/'out/nos6_held.failed').unlink()
            files,notes,_=a.choose(series,(45,))
            # Accepted archived master exists, so this side is not silently borrowed from a different source.
            self.assertNotIn('a45/case/postProcessing/surfacePressure/2000/slave.vtp',files)
            p=work/'fields/nos6_held/pass02/postProcessing/surfacePressure/2000/master.vtp'
            p.unlink();p.parent.rmdir()
            files,notes,_=a.choose(series,(45,))
            self.assertIn('a45/case/postProcessing/surfacePressure/2000/slave.vtp',files)
            self.assertTrue(any('association requires review' in n for n in notes))

    def test_sensitivity_profiles_preserve_cords_and_physical_gores(self):
        for i in range(7):
            c=s.configuration(i,2000);self.assertEqual(c['cords'],24);self.assertEqual(c['gores'],96)
            self.assertNotIn('--urans',str(c['argv']));self.assertNotIn('--fabric',str(c['argv']))
        self.assertEqual([s.configuration(i,2000)['rings'] for i in range(3)],[12,6,24])
        with self.assertRaises(ValueError):s.configuration(0,200)

    def test_cord_EA_changes_only_stiffness_and_is_restored(self):
        from parafoil.inflation.materials import Webbing
        base=Webbing.suspension_cord();band=Webbing.radial_band()
        with s.cord_stiffness(100):
            changed=Webbing.suspension_cord()
            self.assertEqual(changed.stiffness,100*base.stiffness)
            self.assertEqual(changed.linear_density,base.linear_density)
            self.assertEqual(changed.breaking_load,base.breaking_load)
            self.assertEqual(Webbing.radial_band(),band)
        self.assertEqual(Webbing.suspension_cord(),base)

    def test_actual_meshes_keep_24_lines_and_apply_only_selected_EA(self):
        import numpy as np
        from nos6_geometry import closed_circular
        d=float(np.sqrt(24/np.pi));reference=None
        for i in range(7):
            c=s.configuration(i,2000)
            with s.cord_stiffness(c['cord_EA_factor']):
                mesh=closed_circular(d,d,gores=96,rings=c['rings'],line_stride=4,shear_ratio=c['shear'])
            self.assertEqual(len(mesh.line_rods),24)
            np.testing.assert_allclose(mesh.stiffness[mesh.line_rods],111250*c['cord_EA_factor'])
            if i==0:reference=mesh
            if i in [5,6]:
                np.testing.assert_allclose(mesh.mass,reference.mass)
                np.testing.assert_allclose(mesh.rest_length,reference.rest_length)

    def test_all_profiles_pass_actual_cs_flag_validation_and_compile(self):
        class Captured(BaseException):pass
        def trace(frame,event,arg):
            if event=='call' and frame.f_code.co_filename==str(CODE/'coupled/coupled.py'):
                raise Captured
            return trace
        for i in range(7):
            with self.subTest(profile=i):
                original=sys.argv[:];old_trace=sys.gettrace()
                try:
                    sys.argv=[str(CODE/'coupled/cs.py'),*s.configuration(i,2000)['argv']]
                    sys.settrace(trace)
                    with self.assertRaises(Captured):runpy.run_path(str(CODE/'coupled/cs.py'),run_name='__main__')
                finally:sys.settrace(old_trace);sys.argv=original

if __name__=='__main__':unittest.main()
