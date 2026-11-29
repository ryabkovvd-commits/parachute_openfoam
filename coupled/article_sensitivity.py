"""Seven exploratory coupled controls; moment/CFD convergence must be reviewed separately."""
from pathlib import Path
import argparse,contextlib,hashlib,json,runpy,sys
from dataclasses import replace

PROFILES=[('baseline',12,.02,1),('radial6',6,.02,1),('radial24',24,.02,1),
          ('shear01',12,.01,1),('shear04',12,.04,1),('cordEA10',12,.02,10),('cordEA100',12,.02,100)]

@contextlib.contextmanager
def cord_stiffness(factor):
    from parafoil.inflation.materials import Webbing
    original=Webbing.__dict__['suspension_cord']
    def scaled(cls,*args,**kwargs):
        material=original.__get__(None,cls)(*args,**kwargs)
        return replace(material,stiffness=material.stiffness*factor)
    Webbing.suspension_cord=classmethod(scaled)
    try:yield
    finally:Webbing.suspension_cord=original

def configuration(index,iters,angle=30,mesh_factor=1.5):
    if not 0<=index<len(PROFILES) or iters<2000 or angle not in [30,45] or mesh_factor<1.5:
        raise ValueError('Expected profile 0..6, explicitly chosen CFD budget >=2000, angle 30/45 and mesh >=1.5')
    name,rings,shear,ea=PROFILES[index]
    args=['nos6_held','0','0',str(iters),'12','--patch=nos6,cords','--cord-mm=3.2','--cord-cd=1.2',
        f'--угол={angle}','--полотнищ=96',f'--колец={rings}','--шаг=4',f'--сдвиг={shear}',
        '--attitude=legacy','--shape-tol=0.03','--cx-tol=0.003','--all-passes',f'--mesh={mesh_factor}',
        '--V=30','--nu=1.46e-5','--turbulence-length=1.24']
    return dict(profile=name,index=index,rings=rings,gores=96,cords=24,cord_EA_factor=ea,shear=shear,
        angle=angle,mesh_factor=mesh_factor,CFD_iterations=iters,outer_passes=12,argv=args,
        scope='Exploratory sensitivity at one angle. 96 radial reinforcing directions and 24 cords fixed; radial resolution only. '
            'Fixed diagonal factor does not ensure a fixed effective continuum shear modulus across cell aspect ratios; radial variants are model-discretization sensitivity, not pure grid convergence. '
            'Cord EA factors are finite-stiffness controls, not an exact inextensibility constraint. '
            'Original stopping rules do not certify moment convergence; a completed run is not automatically an accepted result.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index',type=int);parser.add_argument('--cfd-iters',type=int,required=True)
    parser.add_argument('--angle',type=int,default=30);parser.add_argument('--mesh',type=float,default=1.5)
    parser.add_argument('--plan-only',action='store_true');a=parser.parse_args()
    config=configuration(a.index,a.cfd_iters,a.angle,a.mesh)
    if a.plan_only:print(json.dumps(config,ensure_ascii=False,indent=2));return
    target=Path('article_sensitivity.json')
    if target.exists() or Path('out/nos6_held.json').exists():raise FileExistsError('Use a new isolated case directory')
    target.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    code=Path(__file__).resolve().parent
    sys.path.insert(0,str(code));old=sys.argv[:]
    try:
        sys.argv=[str(code/'cs.py'),*config['argv']]
        with cord_stiffness(config['cord_EA_factor']):runpy.run_path(str(code/'cs.py'),run_name='__main__')
        rows=json.loads(Path('out/nos6_held.json').read_text(encoding='utf-8'))
        last=rows[-3:];moments=[float(r['mz']) for r in last]
        review=dict(core_reported_settled=rows[-1].get('settled'),completed_passes=len(rows),
            last_three_mz_range=max(moments)-min(moments),moment_convergence_certified_by_driver=False,
            scope='Review moment and CFD histories independently; the original force/shape stopping criteria do not certify the moment.')
        Path('article_sensitivity_review.json').write_text(json.dumps(review,indent=2)+'\n',encoding='utf-8')
    finally:sys.argv=old

if __name__=='__main__':main()
