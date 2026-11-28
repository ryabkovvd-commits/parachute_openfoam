"""Stage and audit a fixed-mesh physical-time CFD control. No structural solve."""
from pathlib import Path
import argparse,csv,hashlib,json,math,re,shutil,sys

FIELDS=('U','p','phi','k','omega','nut')
NUM=r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def meshes(case):
    result={}
    for name in ['points','faces','owner','neighbour','boundary']:
        files=[case/'constant/polyMesh'/(name+s) for s in ['', '.gz'] if (case/'constant/polyMesh'/(name+s)).is_file()]
        if len(files)!=1:raise ValueError('Missing/ambiguous mesh file '+name)
        result[files[0].name]=sha(files[0])
    return result

def snapshot(root):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file()}

def header(name):
    return 'FoamFile { version 2.0; format ascii; class dictionary; object '+name+'; }\n'

def prepare(reference,output,duration=2.,average_start=1.,max_dt=.002,max_co=.5,outer=2,cores=36,smoke=False):
    reference=Path(reference).resolve();output=Path(output).resolve()
    if output==reference or reference in output.parents or output in reference.parents:
        raise ValueError('Output must be separate from the reference')
    if output.exists():raise FileExistsError('Preserve existing results; choose a new output')
    if not all(math.isfinite(v) and v>0 for v in [duration,average_start,max_dt,max_co]) or not 0<average_start<duration or max_dt>(duration/10)*(1+1e-12) or max_co>1:
        raise ValueError('Need 0 < average_start < duration, max_dt <= duration/10, 0 < max_co <= 1')
    if outer not in [2,4] or cores<1:raise ValueError('Expected 2 or 4 outer correctors and positive cores')
    if smoke:
        meta=json.loads((reference/'local_reference.json').read_text(encoding='utf-8'))
        case=reference/'case';time_name=meta['source_time'];kind='local_coarse_functional_smoke'
    else:
        meta=json.loads((reference/'continuation_report.json').read_text(encoding='utf-8'))
        if not (meta['solver_pipeline_exit_code']==0 and meta['complete_finite_log'] and meta['mesh_unchanged'] and meta['STL_unchanged']):
            raise ValueError('Reference must be an intact completed fixed-CFD run; convergence is not required as an initializer')
        case=reference;time_name=meta['source_time_folder'];kind='cluster_frozen_reference'
        if time_name!='2000' or float(meta['start_iteration'])!=2000:
            raise ValueError('Use the recorded common iteration-2000 snapshot')
        if meshes(case)!=meta['source_mesh_sha256'] or sha(case/'constant/triSurface/canopy.stl')!=meta['source_STL_sha256']:
            raise ValueError('Reference geometry differs from its recorded snapshot')
        recorded=meta['source_restart_field_sha256']
        if {p.name:sha(p) for p in (case/time_name).iterdir() if p.is_file()}!=recorded:
            raise ValueError('Original iteration-2000 restart fields have changed')
    if (case/'constant/dynamicMeshDict').exists() or (case/time_name/'polyMesh').exists():
        raise ValueError('This control requires a static mesh in constant/polyMesh')
    source_control=(case/'system/controlDict').read_text(encoding='utf-8')
    densities={float(v) for v in re.findall(r'\brhoInf\s+('+NUM+r')\s*;',source_control)}
    if len(densities)!=1 or not all(math.isfinite(v) and v>0 for v in densities):
        raise ValueError('Expected one unambiguous positive source rhoInf')
    rho=densities.pop()
    before=meshes(case);source_settings={}
    for name in ['system','constant']:
        source_settings.update({name+'/'+p:h for p,h in snapshot(case/name).items()})
    initial={}
    for name in FIELDS:
        files=[case/time_name/(name+s) for s in ['', '.gz'] if (case/time_name/(name+s)).is_file()]
        if len(files)!=1:
            # phi can be calculated from U in a freshly generated local smoke case only.
            if smoke and name=='phi':continue
            raise ValueError('Missing/ambiguous restart field '+name)
        initial[files[0].name]=sha(files[0])
    scheme=(case/'system/fvSchemes').read_text(encoding='utf-8')
    scheme,count=re.subn(r'\bddtSchemes\s*\{\s*default\s+steadyState\s*;\s*\}',
        'ddtSchemes { default backward; }',scheme)
    if count!=1:raise ValueError('Expected exactly one steadyState time scheme')
    scheme,count=re.subn(r'\bbounded\s+Gauss\b','Gauss',scheme)
    if count!=3:raise ValueError('Expected the three existing bounded convection schemes')
    output.mkdir(parents=True)
    for name in ['system','constant']:shutil.copytree(case/name,output/name)
    (output/'0').mkdir()
    for name in initial:shutil.copy2(case/time_name/name,output/'0'/name)
    (output/'system/fvSchemes').write_text(scheme,encoding='utf-8')
    solution=header('fvSolution')+'''
solvers
{
 p { solver GAMG; tolerance 1e-7; relTol 0.01; smoother GaussSeidel; }
 pFinal { $p; relTol 0; }
 "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }
 "(U|k|omega)Final" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; }
}
PIMPLE { momentumPredictor yes; nOuterCorrectors OUTER; nCorrectors 2; nNonOrthogonalCorrectors 0; turbOnFinalIter false; }
relaxationFactors { equations { ".*" 1; } }
'''.replace('OUTER',str(outer))
    (output/'system/fvSolution').write_text(solution,encoding='utf-8')
    (output/'system/decomposeParDict').write_text(header('decomposeParDict')+f'numberOfSubdomains {cores}; method scotch;\n',encoding='utf-8')
    # Reset to physical t=0. Do not copy old uniform/time or fieldAverage state.
    control=header('controlDict')+f'''
application pimpleFoam;
startFrom startTime; startTime 0; stopAt endTime; endTime {duration:.12g};
deltaT {min(max_dt/10,1e-4):.12g}; adjustTimeStep yes; maxCo {max_co:.12g}; maxDeltaT {max_dt:.12g};
writeControl adjustableRunTime; writeInterval {duration/10:.12g}; purgeWrite 0;
writeFormat binary; writePrecision 10; writeCompression off;
timeFormat general; timePrecision 12; runTimeModifiable false;
functions
{{
 forces
 {{
  type forces; libs (forces); writeControl timeStep; writeInterval 1;
  patches ( ".*canopy.*" ); rho rhoInf; rhoInf {rho:.12g}; CofR (0 0 0);
 }}
 average
 {{
  type fieldAverage; libs (fieldFunctionObjects);
  timeStart {average_start:.12g}; executeControl timeStep; executeInterval 1; writeControl writeTime;
  restartOnRestart false; restartOnOutput false;
  fields ( p {{ mean on; prime2Mean off; base time; }} U {{ mean on; prime2Mean off; base time; }} );
 }}
 surfacePressure
 {{
  type surfaces; libs (sampling); writeControl onEnd; surfaceFormat vtk;
  fields (p pMean); interpolate false;
  surfaces {{ master {{ type patch; patches (canopy); }} slave {{ type patch; patches (canopy_slave); }} }}
 }}
}}
'''
    (output/'system/controlDict').write_text(control,encoding='utf-8')
    if meshes(output)!=before:raise ValueError('Copied mesh mismatch')
    record=dict(reference=str(reference),source_case=str(case),source_time_folder=time_name,reference_kind=kind,
        duration=duration,average_start=average_start,max_dt=max_dt,max_co=max_co,outer_correctors=outer,cores=cores,
        qS0=meta['qS0'],D0=meta['D0'],rhoInf=rho,source_mesh_sha256=before,source_initial_field_sha256=initial,
        source_settings_sha256=source_settings,prepared_settings_sha256=snapshot(output/'system'),
        source_STL_sha256=sha(case/'constant/triSurface/canopy.stl'),
        scope='Fixed geometry and volume mesh. Physical time starts at 0; no structural motion. Surface CFD loads exclude direct cord forces.')
    (output/'urans_input.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print('Prepared fixed URANS:',output,flush=True)
    return record

def weighted_stats(points,start,end):
    """Integrate the piecewise-linear signal, accounting for adaptive time steps."""
    if not points or points[0][0]>start or points[-1][0]<end or not start<end:raise ValueError('Incomplete averaging interval')
    area=square=0.;values=[]
    for (ta,ya),(tb,yb) in zip(points,points[1:]):
        if tb<=ta:raise ValueError('Times must strictly increase')
        left=max(start,ta);right=min(end,tb)
        if right<=left:continue
        a=ya+(yb-ya)*(left-ta)/(tb-ta);b=ya+(yb-ya)*(right-ta)/(tb-ta);dt=right-left
        area+=dt*(a+b)/2;square+=dt*(a*a+a*b+b*b)/3;values.extend([a,b])
    mean=area/(end-start)
    return dict(start=start,end=end,mean=mean,std=math.sqrt(max(0.,square/(end-start)-mean*mean)),min=min(values),max=max(values),range=max(values)-min(values))

def histories(root,name):
    records={}
    for path in sorted((root/'postProcessing/forces').glob('*/'+name)):
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip() or line.lstrip().startswith('#'):continue
            row=[float(x) for x in line.replace('(',' ').replace(')',' ').split()]
            if len(row)!=10 or not all(math.isfinite(x) for x in row):raise ValueError('Invalid load history '+str(path))
            if row[0] in records and row!=records[row[0]]:raise ValueError('Conflicting duplicate load time')
            if any(not math.isclose(row[i],row[i+3]+row[i+6],rel_tol=3e-7,abs_tol=1e-5) for i in [1,2,3]):raise ValueError('Inconsistent total/pressure/viscous load')
            records[row[0]]=row
    return [records[t] for t in sorted(records)]

def audit(work,status):
    work=Path(work);meta=json.loads((work/'urans_input.json').read_text());source=Path(meta['source_case'])
    log=(work/'log.pimpleFoam').read_text(encoding='utf-8',errors='replace') if (work/'log.pimpleFoam').exists() else ''
    times=[float(t) for t in re.findall(r'^Time = ('+NUM+r')\s*$',log,re.M)]
    cors=[float(v) for v in re.findall(r'Courant Number mean:\s*'+NUM+r'\s+max:\s*('+NUM+r')',log)]
    force=histories(work,'force.dat');moment=histories(work,'moment.dat')
    complete=bool(times and math.isclose(times[-1],meta['duration'],abs_tol=1e-9)) and bool(re.search(r'^\s*End\s*$',log,re.M)) and not re.search(r'FOAM FATAL|\b(?:nan|infinity)\b',log,re.I)
    integrity=dict(mesh_unchanged=meshes(work)==meta['source_mesh_sha256'],source_mesh_unchanged=meshes(source)==meta['source_mesh_sha256'],
        STL_unchanged=sha(work/'constant/triSurface/canopy.stl')==meta['source_STL_sha256'],
        initial_fields_unchanged=all(sha(work/'0'/p)==h for p,h in meta['source_initial_field_sha256'].items()),
        source_initial_fields_unchanged=all(sha(source/meta['source_time_folder']/p)==h for p,h in meta['source_initial_field_sha256'].items()),
        source_settings_unchanged=all(sha(source/p)==h for p,h in meta['source_settings_sha256'].items()),
        prepared_settings_unchanged=snapshot(work/'system')==meta['prepared_settings_sha256'])
    bounding={}
    for field,value in re.findall(r'^bounding (\w+), min:\s*('+NUM+r')',log,re.M):
        b=bounding.setdefault(field,dict(messages=0,lowest_prebounding_minimum=0.));b['messages']+=1;b['lowest_prebounding_minimum']=min(b['lowest_prebounding_minimum'],float(value))
    report=dict(meta,solver_pipeline_exit_code=status,complete_finite_log=complete,integrity=integrity,
        steps=len(times),last_time=times[-1] if times else None,max_logged_Courant=max(cors) if cors else None,bounding=bounding,
        statistics_scope='Time-weighted diagnostics after an adopted startup exclusion; statistical stationarity and time-step independence are not automatically certified.')
    steps=[b-a for a,b in zip([0.]+times,times)]
    report['observed_time_step']=dict(min=min(steps),max=max(steps),mean=sum(steps)/len(steps)) if steps else None
    outer_seen=[int(n) for n in re.findall(r'PIMPLE: iteration (\d+)',log)]
    report['outer_correctors_observed_max']=max(outer_seen) if outer_seen else None
    same_times=bool(force and moment and [r[0] for r in force]==[r[0] for r in moment] and len(force)==len(times) and all(math.isclose(a[0],t,abs_tol=1e-9) for a,t in zip(force,times)))
    report['every_time_step_has_force_and_moment']=same_times
    final_folders=[]
    for folder in work.iterdir():
        try:time=float(folder.name)
        except ValueError:continue
        if folder.is_dir() and math.isclose(time,meta['duration'],abs_tol=1e-9):final_folders.append(folder)
    mean_fields=bool(len(final_folders)==1 and all(any((final_folders[0]/(name+s)).is_file() for s in ['', '.gz']) for name in ['pMean','UMean']))
    surface_files={}
    for path in (work/'postProcessing/surfacePressure').glob('*/*.vtp'):
        try:time=float(path.parent.name)
        except ValueError:continue
        if math.isclose(time,meta['duration'],abs_tol=1e-9) and path.stem in ['master','slave']:
            names=set(re.findall(r'<DataArray[^>]*\bName=[\"\x27]([^\"\x27]+)',path.read_text(encoding='utf-8',errors='replace')))
            surface_files[path.stem]=dict(path=str(path.relative_to(work)),has_pressure=('p' in names),has_mean_pressure=('pMean' in names))
    surfaces_ok=bool(set(surface_files)=={'master','slave'} and all(v['has_pressure'] and v['has_mean_pressure'] for v in surface_files.values()))
    report['mean_fields_written']=mean_fields;report['pressure_surfaces']=surface_files
    report['averages']={}
    if same_times and complete:
        for name,rows,column,scale in [('Cx_canopy',force,3,meta['qS0']),('mz_canopy',moment,2,meta['qS0']*meta['D0'])]:
            points=[(r[0],r[column]/scale) for r in rows]
            report['averages'][name]=weighted_stats(points,meta['average_start'],meta['duration'])
            width=(meta['duration']-meta['average_start'])/4
            report['averages'][name]['four_blocks']=[weighted_stats(points,meta['average_start']+i*width,meta['average_start']+(i+1)*width) for i in range(4)]
    for name,rows in [('force.dat',force),('moment.dat',moment)]:
        with (work/('combined_'+name)).open('w',encoding='utf-8') as stream:
            for row in rows:stream.write(' '.join(format(x,'.12g') for x in row)+'\n')
    clock=re.findall(r'ExecutionTime = ('+NUM+r') s\s+ClockTime = ('+NUM+r') s',log)
    report['solver_wall_seconds']=float(clock[-1][1]) if clock else None
    report['run_checks_passed']=bool(status==0 and complete and all(integrity.values()) and same_times and cors and mean_fields and surfaces_ok)
    (work/'urans_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    lines=[meta['scope'],'DURATION / LAST TIME / STEPS: '+str([meta['duration'],report['last_time'],len(times)]),
        'RUN CHECKS PASSED: '+str(report['run_checks_passed']),'INTEGRITY: '+str(integrity),
        'MAX LOGGED COURANT: '+str(report['max_logged_Courant']),'BOUNDING: '+str(bounding),
        'MEAN FIELDS / PRESSURE SURFACES WRITTEN: '+str([mean_fields,surfaces_ok]),
        'TIME-WEIGHTED DIAGNOSTICS: '+str(report['averages']),report['statistics_scope']]
    (work/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines),flush=True)
    return 0 if report['run_checks_passed'] else status or 3

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('reference');p.add_argument('output')
    for name,default in [('duration',2.),('average-start',1.),('max-dt',.002),('max-co',.5)]:p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--outer',type=int,default=2);p.add_argument('--cores',type=int,default=36);p.add_argument('--smoke',action='store_true')
    p=sub.add_parser('audit');p.add_argument('work');p.add_argument('--status',type=int,default=0)
    args=vars(parser.parse_args());action=args.pop('action')
    if action=='prepare':prepare(**args);return 0
    return audit(**args)

if __name__=='__main__':raise SystemExit(main())
