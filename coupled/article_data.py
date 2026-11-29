"""Export compact manuscript evidence, split mail-sized parts, and restore verified data.

No solver execution, rendering, full volume fields, polyMesh, or STL transfer.
Optional cuts use postProcess and the separately built mesh statistics utility.
"""
from pathlib import Path, PurePosixPath
import argparse, gzip, hashlib, io, json, math, os, re, shutil, subprocess, tarfile, zipfile
from datetime import datetime, timezone

NUMERIC={'.json','.csv','.npy','.npz','.dat','.vtp','.vtk','.txt'}
IMAGES={'.png','.jpg','.jpeg','.svg','.pdf','.gif','.mp4','.stl','.obj','.pkl'}

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

class SplitWriter:
    def __init__(self,folder,limit):
        self.folder=folder;self.limit=limit;self.parts=[];self.stream=None;self.total=hashlib.sha256();self.count=0
    def writable(self):return True
    def flush(self):
        if self.stream:self.stream.flush()
    def write(self,data):
        self.total.update(data);self.count+=len(data);n=len(data)
        while data:
            if self.stream is None:
                name='article_data.tar.gz.part%03d'%(len(self.parts)+1)
                self.stream=(self.folder/name).open('xb');self.parts.append(dict(name=name,bytes=0));self.hash=hashlib.sha256()
            remaining=self.limit-self.parts[-1]['bytes'];block=data[:remaining];data=data[remaining:]
            self.stream.write(block);self.hash.update(block);self.parts[-1]['bytes']+=len(block)
            if self.parts[-1]['bytes']==self.limit:self.close_part()
        return n
    def close_part(self):
        if self.stream:
            self.stream.close();self.parts[-1]['sha256']=self.hash.hexdigest();self.stream=None
    def close(self):self.close_part()

def choose(root,angles):
    """Whitelist numeric evidence; keep input shapes distinct from relaxed output."""
    selected={};notes=[];cases=[]
    def add(p):
        if not p.is_file() or p.suffix.lower() in IMAGES:return
        if p.is_symlink() or root not in p.resolve().parents:
            notes.append('Skipped symlink/out-of-root file: '+str(p));return
        selected[p.relative_to(root).as_posix()]=p
    def tree(folder,suffixes=None):
        if folder.is_dir():
            for p in sorted(folder.rglob('*')):
                if p.is_file() and (suffixes is None or p.suffix in suffixes):add(p)
    for history in sorted(root.rglob('out/nos6_held.json')):
        w=history.parent.parent;match=re.fullmatch(r'a(\d+)',w.name);angle=int(match[1]) if match else None
        info=dict(path=w.relative_to(root).as_posix(),angle=angle)
        for p in sorted((w/'out').rglob('*')):
            if p.is_file() and (p.suffix in NUMERIC or p.name.startswith('nos6_held')):add(p)
        for n in ['solve.log','source_sha256.json','article_sensitivity.json']:add(w/n)
        for p in w.glob('article_sensitivity*.json'):add(p)
        tree(w/'code',{'.py','.cpp','.h','.txt'})
        try:
            rows=json.loads(history.read_text(encoding='utf-8'));last=int(rows[-1]['pass'])
            info.update(last_completed_pass=last,reported_settled=rows[-1].get('settled'),
                failed_marker=(w/'out/nos6_held.failed').exists())
            info['history_complete_from_pass1']=[int(r['pass']) for r in rows]==list(range(1,last+1))
            if not info['history_complete_from_pass1']:notes.append(f'{w.name}: pass history has gaps or does not start at pass 1')
        except (ValueError,KeyError,IndexError,TypeError) as e:
            info['error']=str(e);cases.append(info);continue
        for folder in sorted((w/'fields/nos6_held').glob('pass[0-9]*')):
            add(folder/'input_shape.npy')
            for p in folder.glob('*.json'):add(p)
            tree(folder/'postProcessing/forces',{'.dat'})
        if angle is None or angle in angles:
            accepted=w/'fields/nos6_held'/f'pass{last:02d}'/'postProcessing'
            for name in ['surfacePressure','cords','cut']:
                folders=[]
                for p in (accepted/name).glob('*'):
                    try:t=float(p.name)
                    except ValueError:continue
                    if p.is_dir() and math.isfinite(t):folders.append((t,p))
                if folders:
                    latest=max(folders,key=lambda x:x[0])[1];tree(latest,{'.dat','.vtp','.vtk','.csv'})
                    if name=='surfacePressure' and not all(any((latest/(side+ext)).is_file() for ext in ['.vtp','.vtk']) for side in ['master','slave']):
                        notes.append(f'{w.name}: incomplete surfacePressure pair in accepted-pass archive')
                elif not info['failed_marker'] and (w/'case/postProcessing'/name).is_dir():
                    tree(w/'case/postProcessing'/name,{'.dat','.vtp','.vtk','.csv'})
                    notes.append(f'{w.name}: {name} taken from current case; archived accepted-pass copy missing, association requires review')
                else:notes.append(f'{w.name}: missing accepted pass {last} {name}')
            for n in ['log.simpleFoam','log.pimpleFoam','log.snappyHexMesh','log.checkMesh','log.split']:add(w/'case'/n)
            tree(w/'case/system')
            for n in ['cords','transportProperties','turbulenceProperties']:add(w/'case/constant'/n)
            tree(w/'case/postProcessing/forces',{'.dat'})
        info['pressure_scope']='last completed pass; not a certification of convergence'
        cases.append(info)
    reports=sorted(set(root.rglob('urans_report.json'))|set(root.rglob('continuation_report.json')))
    if (root/'urans_report.json').exists():reports=sorted(set(reports)|{root/'urans_report.json'})
    for report in reports:
        w=report.parent
        for name in ['urans_report.json','urans_input.json','continuation_report.json','continuation_input.json','summary.txt','log.pimpleFoam','log.simpleFoam','combined_force.dat','combined_moment.dat']:add(w/name)
        tree(w/'system')
        for n in ['cords','transportProperties','turbulenceProperties']:add(w/'constant'/n)
        # Only final surface geometry/pressure; volume fields and mean volume fields stay on cluster.
        for category in ['surfacePressure','cut']:
            folders=[]
            for p in (w/'postProcessing'/category).glob('*'):
                try:t=float(p.name)
                except ValueError:continue
                if p.is_dir() and math.isfinite(t):folders.append((t,p))
            if folders:tree(max(folders,key=lambda x:x[0])[1],{'.vtp','.vtk','.dat'})
        cases.append(dict(path=w.relative_to(root).as_posix(),report=report.name,acceptance='diagnostics only; review histories'))
    if not cases:raise ValueError('No recognized case histories/reports under '+str(root))
    return selected,notes,cases

def export_cuts(root,out,angles,stats_exe):
    """Add new named sampling outputs, leaving solver dictionaries and fields unchanged."""
    out.mkdir(parents=True);result=[]
    candidates=[(h.parent.parent,h.parent.parent/'case',None) for h in sorted(root.rglob('out/nos6_held.json'))]
    for p in sorted(set(root.rglob('urans_report.json'))|set(root.rglob('continuation_report.json'))):
        candidates.append((p.parent,p.parent,p))
    for w,case,report in candidates:
        match=re.fullmatch(r'a(\d+)',w.name)
        if match and int(match[1]) not in angles:continue
        entry=dict(case=str(case))
        if report:
            r=json.loads(report.read_text(encoding='utf-8'))
            if r.get('solver_pipeline_exit_code')!=0 or r.get('complete_finite_log') is not True:
                entry['skipped']='Run report does not confirm completed finite solver execution';result.append(entry);continue
        if (w/'out/nos6_held.failed').exists():
            entry['skipped']='Current mesh may belong to the failed next pass';result.append(entry);continue
        times=[]
        for folder in case.glob('*'):
            try:t=float(folder.name)
            except ValueError:continue
            if folder.is_dir() and any((folder/('p'+s)).is_file() for s in ['', '.gz']):times.append((t,folder.name))
        if not times or not (case/'constant/polyMesh/boundary').is_file():
            entry['skipped']='Missing serial pressure field or mesh';result.append(entry);continue
        t,time=max(times);work=out/w.name;work.mkdir()
        function='articleMesh_'+hashlib.sha256(str(out).encode('utf-8')).hexdigest()[:12]
        field_names=['p']
        if any((case/time/('pMean'+s)).is_file() for s in ['', '.gz']):field_names.append('pMean')
        dictionary=work/'sampleDict'
        dictionary.write_text('''FoamFile { version 2.0; format ascii; class dictionary; object sampleDict; }
functions { FUNCTION { type surfaces; libs (sampling); writeControl timeStep; writeInterval 1;
surfaceFormat vtk; fields (FIELD_NAMES); interpolate false;
surfaces {
 master { type patch; patches (canopy); }
 slave { type patch; patches (canopy_slave); }
 yPlane { type cuttingPlane; point (0 0.001 0); normal (0 1 0); interpolate false; triangulate false; }
 xPlane { type cuttingPlane; point (0.001 0 0); normal (1 0 0); interpolate false; triangulate false; }
 zPlane { type cuttingPlane; point (0 0 0); normal (0 0 1); interpolate false; triangulate false; }
} } }
'''.replace('FUNCTION',function).replace('FIELD_NAMES',' '.join(field_names)),encoding='utf-8')
        checked=[case/'system/controlDict',case/'constant/polyMesh/points',case/'constant/cords']
        checked += [case/time/(name+s) for name in field_names for s in ['', '.gz']]
        before={p:digest(p) for p in checked if p.exists()}
        with (work/'log.sample').open('w') as log:
            status=subprocess.run(['postProcess','-case',str(case),'-dict',str(dictionary),'-fields','('+' '.join(field_names)+')','-time',time],stdout=log,stderr=subprocess.STDOUT).returncode
        sampled=case/'postProcessing'/function
        if sampled.exists():shutil.copytree(sampled,work/'sections')
        entry.update(time=t,fields=field_names,source_sha256={str(p):h for p,h in before.items()},sampling_exit=status,unmodified_check=all(digest(p)==h for p,h in before.items()),
            geometry_scope='Untriangulated sections of current case CFD input mesh; not the post-relaxation canopy shape.')
        if stats_exe:
            with (work/'log.meshStats').open('w') as log:
                entry['stats_exit']=subprocess.run([str(stats_exe),'-case',str(case),'-time',time,'-output',str(work/'mesh_metrics.json')],stdout=log,stderr=subprocess.STDOUT).returncode
        entry['unmodified_check']=all(digest(p)==h for p,h in before.items())
        if not entry['unmodified_check']:raise RuntimeError('Postprocessing changed source evidence: '+str(case))
        result.append(entry)
    (out/'cuts_manifest.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return out

def collect(roots,output,angles=(0,15,30,40,45,50),part_mib=30,cuts=False,stats_exe=None):
    roots=[Path(p).resolve() for p in roots];output=Path(output).resolve()
    if not 1<=part_mib<=35:raise ValueError('Part size must be 1..35 MiB')
    if any(output==r or r in output.parents for r in roots):raise ValueError('Output must be outside every source directory')
    output.mkdir(parents=True,exist_ok=False);(output/'INCOMPLETE').write_text('Do not transfer until transfer_index.json exists.\n')
    entries=[];notes=[];datasets=[];files={}
    for i,root in enumerate(roots):
        selected,missing,cases=choose(root,angles);prefix=f'datasets/{i:02d}_{root.name}'
        for name,p in selected.items():files[prefix+'/'+name]=p
        notes.extend(missing);datasets.append(dict(source=str(root),archive_prefix=prefix,cases=cases))
        if cuts:
            extra=export_cuts(root,output/f'mesh_export_{i:02d}',angles,stats_exe)
            for item in json.loads((extra/'cuts_manifest.json').read_text()):
                if item.get('skipped') or item.get('sampling_exit',0) or item.get('stats_exit',0):
                    notes.append('Mesh export qualification: '+json.dumps(item,ensure_ascii=False))
            for p in extra.rglob('*'):
                if p.is_file():files[f'mesh_exports/{i:02d}/'+p.relative_to(extra).as_posix()]=p
    sink=SplitWriter(output,int(part_mib*1024**2))
    try:
        with tarfile.open(fileobj=sink,mode='w|gz',compresslevel=6) as archive:
            archive.dereference=True
            for name,p in sorted(files.items()):
                initial=p.stat();h=hashlib.sha256()
                class Reader:
                    def read(self,size=-1):
                        data=stream.read(size);h.update(data);return data
                info=archive.gettarinfo(str(p),arcname=name)
                with p.open('rb') as stream:archive.addfile(info,Reader())
                final=p.stat()
                if (initial.st_size,initial.st_mtime_ns)!=(final.st_size,final.st_mtime_ns):raise RuntimeError('Source changed during export: '+str(p))
                entries.append(dict(path=name,bytes=initial.st_size,sha256=h.hexdigest()))
            manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),datasets=datasets,notes=notes,files=entries,
                exporter_sha256=digest(Path(__file__)),mesh_statistics_executable_sha256=digest(stats_exe) if stats_exe else None,
                excludes='No rendered images, STL, full volume fields, processors or polyMesh. Source archived code is data, never auto-executed.',
                scope='Evidence inventory, including incomplete cases; not certification of convergence. Missing data are listed.')
            raw=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8');item=tarfile.TarInfo('collection_manifest.json');item.size=len(raw);archive.addfile(item,io.BytesIO(raw))
    finally:sink.close()
    index=dict(format='article-data-v1',archive='article_data.tar.gz',archive_sha256=sink.total.hexdigest(),archive_bytes=sink.count,
        parts=sink.parts,manifest=manifest)
    (output/'transfer_index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');(output/'INCOMPLETE').unlink()
    print(f'Exported {len(entries)} files in {len(sink.parts)} parts, <= {part_mib:g} MiB each: {output}',flush=True)
    print(f'Missing/provenance notices: {len(notes)}; see transfer_index.json',flush=True)
    return index

def mail_archive(folder):
    """Wrap the complete verified transfer set in ONE file, without raw export workspaces."""
    folder=Path(folder).resolve()
    if (folder/'INCOMPLETE').exists():raise ValueError('Collection is incomplete')
    index_path=folder/'transfer_index.json'
    index=json.loads(index_path.read_text(encoding='utf-8'))
    members=[index_path];total=hashlib.sha256()
    for item in index['parts']:
        name=item['name']
        if Path(name).name!=name or '/' in name or '\\' in name:raise ValueError('Unsafe part name')
        p=folder/name
        if p.is_symlink() or p.stat().st_size!=item['bytes'] or digest(p)!=item['sha256']:
            raise ValueError('Part digest or size mismatch: '+name)
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(1048576),b''):total.update(block)
        members.append(p)
    if not index['parts'] or total.hexdigest()!=index['archive_sha256']:
        raise ValueError('Combined archive digest mismatch')
    target=folder/'article_all.zip'
    # Inner tar.gz is already compressed. Store its parts without recompressing.
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in members:z.write(p,p.name)
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:raise ValueError('ZIP integrity check failed')
    size=target.stat().st_size
    print(f'Transfer ONE file: {target} ({size/1024**2:.2f} MiB; SHA256 {digest(target)})',flush=True)
    if size>35*1024**2:
        print('NOTICE: Complete archive exceeds 35 MiB. Check the actual mail limit; no files were dropped. A larger complete set requires a larger transfer channel.',flush=True)
    return target

def restore(index_path,output):
    index_path=Path(index_path).resolve();output=Path(output).resolve();index=json.loads(index_path.read_text(encoding='utf-8'))
    if index.get('format')!='article-data-v1':raise ValueError('Unknown transfer index')
    # Validate every part before creating a destination.
    for item in index['parts']:
        if Path(item['name']).name!=item['name']:raise ValueError('Unsafe part filename')
        p=index_path.parent/item['name']
        if p.stat().st_size!=item['bytes'] or digest(p)!=item['sha256']:raise ValueError('Missing/corrupt part '+item['name'])
    if output.exists():raise FileExistsError('Choose a new destination; existing files are not overwritten')
    output.mkdir(parents=True);archive=output/'article_data.tar.gz';h=hashlib.sha256()
    with archive.open('xb') as stream:
        for item in index['parts']:
            with (index_path.parent/item['name']).open('rb') as part:
                for b in iter(lambda:part.read(1048576),b''):stream.write(b);h.update(b)
    if h.hexdigest()!=index['archive_sha256']:raise ValueError('Archive digest mismatch')
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            name=PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts or '\\' in member.name:raise ValueError('Unsafe tar member')
            target=output.joinpath(*name.parts)
            if output not in target.resolve().parents:raise ValueError('Unsafe extraction path')
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as src,target.open('xb') as dest:shutil.copyfileobj(src,dest)
    manifest=json.loads((output/'collection_manifest.json').read_text(encoding='utf-8'))
    for item in manifest['files']:
        p=output/item['path']
        if p.stat().st_size!=item['bytes'] or digest(p)!=item['sha256']:raise ValueError('Restored member digest mismatch')
    (output/'RESTORE_VERIFIED.json').write_text(json.dumps(dict(files=len(manifest['files']),archive_sha256=h.hexdigest()),indent=2)+'\n')
    print('Restored and verified:',output,flush=True)
    return output

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('collect');p.add_argument('roots',nargs='+');p.add_argument('--output',required=True)
    p.add_argument('--angles',default='0,15,30,40,45,50');p.add_argument('--part-mib',type=float,default=30)
    p.add_argument('--cuts',action='store_true');p.add_argument('--stats-exe',type=Path)
    p=sub.add_parser('restore');p.add_argument('index_path');p.add_argument('output')
    p=sub.add_parser('mail');p.add_argument('folder')
    a=vars(parser.parse_args());action=a.pop('action')
    if action=='collect':a['angles']=tuple(map(int,a['angles'].split(',')));collect(**a)
    elif action=='mail':mail_archive(**a)
    else:restore(**a)

if __name__=='__main__':main()
