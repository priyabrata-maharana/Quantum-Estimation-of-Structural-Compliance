"""Batch driver for the six fixed Q4 solvers. All dispatch is explicit."""
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import importlib
from importlib.metadata import version as package_version, PackageNotFoundError
import json
from numbers import Integral, Real
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from . import inputs, methods as engines, q4_core as q

VERSIONS = tuple(f"V{i}" for i in range(1,7))
METHODS = engines.METHODS
KINDS = dict(numpy="gate replay", cpp="QASM replay", spectral="phase diagnostic",
             statevector="Aer statevector", mps="Aer matrix product state", plan="resource estimate")


def normalize(options):
    cfg=inputs.settings()
    unknown=options.keys()-cfg.keys()
    if unknown:
        raise ValueError(f"Unrecognized options {sorted(unknown)}.")
    cfg.update(options)
    for key,valid in (('versions',VERSIONS),('methods',METHODS)):
        values=cfg[key]
        if isinstance(values,str):
            values=[values]
        values=[str(x).upper() if key=='versions' else str(x).lower() for x in values]
        if key=='versions' and values==['ALL']:
            values=list(VERSIONS)
        if not values or len(set(values))!=len(values) or set(values)-set(valid):
            raise ValueError(f"Select one or more distinct {key} from {valid}.")
        cfg[key]=values
    meshes=list(cfg['meshes'])
    if len(meshes)==2 and all(isinstance(v,Integral) for v in meshes):
        meshes=[meshes]
    try:
        meshes=[q.size_check(*pair) for pair in meshes]
    except (TypeError,ValueError) as exc:
        raise ValueError("Use positive integer mesh pairs such as [(8,4), (4,8)].") from exc
    if not meshes or len(set(meshes))!=len(meshes):
        raise ValueError("Choose at least one mesh. Use repeats for repeated measurements.")
    cfg['meshes']=meshes
    for key in ('repeats','shots','seed','max_degree','max_qubits','max_gates'):
        low=0 if key in ('shots','seed') else 1
        x=cfg[key]
        if isinstance(x,bool) or not isinstance(x,Integral) or x<low:
            raise ValueError(f"{key} must be an integer >= {low}.")
        cfg[key]=int(x)
    for key in ('young','poisson','thickness','load','eps'):
        x=cfg[key]
        if isinstance(x,bool) or not isinstance(x,Real) or not np.isfinite(x):
            raise ValueError(f"{key} must be finite.")
        cfg[key]=float(x)
    if min(cfg['young'],cfg['thickness'],cfg['load'])<=0 or not -1<cfg['poisson']<.5:
        raise ValueError("Use positive E, thickness and load, and -1 < Poisson ratio < 0.5.")
    if not 0<cfg['eps']<1:
        raise ValueError("Use 0 < eps < 1.")
    for key in ('audit_block','export_qasm'):
        if not isinstance(cfg[key],bool):
            raise ValueError(f"Use True or False for {key}.")
    if cfg['shots'] and cfg['methods']==['plan']:
        raise ValueError("Plan alone has no success probability to sample.")
    return cfg


def solver(version):
    if version not in VERSIONS:
        raise ValueError(f"Unknown version {version}.")
    module=importlib.import_module('.'+version.lower(),__package__)
    if module.NAME!=version:
        raise RuntimeError("Version identity mismatch.")
    return module


def assemble(nx,ny,cfg):
    return q.assemble(nx,ny,E=cfg['young'],nu=cfg['poisson'],
                      t=cfg['thickness'],P=cfg['load'])


def build(version,nx,ny,**options):
    """Construct an individual version for phase, gate or Qiskit inspection."""
    cfg=normalize(dict(options,versions=[version],meshes=[(nx,ny)]))
    program=solver(cfg['versions'][0]).build(nx,ny,*assemble(nx,ny,cfg),
                                           cfg['eps'],cfg['max_degree'])
    check_response(program.model,cfg['eps'])
    return program


def check_response(m,eps):
    z=np.asarray(m.design['eigenvalues'])/m.beta
    return q.audit_response(m.filt,m.gamma,m.coefficients,m.phase_error,z,eps)


def unique_run(parent):
    folder=Path(parent).expanduser().resolve()
    folder.mkdir(parents=True,exist_ok=True)
    idx=1
    while True:
        dest=folder/f'run_{idx:03d}'
        try:
            dest.mkdir()
            return dest
        except FileExistsError:
            idx+=1


def metadata(cfg):
    versions={}
    for name in ['numpy','scipy','mpmath','qiskit','qiskit-aer','matplotlib']:
        try:
            versions[name]=package_version(name)
        except PackageNotFoundError:
            versions[name]=None
    src=Path(__file__).parent
    files=sorted(p for p in src.iterdir() if p.suffix in ('.py','.cpp') and not p.name.startswith('test_'))
    return dict(settings=cfg,python=platform.python_version(),packages=versions,
                platform=platform.platform(),started_utc=datetime.now(timezone.utc).isoformat(),
                source_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files})


def json_write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+'\n',encoding='utf8')


def csv_write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf8") as out:
        w=csv.DictWriter(out,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def tex_table(path,rows):
    """One text-width table per mesh. Include with graphicx in the preamble."""
    lines=[r'% Requires \usepackage{graphicx}. Accuracy uses ideal probabilities.',
           r'% Plan has no estimate. Spectral evaluates phases without gate replay.']
    for mesh in dict.fromkeys(r['mesh'] for r in rows):
        group=[r for r in rows if r['mesh']==mesh]
        head=group[0]
        caption=('Mesh $'+str(head['nx'])+r'\times '+str(head['ny'])+
                 r'$, FEM compliance $'+format(head['fem'],'.10g')+'$')
        for start in range(0,len(group),18):
            lines.extend([r'\par\medskip\noindent\textbf{'+caption+r'}\par\nobreak',
                          r'\noindent\resizebox{\linewidth}{!}{%',
                          r'\begin{tabular}{llrrrrrrrr}',r'\hline',
                          r'Version & Method & Qubits & $d$ & Gates & CX & Depth & $C$ & $p$ (\%) & Error (\%) \\',
                          r'\hline'])
            for row in group[start:start+18]:
                def val(key,fmt="",factor=1):
                    return '--' if row.get(key) is None else format(row[key]*factor,fmt)
                method=row['method']
                if row['status']!='ok':
                    method+=' ('+row['status'].replace('_',' ')+')'
                values=[row['version'],method,*[val(k) for k in ['qubits','degree','gates','cx','depth']],
                        val('compliance','.9g'),val('probability','.6f',100),val('error_pct','.6g')]
                lines.append(' & '.join(values)+r' \\')
            lines.extend([r'\hline',r'\end{tabular}%','}',r'\par'])
    path.write_text('\n'.join(lines)+'\n',encoding='utf8')


@dataclass
class Batch:
    manifest: dict
    folder: object
    rows: list=field(default_factory=list)
    trials: list=field(default_factory=list)
    cases: dict=field(default_factory=dict)

    @property
    def ok(self):
        return bool(self.rows) and all(r['status']=='ok' for r in self.rows)

    def save(self):
        if self.folder is None:
            return
        csv_write(self.folder/'results.csv',self.rows)
        if self.trials:
            csv_write(self.folder/'trials.csv',self.trials)
        tex_table(self.folder/'paper_table.tex',self.rows)
        json_write(self.folder/'results.json',dict(rows=self.rows,cases=self.cases,
                                                 trials=self.trials,all_ok=self.ok))


def save_design(path,m):
    np.savetxt(path/'phases.csv',np.column_stack([np.arange(len(m.phi)),m.phi]),
               delimiter=',',header='index,phase_radians',fmt=['%d','%.18e'],comments='')
    np.savetxt(path/'polynomial.csv',np.column_stack([np.arange(1,len(m.phi),2),m.coefficients]),
               delimiter=',',header='odd_order,scaled_coefficient',fmt=['%d','%.18e'],comments='')


def failed(row,exc):
    if isinstance(exc,engines.Unavailable):
        status='unavailable'
    elif isinstance(exc,engines.Limit):
        status='limit'
    elif type(exc).__name__=='DesignError':
        status='infeasible'
    else:
        status='error'
    row.update(status=status,reason=f"{type(exc).__name__}: {exc}")


def tag(base,method):
    return dict(mesh=base['mesh'],version=base['version'],method=method,kind=KINDS[method],
                status='ok',reason='',**{k:v for k,v in base.items() if k not in ('mesh','version')})


def run_case(cfg,arr,base,folder,work,batch):
    """Prepare exactly one version, then dispatch all its requested methods."""
    nx,ny=base['nx'],base['ny']
    key=base['mesh']+'_'+base['version']
    details=batch.cases[key]=dict(mesh=[nx,ny],version=base['version'])
    rows=[]
    try:
        module=solver(base['version'])
        base['architecture']=module.ARCHITECTURE
        t=perf_counter()
        p=module.build(nx,ny,*arr,cfg['eps'],cfg['max_degree'])
        m=p.model
        base['setup_s']=perf_counter()-t
        t=perf_counter()
        response=check_response(m,cfg['eps'])
        base['response_check_s']=perf_counter()-t
        t=perf_counter()
        stats=p.resources()
        base.update(counting_s=perf_counter()-t,
                    qubits=m.L.nq,degree=m.filt.degree,phases=len(m.phi),
                    polynomial=m.filt.name,requested=m.design['requested'],fitted=m.design['fitted'],
                    orders=' '.join(map(str,m.design['orders'])),gamma=m.gamma,beta=m.beta,
                    scale=m.scale,g=m.filt.g,bound=float(m.filt.bound),
                    response_bound=response['residual_estimate'],phase_error=m.phase_error,
                    **{k:stats[k] for k in ('gates_per_encoding','gates','cx','depth','cx_depth')})
        details.update(architecture=module.ARCHITECTURE,design=m.design,response=response,
                       resources=stats,phase_iterations=m.iterations,readout_wires=list(m.L.read),
                       accepted_labels=m.L.success().tolist())
        if cfg['audit_block']:
            if m.L.nq>13:
                base['block_audit']='skipped (>13 qubits)'
            else:
                t=perf_counter()
                audit=engines.audit_block(p)
                base.update(block_audit='passed',block_audit_s=perf_counter()-t,**audit)
        path=folder/key if folder else Path(work)/key
        path.mkdir()
        if folder:
            save_design(path,m)
        qasm=path/'circuit.qasm' if cfg['export_qasm'] else Path(work)/(key+'.qasm')
        if cfg['export_qasm']:
            if stats['gates']>cfg['max_gates']:
                raise engines.Limit("Circuit exceeds max_gates for requested QASM export.")
            engines.write_qasm(p,qasm)
    except Exception as exc:
        for method in cfg['methods']:
            row=tag(base,method)
            failed(row,exc)
            rows.append(row)
        details.update(status=rows[0]['status'],reason=rows[0]['reason'])
        return rows

    for method in cfg['methods']:
        row=tag(base,method)
        rows.append(row)
        if method=='plan':
            row.update(repeats=0,shots=0)
            continue
        trials=[]
        try:
            t=perf_counter()
            execute=engines.launch(method,p,stats,cfg,work,qasm)
            row.update(method_setup_s=perf_counter()-t,repeats=cfg['repeats'],shots=cfg['shots'])
            for j in range(1,cfg['repeats']+1):
                # Stable under rearrangement or subsetting of the batch.
                seed=int(np.random.SeedSequence([cfg['seed'],nx,ny,int(base['version'][1:]),
                                                  METHODS.index(method),j]).generate_state(1)[0])
                result=execute(seed)
                prob=result['probability']
                err=100*abs(result['compliance']/base['fem']-1.)
                b=base['response_bound']
                slack=1.e-5 if method=='mps' else 1.e-7
                if err>100*(2*b+b*b+slack) or result.get('max_modal_residual',0)>b+slack:
                    raise ArithmeticError("Residual or FEM error exceeds the checked envelope.")
                n=int(np.ceil(1.96**2*(1-prob)/(prob*.01**2)))
                result.update(error_pct=err,shots_95_one_percent=n,total_cx_95_one_percent=n*stats['cx'])
                trials.append(result)
            if np.ptp([x['probability'] for x in trials])>1.e-9:
                raise ArithmeticError("Repeated ideal probabilities disagree.")
            for j,trial in enumerate(trials,1):
                batch.trials.append(dict(mesh=base['mesh'],version=base['version'],
                                         method=method,trial=j,**trial))
            for k in ('probability','compliance','error_pct','shots_95_one_percent',
                      'total_cx_95_one_percent','max_modal_residual','execution_s','sampling_s','sampled_C'):
                if k in trials[0]:
                    row[k]=median(t[k] for t in trials)
            if cfg['shots'] and len(trials)==1:
                row.update({k:trials[0][k] for k in ('successes','wilson_low','wilson_high','seed')})
            if cfg['shots']:
                row['sample_kind']=trials[0]['sample_kind']
        except Exception as exc:
            failed(row,exc)
    valid=[r for r in rows if r['status']=='ok' and 'probability' in r]
    if len(valid)>1:
        for row in valid:
            diff=max(abs(row['probability']-r['probability']) for r in valid)
            row['max_method_p_diff']=diff
            if any(abs(row['probability']-r['probability'])>
                   (1.e-7 if 'mps' in (row['method'],r['method']) else 1.e-9) for r in valid):
                row.update(status='mismatch',reason='Ideal methods disagree on probability.')
    if folder:
        json_write(path/'case.json',dict(**details,rows=rows))
    return rows


def run(*,output=None,verbose=True,**options):
    """Return a Batch. A supplied output directory gets a fresh numbered subfolder."""
    cfg=normalize(options)
    if cfg['export_qasm'] and output is None:
        raise ValueError("Provide an output directory for persistent QASM exports.")
    folder=None if output is None else unique_run(output)
    batch=Batch(metadata(cfg),folder)
    if folder:
        json_write(folder/'settings.json',batch.manifest)
    with TemporaryDirectory() as work:
        for nx,ny in cfg['meshes']:
            t=perf_counter()
            arr=assemble(nx,ny,cfg)
            assembly=perf_counter()-t
            t=perf_counter()
            reference=q.classical(*arr[:2])
            if not np.isfinite(reference) or reference<=0:
                raise ArithmeticError("Invalid FEM reference.")
            base=dict(mesh=f'{nx}x{ny}',nx=nx,ny=ny,slenderness=nx/ny,dofs=len(arr[1]),
                      young=cfg['young'],poisson=cfg['poisson'],load=cfg['load'],thickness=cfg['thickness'],
                      fem=reference,eps=cfg['eps'],assembly_s=assembly,fem_s=perf_counter()-t)
            for version in cfg['versions']:
                if verbose:
                    print(f"{nx} x {ny}  {version}   FEM = {reference:.10g}",flush=True)
                rows=run_case(cfg,arr,dict(base,version=version),folder,work,batch)
                batch.rows.extend(rows)
                if verbose:
                    for r in rows:
                        line=f"  {r['method']:<12}"
                        if r['status']!='ok':
                            line+=r['status']+'  '+r['reason']
                        else:
                            line+=f"d={r['degree']}   G={r['gates']:,}   depth={r['depth']:,}"
                            if 'compliance' in r:
                                line+=f"   C={r['compliance']:.10g}   p={r['probability']:.5%}"
                        print(line,flush=True)
                batch.save()
    return batch
