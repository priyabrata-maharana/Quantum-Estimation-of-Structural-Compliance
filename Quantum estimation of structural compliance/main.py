"""Run settings in inputs.py, optionally overriding any of them on the command line."""
import argparse
import importlib
from pathlib import Path
import sys

if __package__:
    from . import experiment, inputs
else:
    # Support "python main.py" from the extracted directory and other working directories.
    here=Path(__file__).resolve().parent
    sys.path.insert(0,str(here.parent))
    experiment=importlib.import_module(here.name+'.experiment')
    inputs=importlib.import_module(here.name+'.inputs')


def mesh(value):
    parts=value.lower().replace("×","x").split("x")
    if len(parts)!=2 or not all(p.isdigit() and int(p)>0 for p in parts):
        raise argparse.ArgumentTypeError("Use a mesh such as 8x4.")
    return tuple(map(int,parts))


def main(args=None):
    p=argparse.ArgumentParser(description=__doc__,argument_default=argparse.SUPPRESS)
    p.add_argument("--meshes",type=mesh,nargs="+",metavar="NxXNy",help="E.g. 4x16 8x8 16x4")
    p.add_argument("--nx",type=int,help="For a single grid, also supply --ny")
    p.add_argument("--ny",type=int)
    p.add_argument("--versions","--version",nargs="+",help="V1 V2 V3 V4 V5 V6 or all")
    p.add_argument("--methods","--method",nargs="+",choices=experiment.METHODS)
    for key in ('young','poisson','thickness','load','eps'):
        p.add_argument('--'+key,type=float)
    for key in ('repeats','shots','seed','max_degree','max_gates','max_qubits'):
        p.add_argument('--'+key.replace('_','-'),type=int)
    p.add_argument('--audit-block',action=argparse.BooleanOptionalAction)
    p.add_argument('--qasm',dest='export_qasm',action=argparse.BooleanOptionalAction)
    p.add_argument('--output',type=Path,default=Path(inputs.OUTPUT))
    options=vars(p.parse_args(args))
    if 'nx' in options or 'ny' in options:
        if not {'nx','ny'}<=options.keys() or 'meshes' in options:
            p.error("Give both --nx and --ny or use --meshes.")
        options['meshes']=[(options.pop('nx'),options.pop('ny'))]
    try:
        batch=experiment.run(**options)
    except ValueError as exc:
        p.error(str(exc))
    count=sum(row['status']=='ok' for row in batch.rows)
    print(f"{count}/{len(batch.rows)} successful. Results in {batch.folder}")
    return 0 if batch.ok else 1


if __name__=='__main__':
    raise SystemExit(main())
