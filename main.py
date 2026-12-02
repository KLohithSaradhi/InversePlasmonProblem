#!/usr/bin/env python3
"""Run all project workflows directly from this repository."""
import argparse
from pathlib import Path
import json

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    for name in ['forward','optimize','sweep','study']:
        sub=commands.add_parser(name)
        sub.add_argument('config',type=Path)
        sub.add_argument('--output',type=Path)
        if name=='optimize':sub.add_argument('--resume',type=Path)
        if name=='study':sub.add_argument('--resume',action='store_true')
    plot=commands.add_parser('plot');plot.add_argument('output',type=Path)
    validate=commands.add_parser('validate');validate.add_argument('config',type=Path)
    args=parser.parse_args(argv)
    if args.command=='validate':
        from configuration import load,validate
        validate(load(args.config));print('Configuration valid');return 0
    if args.command=='optimize':
        from execution import run
        print(run(args.config,args.output,args.resume))
    elif args.command=='sweep':
        if not args.output:parser.error('sweep requires --output')
        from execution import sweep
        print(sweep(args.config,args.output))
    elif args.command=='forward':
        from execution import forward_run
        print(forward_run(args.config,args.output or Path('outputs/forward')))
    elif args.command=='plot':
        from plotting import plot_trial
        path=args.output
        if (path/'best.npz').exists():print(plot_trial(path))
        elif (path/'trial/best.npz').exists():print(plot_trial(path/'trial'))
        else:
            trials=sorted(p.parent for p in path.rglob('best.npz') if p.parent.name=='trial' and 'attempts' not in p.relative_to(path).parts)
            if not trials:raise FileNotFoundError(f'No saved trials under {path}')
            for trial in trials:print(plot_trial(trial))
    elif args.command=='study':
        if not args.output:parser.error('study requires --output')
        from study.run import run
        print(run(args.config,args.output,resume=args.resume))
    return 0

if __name__=='__main__':raise SystemExit(main())
