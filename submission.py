#!/usr/bin/env python3
"""Build a small source archive without generated runs or retired entry points."""
from pathlib import Path
import argparse
import json
import zipfile
from artifacts import sha256_file

# These coordinator tests exercise commands scheduled for retirement. Numerical
# tests have moved to canonical imports; shared-runner tests cover their replacement.
LEGACY_TESTS = {'test_algorithm_sweep.py', 'test_decoder_pilot.py',
                'test_long_algorithm_sweep.py', 'test_run_io.py', 'test_legacy_child_phase.py'}


def files(root):
    paths=[p for p in root.glob('*.py') if p.name!='inverse.py']
    paths += [root/name for name in ['README.md','requirements.txt','pyproject.toml','.gitignore']]
    paths += list(root.joinpath('study').glob('*.py'))
    for directory in ['configs','docs','notebooks','tests','study/configs','study/notebooks','study/examples']:
        paths += [p for p in (root/directory).rglob('*')
                  if p.is_file() and p.suffix in ('.py','.json','.md','.ipynb','.png','.svg','.npz')
                  and p.name not in LEGACY_TESTS and '__pycache__' not in p.parts]
    return sorted(set(paths))


def build(output):
    root=Path(__file__).resolve().parent
    output=Path(output).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError(output)
    paths=files(root)
    manifest={str(p.relative_to(root)):sha256_file(p) for p in paths}
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:archive.write(path,str(path.relative_to(root)))
        archive.writestr('SUBMISSION_MANIFEST.json',json.dumps(dict(files=manifest,
            examples='Compact saved README example in study/examples/readme_run; historical raw outputs excluded.',
            legacy_coordinator_tests_excluded=sorted(LEGACY_TESTS)),indent=2)+'\n')
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    print(build(parser.parse_args().output))

if __name__=='__main__':main()
