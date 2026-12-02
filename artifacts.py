"""Shared artifact I/O; generated runs never supply executable code."""
from pathlib import Path
from datetime import datetime,timezone
from copy import deepcopy
import json,os,hashlib,platform,sys
import numpy as np
import torch
def now():
    return datetime.now(timezone.utc).isoformat()

def sha256_file(path):
    """Hash large artifacts without materializing the file in memory."""
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('w', buffering=1024 * 1024) as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

def merged(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merged(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result

def physical_cores(limit):
    """One available logical CPU per physical core; never share SMT siblings."""
    allowed = sorted(os.sched_getaffinity(0))
    groups = {}
    for cpu in allowed:
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key = (int((topology / 'physical_package_id').read_text()), int((topology / 'core_id').read_text()))
        groups.setdefault(key, []).append(cpu)
    order = sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    selected = order[:limit]
    return ([cpus[0] for _, cpus in selected], [cpu for _, cpus in selected for cpu in cpus])
def source_files():
    """Project source, bounded to the active script directories."""
    root=Path(__file__).resolve().parent
    return sorted([*root.glob('*.py'), *root.joinpath('study').glob('*.py')])

def provenance():
    root=Path(__file__).resolve().parent
    return dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,platform=platform.platform(),
        source_sha256={str(p.relative_to(root)):sha256_file(p) for p in source_files()})

def source_snapshot(output):
    import shutil
    root=Path(__file__).resolve().parent
    dest=Path(output)/'source';dest.mkdir(exist_ok=True)
    for p in source_files():
        target=dest/p.relative_to(root)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target)
    write_json(Path(output)/'provenance.json',provenance())


from contextlib import contextmanager

@contextmanager
def run_lock(output):
    """Reject concurrent coordinators before they can archive each other's work."""
    lock_path=Path(output).with_name(Path(output).name+'.lock')
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open('a+') as stream:
        try:
            import fcntl
        except ImportError:
            raise RuntimeError('Run locking requires a POSIX environment such as Linux or WSL')
        try:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another coordinator already holds {lock_path}') from error
        try:
            stream.seek(0);stream.truncate();json.dump(dict(pid=os.getpid(),started_utc=now()),stream);stream.flush()
            yield
        finally:
            fcntl.flock(stream,fcntl.LOCK_UN)
