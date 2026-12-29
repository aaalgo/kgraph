"""Prepare SIFT1M and a reusable exact sample of graph rows."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
URL = 'https://ann-benchmarks.com/sift-128-euclidean.hdf5'
SHA = 'dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984'


BASE_SHA = '485fb1ad4915c2598d48f0b7632acfe7546805eccef01b2ee1e06ccd32392625'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare():
    import h5py
    DATA.mkdir(exist_ok=True)
    dst = DATA / 'sift.data'
    if dst.exists():
        if digest(dst) != BASE_SHA:
            raise ValueError('Unexpected sift.data checksum. Move it aside and retry.')
        return dst
    src = DATA / 'sift.h5'
    if not src.exists():
        print('Downloading SIFT1M...', flush=True)
        tmp = src.with_suffix('.h5.part')
        with urllib.request.urlopen(URL, timeout=120) as remote, tmp.open('wb') as out:
            shutil.copyfileobj(remote, out)
        if digest(tmp) != SHA:
            raise ValueError('Unexpected SIFT1M archive checksum')
        tmp.replace(src)
    elif digest(src) != SHA:
        raise ValueError('Unexpected SIFT1M archive checksum')
    tmp = dst.with_suffix('.tmp')
    with h5py.File(src) as f, tmp.open('wb') as out:
        base = f['train']
        if base.shape != (1_000_000, 128):
            raise ValueError('Unexpected SIFT1M shape')
        np.array([4, *base.shape], dtype='<u4').tofile(out)
        for i in range(0, len(base), 10000):
            base[i:i+10000].astype('<f4').tofile(out)
    if digest(tmp) != BASE_SHA:
        raise ValueError('Unexpected base matrix checksum')
    tmp.replace(dst)
    return dst


def truth(data, count, env):
    source = HERE / 'groundtruth.cpp'
    key = digest(data)[:16] + '-' + digest(source)[:16]
    target = data.parent / f'truth-{key}-{count}.bin'
    if not target.exists():
        print(f'Computing {count} exact graph rows...', flush=True)
        exe = data.parent / 'groundtruth'
        subprocess.run(['g++', '-std=c++17', '-O3', '-march=native', '-fopenmp',
                        source, '-o', exe], check=True)
        tmp = target.with_suffix('.tmp')
        subprocess.run([exe, data, str(count), tmp], check=True, env=env)
        tmp.replace(target)
    rows = np.fromfile(target, dtype='<u4').reshape(count, 101)
    return rows, digest(target)


if __name__ == '__main__':
    import os
    truth(prepare(), 10000, dict(os.environ, OMP_NUM_THREADS=str(len(os.sched_getaffinity(0)))))
