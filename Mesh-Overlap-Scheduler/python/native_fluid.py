"""Optional verified native implementation of the identical fluid equations."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache

@lru_cache(maxsize=1)
def solver():
    if os.environ.get('MESH_REPLAY_PYTHON')=='1': return None
    path=Path(__file__).resolve().parent.parent/'build/resource_replay.so'
    try:
        metadata=json.loads(path.with_suffix('.json').read_text())
        if metadata['source_sha256']!=hashlib.sha256(Path(__file__).with_name('resource_replay.cpp').read_bytes()).hexdigest(): return None
        if metadata['library_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest(): return None
        f=ctypes.CDLL(str(path)).resource_replay
        f.argtypes=[ctypes.c_size_t,ctypes.c_size_t,ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_int)]
        f.restype=ctypes.c_double
        return f
    except (OSError,ValueError,KeyError): return None


def run(flows,capacity):
    f=solver()
    if f is None: return None
    keys={key:i for i,key in enumerate(capacity)};offsets=[0];indices=[]
    for _,resources in flows:
        indices.extend(keys[key] for key in resources);offsets.append(len(indices))
    result=f(len(flows),len(keys),(ctypes.c_double*len(flows))(*(amount for amount,_ in flows)),
             (ctypes.c_double*len(keys))(*capacity.values()),
             (ctypes.c_int*len(offsets))(*offsets),(ctypes.c_int*len(indices))(*indices))
    if result<0: raise AssertionError(f'native fluid replay failed: {result}')
    return result
