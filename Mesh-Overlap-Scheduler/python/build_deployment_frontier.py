"""Build the optional exact Pareto accelerator (requires a C++17 compiler)."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

if __name__=='__main__':
    source=Path(__file__).with_name('deployment_frontier.cpp')
    output=source.parent.parent/'build/deployment_frontier.so'
    output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                    str(source),'-o',str(output)],check=True)
    output.with_suffix('.json').write_text(json.dumps({
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'library_sha256':hashlib.sha256(output.read_bytes()).hexdigest()},indent=2)+'\n')
    print(output)
