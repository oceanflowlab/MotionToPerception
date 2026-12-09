"""Small dependency-free helpers shared by reproducible evaluation commands."""
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def file_fingerprint(path):
    if path is None:
        return None
    path = Path(path).resolve()
    if path.is_dir():
        files = [file_fingerprint(item) for item in sorted(path.rglob('*')) if item.is_file()]
        entries = [{'path': str(Path(item['path']).relative_to(path)), 'bytes': item['bytes'], 'sha256': item['sha256']} for item in files]
        digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
        return {'path': str(path), 'kind': 'directory', 'bytes': sum(item['bytes'] for item in files), 'sha256': digest, 'files': entries}
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def write_json(path, data):
    """Atomic replacement; reject NaN/Infinity rather than publishing invalid JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def runtime_provenance(root):
    def git(*args):
        try:
            result = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True, timeout=10)
            return result.stdout.strip() if result.returncode == 0 else None
        except subprocess.TimeoutExpired:
            return 'unavailable: git metadata query exceeded 10 seconds'
    return {'created_utc': datetime.now(timezone.utc).isoformat(), 'command': sys.argv,
            'python': sys.version, 'platform': platform.platform(),
            'git_commit': git('rev-parse', 'HEAD'), 'git_status': git('status', '--porcelain'),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}


def parse_batch_limit(value):
    """Integers are batch counts; decimal fractions are fractions (including 1.0)."""
    value = str(value)
    try:
        if value.isdigit():
            parsed = int(value)
            if parsed > 0:
                return parsed
        else:
            parsed = float(value)
            if 0 < parsed <= 1 and math.isfinite(parsed):
                return parsed
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('use a positive integer batch count or a decimal fraction in (0,1]')


def expected_samples(dataset_size, batch_size, batch_limit=None):
    batches = math.ceil(dataset_size / batch_size)
    if isinstance(batch_limit, int):
        batches = min(batches, batch_limit)
    elif batch_limit is not None:
        batches = int(batches * batch_limit)
    return min(dataset_size, batches * batch_size)


def metric_summary(values):
    values = [float(v) for v in values]
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError('metric values must be a nonempty finite sequence')
    mean = sum(values) / len(values)
    # Gaussian 95% interval across replications, sample SD. No uncertainty estimate at n=1.
    ci = None if len(values) == 1 else 1.96 * math.sqrt(sum((v-mean)**2 for v in values)/(len(values)-1)) / math.sqrt(len(values))
    return {'mean': mean, 'conf_interval': ci, 'replications': len(values), 'values': values}
