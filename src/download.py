"""Download the public Amazon Reviews 2023 inputs and verify their SHA-256 digests."""
import hashlib
import json
import time
import urllib.request

from common import CONFIG, RAW, ROOT, write_json

MAX_BYTES = 1024 ** 3


def download(url, destination):
    part = destination.with_suffix(destination.suffix + '.part')
    if destination.exists():
        print(f'Already downloaded: {destination.name}', flush=True)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        request = urllib.request.Request(url, headers={'User-Agent': 'academic-retrieval-benchmark/1.0'})
        with urllib.request.urlopen(request, timeout=90) as source, part.open('wb') as out:
            size = reported = 0
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ValueError('Unexpected input larger than 1 GiB')
                out.write(chunk)
                if size - reported >= 20 * 1024 ** 2:
                    print(f'{destination.name}: {size / 1024**2:.1f} MiB, {time.perf_counter() - start:.1f}s', flush=True)
                    reported = size
        part.replace(destination)
    sha = hashlib.sha256()
    with destination.open('rb') as source:
        while chunk := source.read(1024 * 1024):
            sha.update(chunk)
    return {'url': url, 'file': str(destination.relative_to(ROOT)),
            'bytes': destination.stat().st_size, 'sha256': sha.hexdigest()}


def main():
    manifest = []
    for key, name in [('ratings', 'ratings.csv'), ('metadata', 'metadata.jsonl')]:
        result = download(CONFIG[f'{key}_url'], RAW / name)
        if result['sha256'] != CONFIG[f'{key}_sha256']:
            raise ValueError(f'Input checksum mismatch: {name}')
        manifest.append(result)
    write_json(RAW.parent / 'download_manifest.json', manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
