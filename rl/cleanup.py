"""Remove only acknowledged epoch copies; retain last.pth and retry receipts."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

PAYLOADS = {'policy.pth', 'value.npz', 'metadata.json', 'boards.zip'}
GAME_FILES = {'board.png', 'result.json', 'position.npz'}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def scoped(root, path):
    """Never follow symlinks or derive deletion paths from arbitrary strings."""
    root, path = Path(root).absolute(), Path(path).absolute()
    path.relative_to(root)
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError(f'Cleanup refuses a symlink: {part}')
        if part == root:
            break
    path.resolve().relative_to(root.resolve())
    return path


def read_json(root, path):
    return json.loads(scoped(root, path).read_text(encoding='utf-8'))


def write_json(path, value):
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.cleanup-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def ready_epoch(output, epoch_dir, run_id):
    output, epoch_dir = Path(output).absolute(), Path(epoch_dir).absolute()
    scoped(output, epoch_dir)
    ready = read_json(output, epoch_dir / 'ready.json')
    if (type(ready.get('epoch')) is not int or ready['epoch'] < 1
            or ready.get('run_id') != run_id
            or epoch_dir.parent != output / 'epochs'
            or epoch_dir.name != f"epoch-{ready['epoch']:06d}"
            or set(ready.get('sha256', {})) != PAYLOADS):
        raise ValueError('Invalid epoch/run pairing for cleanup')
    return ready


def cleaned_receipt(output, epoch_dir, run_id):
    """A persisted deletion intent also permits retry after interrupted unlink."""
    marker = Path(epoch_dir) / 'cleanup.json'
    if not marker.exists():
        return None
    ready = ready_epoch(output, epoch_dir, run_id)
    receipt = read_json(output, marker)
    uploads = read_json(output, Path(epoch_dir) / 'uploads.json')
    if (receipt.get('run_id') != run_id or receipt.get('epoch') != ready['epoch']
            or receipt.get('sha256') != ready['sha256']
            or receipt.get('state') not in ('deleting', 'complete')
            or uploads.get('value') is not True or uploads.get('model') is not True):
        raise ValueError('Cleanup requires acknowledgements from both repositories')
    return receipt


def verify_latest(output, run_id, minimum_epoch):
    """The newest ready marker stays local even when its large copies are gone."""
    output = Path(output).absolute()
    epochs = [ready_epoch(output, path.parent, run_id)
              for path in (output / 'epochs').glob('epoch-*/ready.json')]
    latest = max(epochs, key=lambda r: r['epoch'])
    last = scoped(output, output / 'last.pth')
    if latest['epoch'] < minimum_epoch or digest(last) != latest['sha256']['policy.pth']:
        raise ValueError('Latest recovery checkpoint is missing or damaged; cleanup cancelled')


def _plan(output, epoch_dir, run_id, ready):
    metadata = read_json(output, epoch_dir / 'metadata.json')
    uploads = read_json(output, epoch_dir / 'uploads.json')
    if (metadata.get('run_id') != run_id or metadata.get('epoch') != ready['epoch']
            or metadata.get('complete') is not True or metadata.get('sample_count', 0) < 1
            or uploads.get('value') is not True or uploads.get('model') is not True):
        raise ValueError('Cannot clean incomplete, unlabelled or unuploaded epochs')
    for name, expected in ready['sha256'].items():
        if digest(scoped(output, epoch_dir / name)) != expected:
            raise ValueError(f'Epoch file changed: {name}')
    plans, retained, seen = [], 0, set()
    # Check every deletable board/result against the exact uploaded archive.
    # Only labelled position.npz contents are also represented in value.npz.
    with zipfile.ZipFile(epoch_dir / 'boards.zip') as archive, np.load(epoch_dir / 'value.npz', allow_pickle=False) as data:
        states, boards, results = data['states'], data['boards'], data['results']
        rows = {int(ep): i for i, ep in enumerate(data['episodes'])}
        for game in metadata['games']:
            episode = game['episode']
            if type(episode) is not int or episode < 1 or episode in seen:
                raise ValueError('Invalid or duplicate game number for cleanup')
            seen.add(episode)
            directory = scoped(output, output / 'games' / f'episode-{episode:08d}')
            files = {}
            for name in ('board.png', 'result.json'):
                path = scoped(output, directory / name)
                if path.exists():
                    payload = path.read_bytes()
                    if payload != archive.read(f'{directory.name}/{name}'):
                        raise ValueError(f'Local file differs from uploaded archive: {path}')
                    files[name] = hashlib.sha256(payload).hexdigest()
            position = scoped(output, directory / 'position.npz')
            if position.exists():
                if game.get('value_sample_included') is True and episode in rows:
                    i = rows[episode]
                    with np.load(position, allow_pickle=False) as local:
                        if (not np.array_equal(local['states'], states[i:i+1])
                                or not np.array_equal(local['encoded_state'], states[i])
                                or not np.array_equal(local['board'], boards[i])
                                or not np.array_equal(local['results'], results[i:i+1])
                                or json.loads(str(local['metadata'])) != json.loads(archive.read(f'{directory.name}/result.json'))):
                            raise ValueError(f'Position is not backed up in value data: {position}')
                    files['position.npz'] = digest(position)
                else:
                    retained += 1  # Unlabelled/skipped encoded states were not uploaded.
            plans.append(dict(episode=episode, files=files))
    initial = scoped(output, output / 'initial.pth')
    source = read_json(output, output / 'run.json').get('source', {})
    initial_hash = digest(initial) if initial.exists() else None
    if source.get('identity') != 'sha256:' + str(initial_hash):
        initial_hash = None  # Do not remove an initial file without source identity.
    return dict(run_id=run_id, epoch=ready['epoch'], sha256=ready['sha256'],
                state='deleting', games=plans, retained_positions=retained, initial_sha256=initial_hash)


def cleanup_uploaded_epoch(output, epoch_dir, run_id):
    output, epoch_dir = Path(output).absolute(), Path(epoch_dir).absolute()
    ready = ready_epoch(output, epoch_dir, run_id)
    verify_latest(output, run_id, ready['epoch'])
    receipt = cleaned_receipt(output, epoch_dir, run_id)
    if receipt is not None and receipt['state'] == 'complete':
        return receipt
    if receipt is None:
        receipt = _plan(output, epoch_dir, run_id, ready)
    targets, game_dirs = [], []
    for game in receipt['games']:
        episode = game['episode']
        if type(episode) is not int or episode < 1 or not set(game['files']).issubset(GAME_FILES):
            raise ValueError('Unsafe cleanup receipt')
        directory = scoped(output, output / 'games' / f'episode-{episode:08d}')
        game_dirs.append(directory)
        targets.extend((scoped(output, directory / name), sha) for name, sha in game['files'].items())
    targets.extend((scoped(output, epoch_dir / name), sha) for name, sha in ready['sha256'].items())
    if receipt.get('initial_sha256'):
        targets.append((scoped(output, output / 'initial.pth'), receipt['initial_sha256']))
    # Preflight all remaining files before the first unlink. On interruption the
    # persisted plan allows only the same bounded deletions to be retried.
    for path, expected in targets:
        if path.exists() and (not path.is_file() or digest(path) != expected):
            raise ValueError(f'Cleanup target changed; preserving files: {path}')
    write_json(epoch_dir / 'cleanup.json', receipt)
    for path, _ in targets:
        path.unlink(missing_ok=True)
    for directory in game_dirs:
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    receipt['state'] = 'complete'
    write_json(epoch_dir / 'cleanup.json', receipt)
    print(f"epoch={ready['epoch']} local uploaded copies removed; last.pth retained; "
          f"unuploaded positions retained={receipt['retained_positions']}", flush=True)
    return receipt
