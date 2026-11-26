"""One sampled SGF position per game + eight D4 symmetries, explicit HF upload.

Reuses sgf_loader/Game encoding. Never scores dead/alive groups, trains, uploads,
or scans SGFs on import. Run --help for local/Colab commands.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import contextlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import uuid

import numpy as np
from sgfmill import sgf, sgf_grammar
from sgf_loader import sgf_loader

DEFAULT_REPO = 'Jycccc111/Go_Value_Dataset'
TRANSFORMS = tuple([f'rot{k * 90}' for k in range(4)] +
                   [f'transpose_rot{k * 90}' for k in range(4)])


def atomic_json(path, data):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.write-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def symmetries(state):
    """Eight spatial D4 maps: all planes move together; no color/label swap."""
    state = np.asarray(state)
    if state.shape != (8, 19, 19) or not np.isfinite(state).all():
        raise ValueError('Expected finite (8,19,19) state')
    transposed = state.swapaxes(-2, -1)
    return np.stack([np.rot90(state, k, axes=(-2, -1)) for k in range(4)] +
                    [np.rot90(transposed, k, axes=(-2, -1)) for k in range(4)]).astype(np.int16)


def game_info(game):
    root = game.get_root()
    if game.get_size() != 19:
        raise ValueError('non_19_board')
    result = str(root.get('RE')).strip().upper() if root.has_property('RE') else ''
    if not re.fullmatch(r'[BW]\+(?:R|RESIGN|T|TIME|F|FORFEIT|\d+(?:\.\d+)?)', result):
        raise ValueError('no_definite_winner')
    sequence = game.get_main_sequence()
    if root.has_property('HA') or any(any(n.has_property(key) for key in ('AB','AW','AE')) for n in sequence):
        # Existing sgf_loader skips handicap and does not fully support setup edits.
        raise ValueError('unsupported_handicap_or_setup')
    moves = [node.get_move() for node in sequence if node.has_property('B') or node.has_property('W')]
    if not moves:
        raise ValueError('no_moves')
    komi = game.get_komi()
    if not math.isfinite(komi):
        raise ValueError('nonfinite_komi')
    # Comments, names and variations do not make a main-line game new. Canonical
    # resignation spellings also collapse. Different results remain distinguishable.
    canonical = result.replace('RESIGN','R').replace('TIME','T').replace('FORFEIT','F')
    identity = hashlib.sha256(json.dumps([19, komi, canonical, moves], sort_keys=True).encode()).hexdigest()
    return dict(game_id=identity, result=result, label=int(result.startswith('B+')), moves=moves, komi=komi)


def sample_game(game, info, temporary, seed):
    # The existing loader supplies legality/capture/liberty planes and validates
    # the complete main line. A later illegal move rejects the whole game.
    game.get_root().set('RE', info['result'])
    temporary.write_bytes(game.serialise())
    loader = sgf_loader(str(temporary))
    with contextlib.redirect_stdout(io.StringIO()):
        loader.load()
    eligible = [i for i, action in enumerate(loader.actions) if action != 362]
    if not eligible:
        raise ValueError('no_eligible_pre_action_position')
    index = random.Random(f'{seed}:{info["game_id"]}').choice(eligible)
    state = loader.states[index]
    color = info['moves'][index][0]
    return state, index, 1 if color == 'b' else -1


def split_for(game_id, seed, val_ratio):
    value = int(hashlib.sha256(f'{seed}:{game_id}:split'.encode()).hexdigest(), 16) / 2**256
    return 'validation' if value < val_ratio else 'train'


def export_dataset(root, output, *, seed=42, val_ratio=.2, games_per_chunk=512):
    root, output = Path(root).expanduser().resolve(), Path(output).expanduser().resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    if not 0 < val_ratio < 1 or games_per_chunk < 1:
        raise ValueError('Require 0 < val_ratio < 1 and games_per_chunk >= 1')
    run_id = output.name
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', run_id):
        raise ValueError('Use a simple output directory name (letters/numbers/dashes)')
    output.mkdir(parents=True, exist_ok=False)
    chunk_numbers = Counter()
    stats = dict(files=0, games=0, accepted_games=0, duplicate_games=0, skipped_games=0,
                 samples=0, train_games=0, validation_games=0)
    batches = {'train': [], 'validation': []}; chunks = []; seen = set()
    for split in batches: (output/'data'/split).mkdir(parents=True)
    def flush(split):
        batch = batches[split]
        if not batch: return
        number = chunk_numbers[split]
        relative = f'data/{split}/chunk_{number:05d}.npz'
        path = output/relative
        states = np.concatenate([symmetries(sample['state']) for sample in batch])
        games = [{key: value for key, value in sample.items() if key != 'state'} for sample in batch]
        metadata = dict(schema_version=1, complete=True, source='SGF', split=split,
                        sample_count=len(states), games=games, transforms=TRANSFORMS,
                        sampling='one uniform pre-action position per game; initial included, synthetic resignation excluded')
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.chunk-', suffix='.tmp')
        try:
            with os.fdopen(fd,'wb') as stream:
                np.savez_compressed(stream, states=states,
                    results=np.repeat(np.asarray([s['label'] for s in batch],np.int8),8),
                    game_ids=np.repeat(np.asarray([s['game_id'] for s in batch]),8),
                    transform_ids=np.tile(np.arange(8,dtype=np.int8),len(batch)),
                    move_indices=np.repeat(np.asarray([s['move_index'] for s in batch],np.int32),8),
                    players=np.repeat(np.asarray([s['player'] for s in batch],np.int8),8),
                    metadata=np.asarray(json.dumps(metadata,ensure_ascii=False)))
                stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary,path)
        finally:
            if os.path.exists(temporary): os.unlink(temporary)
        chunks.append(dict(filename=relative,sha256=sha256(path),split=split,games=len(batch),samples=len(states)))
        print(f'Saved {relative}: {len(batch)} games -> {len(states)} positions',flush=True)
        chunk_numbers[split] += 1
        batches[split] = []
    try:
        with tempfile.TemporaryDirectory() as temp, (output/'skipped.jsonl').open('w',encoding='utf-8') as log:
            temporary = Path(temp)/'mainline.sgf'
            def skip(source,reason):
                stats['skipped_games'] += 1
                log.write(json.dumps(dict(source=source,reason=str(reason)),ensure_ascii=False)+'\n')
            files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower()=='.sgf')
            for filename in files:
                stats['files'] += 1
                try:
                    collection = sgf_grammar.parse_sgf_collection(filename.read_bytes())
                except Exception as exc:
                    skip(str(filename.relative_to(root)),f'file_parse_error: {exc}'); continue
                for index,coarse in enumerate(collection):
                    stats['games'] += 1
                    source = f'{filename.relative_to(root)}#{index+1}'
                    try:
                        game = sgf.Sgf_game.from_coarse_game_tree(coarse)
                        info = game_info(game)
                        if info['game_id'] in seen:
                            stats['duplicate_games'] += 1; continue
                        state,move_index,player = sample_game(game,info,temporary,seed)
                        # Validate before counting a game as accepted.
                        if np.asarray(state).shape != (8,19,19) or not np.isfinite(state).all():
                            raise ValueError('invalid_state')
                    except Exception as exc:
                        skip(source,exc); continue
                    split = split_for(info['game_id'],seed,val_ratio)
                    sample = dict(game_id=info['game_id'],source=source,label=info['label'],
                                  result=info['result'],komi=info['komi'],move_index=move_index,
                                  player=player,state=np.asarray(state,dtype=np.int16).copy())
                    batches[split].append(sample); seen.add(info['game_id'])
                    stats['accepted_games'] += 1; stats[split+'_games'] += 1; stats['samples'] += 8
                    if len(batches[split]) >= games_per_chunk: flush(split)
                if stats['files']%100==0: print('Progress:',stats,flush=True)
            for split in batches: flush(split)
        if not chunks: raise ValueError('No usable games; see skipped.jsonl')
        # Preserve the exact extraction and encoding sources for reproducibility.
        code = output/'code'; code.mkdir()
        for name in ('sgf_value_dataset.py','sgf_loader.py','Game.py'):
            (code/name).write_bytes((Path(__file__).parent/name).read_bytes())
        manifest = dict(schema_version=1,complete=True,run_id=run_id,stats=stats,seed=seed,
                        validation_ratio=val_ratio,split='stable hash per game before augmentation',
                        labels='1 Black win, 0 White win; SGF RE, no rescoring',
                        transforms=TRANSFORMS,symmetry_note='8 distinct maps; symmetric boards may yield identical arrays',
                        chunks=chunks)
        atomic_json(output/'manifest.json',manifest)
        print('Export complete:',json.dumps(stats),flush=True)
        return manifest
    except BaseException:
        # A partial export is never eligible for uploading as a completed dataset.
        atomic_json(output/'incomplete.json',dict(complete=False,stats=stats,chunks=chunks))
        raise


def upload_dataset(output, repo_id=DEFAULT_REPO, *, api=None):
    from huggingface_hub import HfApi, CommitOperationAdd
    output = Path(output).expanduser().resolve()
    manifest = json.loads((output/'manifest.json').read_text())
    run_id = manifest['run_id']
    if not manifest.get('complete') or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', run_id):
        raise ValueError('Require a completed export and valid run ID')
    # Verify every payload before any remote mutation. Never skip a changed file.
    for row in manifest['chunks']:
        relative = Path(row['filename'])
        if relative.is_absolute() or '..' in relative.parts or not row['filename'].startswith('data/'):
            raise ValueError('Unsafe chunk path')
        path = output/relative
        path.resolve().relative_to(output)
        if sha256(path)!=row['sha256']: raise ValueError(f'Changed chunk: {relative}')
    status_path = output/'uploads.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else dict(repo_id=repo_id,chunks={})
    if status.get('repo_id')!=repo_id: raise ValueError('Upload receipt belongs to another repo')
    api = api or HfApi()
    api.create_repo(repo_id=repo_id,repo_type='dataset',exist_ok=True)
    prefix = f'runs/{run_id}'
    for row in manifest['chunks']:
        name = row['filename']
        if status['chunks'].get(name)==row['sha256']: continue
        api.create_commit(repo_id=repo_id,repo_type='dataset',operations=[CommitOperationAdd(
            path_in_repo=f'{prefix}/{name}',path_or_fileobj=str(output/name))],
            commit_message=f'Add SGF value samples {run_id}/{name}')
        status['chunks'][name]=row['sha256']; atomic_json(status_path,status)
        print('Uploaded:',name,flush=True)
    files = ['manifest.json','skipped.jsonl'] + [f'code/{name}' for name in ('sgf_value_dataset.py','sgf_loader.py','Game.py')]
    hashes = {name:sha256(output/name) for name in files}
    if status.get('finalized')!=hashes:
        # Final manifest is the remote completion marker. Use runs with this marker.
        api.create_commit(repo_id=repo_id,repo_type='dataset',operations=[CommitOperationAdd(
            path_in_repo=f'{prefix}/{name}',path_or_fileobj=str(output/name)) for name in files],
            commit_message=f'Complete SGF value dataset {run_id}')
        status['finalized']=hashes; atomic_json(status_path,status)
    print(f'Upload complete: https://huggingface.co/datasets/{repo_id}/tree/main/{prefix}',flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.home()/'Downloads/games',help='recursive SGF input directory')
    parser.add_argument('--output',type=Path,help='new export directory, or existing directory with --upload-only')
    parser.add_argument('--repo-id',default=DEFAULT_REPO)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--val-ratio',type=float,default=.2)
    parser.add_argument('--games-per-chunk',type=int,default=512,help='512 games = 4096 augmented positions')
    parser.add_argument('--no-upload',action='store_true')
    parser.add_argument('--upload-only',action='store_true',help='retry uploads without resampling SGFs')
    args = parser.parse_args(argv)
    if args.upload_only and (args.no_upload or args.output is None):
        parser.error('--upload-only requires --output and cannot use --no-upload')
    output = args.output or Path('runs')/('sgf-value-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+uuid.uuid4().hex[:8])
    if not args.upload_only:
        export_dataset(args.root,output,seed=args.seed,val_ratio=args.val_ratio,games_per_chunk=args.games_per_chunk)
    if not args.no_upload:
        from huggingface_hub import get_token, login
        if not get_token(): login(add_to_git_credential=False)
        upload_dataset(output,args.repo_id)
    print('Local output:',output)


if __name__=='__main__': main()
