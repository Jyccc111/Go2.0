"""Cleanup tests operate exclusively on generated TemporaryDirectory fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from Train_net import Policy_network
from rl.cleanup import cleanup_uploaded_epoch, digest
from rl.game import RESIGN
from rl.train import main, rollout, _upload_completed_epoch


class CleanupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / 'run'
        self.source = self.root / 'source.pth'
        model = Policy_network(size=2, num_blocks=0)
        with torch.no_grad():
            model.network[-1].bias[RESIGN] = 100
        torch.save(model.network.state_dict(), self.source)

    def generate(self, *, epochs=1, skipped=False, cleanup=False):
        calls = [0]
        def game(model, env, opponent, learner_color, temperature, sampler):
            calls[0] += 1
            if skipped and calls[0] == 1:
                state, mask = env.observe(), env.legal_mask()
                sampler.consider(state, env.game.board.board, env.moves, env.player)
                env.step(0); env.step(1)
                return [(state, mask, 0, 1)]
            return rollout(model, env, opponent, learner_color, temperature, sampler)
        args = ['--output', str(self.output), '--checkpoint', str(self.source),
                '--opponent-mode', 'self', '--epochs', str(epochs), '--updates-per-epoch', '1']
        args += ['--max-moves', '2'] if skipped else []
        args += ['--cleanup-uploaded'] if cleanup else []
        with patch('rl.train.resolve_checkpoint', return_value=(str(self.source),
                  dict(kind='local', path=str(self.source), identity='sha256:' + digest(self.source)))), \
             patch('rl.train.rollout', side_effect=game), \
             patch('rl.train.upload_epoch_value'), patch('rl.train.upload_training'):
            main(args)
        self.run_id = json.loads((self.output/'run.json').read_text())['run_id']
        self.epoch = self.output/'epochs'/'epoch-000001'

    def clean(self):
        return cleanup_uploaded_epoch(self.output, self.epoch, self.run_id)

    def test_both_uploads_required_and_failed_upload_keeps_files(self):
        self.generate()
        (self.epoch/'uploads.json').write_text(json.dumps(dict(value=True, model=False)))
        with self.assertRaises(ValueError): self.clean()
        self.assertTrue((self.epoch/'policy.pth').exists())
        with patch('rl.train.upload_training', side_effect=ConnectionError('offline')):
            with self.assertRaises(ConnectionError):
                _upload_completed_epoch(self.output, self.root, self.run_id, self.epoch)
        self.assertFalse((self.epoch/'cleanup.json').exists())
        self.assertTrue((self.output/'games'/'episode-00000001'/'board.png').exists())

    def test_uploaded_copies_removed_latest_source_and_receipts_preserved(self):
        self.generate()
        last_hash = digest(self.output/'last.pth')
        (self.epoch/'my-notes.txt').write_text('keep')
        receipt = self.clean()
        self.assertEqual(receipt['state'], 'complete')
        self.assertEqual(digest(self.output/'last.pth'), last_hash)
        self.assertTrue(self.source.exists())
        self.assertFalse((self.output/'initial.pth').exists())
        self.assertTrue((self.output/'code'/'rl'/'train.py').exists())
        self.assertTrue((self.epoch/'my-notes.txt').exists())
        for name in ('policy.pth','value.npz','metadata.json','boards.zip'):
            self.assertFalse((self.epoch/name).exists())
        for name in ('ready.json','uploads.json','cleanup.json'):
            self.assertTrue((self.epoch/name).exists())
        self.assertFalse((self.output/'games'/'episode-00000001').exists())
        self.clean()  # Idempotent.
        with patch('rl.train.upload_training') as model, patch('rl.train.upload_epoch_value') as value:
            main(['--output',str(self.output),'--upload-only'])
            model.assert_not_called(); value.assert_not_called()

    def test_skipped_unuploaded_encoded_position_is_retained(self):
        self.generate(skipped=True)
        receipt = self.clean()
        self.assertEqual(receipt['retained_positions'], 1)
        skipped = self.output/'games'/'episode-00000001'
        self.assertTrue((skipped/'position.npz').exists())
        self.assertFalse((skipped/'board.png').exists())
        self.assertFalse((skipped/'result.json').exists())
        self.assertFalse((self.output/'games'/'episode-00000002').exists())

    def test_interrupted_deletion_is_resumable_without_upload_or_checkpoint_loss(self):
        self.generate()
        original = Path.unlink
        def interrupted(path, *args, **kwargs):
            if path == self.epoch/'boards.zip': raise OSError('simulated interruption')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'unlink', interrupted):
            with self.assertRaises(OSError): self.clean()
        self.assertEqual(json.loads((self.epoch/'cleanup.json').read_text())['state'], 'deleting')
        with patch('rl.train.upload_training') as model, patch('rl.train.upload_epoch_value') as value:
            main(['--output',str(self.output),'--upload-only'])
            model.assert_not_called(); value.assert_not_called()
        self.assertTrue((self.output/'last.pth').exists())
        self.assertEqual(json.loads((self.epoch/'cleanup.json').read_text())['state'], 'complete')

    def test_corrupt_latest_or_modified_local_board_prevents_deletion(self):
        self.generate()
        last = self.output/'last.pth'
        original = last.read_bytes(); last.write_bytes(b'damaged')
        with self.assertRaises(ValueError): self.clean()
        self.assertTrue((self.epoch/'policy.pth').exists())
        last.write_bytes(original)
        (self.output/'games'/'episode-00000001'/'board.png').write_bytes(b'changed after upload')
        with self.assertRaises(ValueError): self.clean()
        self.assertFalse((self.epoch/'cleanup.json').exists())
        self.assertTrue((self.epoch/'policy.pth').exists())

    def test_symlink_outside_run_is_never_followed_or_removed(self):
        self.generate()
        outside = self.root/'keep.npz'; outside.write_bytes(b'private')
        target = self.output/'games'/'episode-00000001'/'position.npz'
        target.unlink(); target.symlink_to(outside)
        with self.assertRaises(ValueError): self.clean()
        self.assertEqual(outside.read_bytes(), b'private')
        self.assertTrue(target.is_symlink())
        self.assertTrue((self.epoch/'policy.pth').exists())

    def test_changed_position_is_not_deleted_as_if_backed_up(self):
        self.generate()
        import numpy as np
        position = self.output/'games'/'episode-00000001'/'position.npz'
        with np.load(position, allow_pickle=False) as data:
            arrays = {key:data[key].copy() for key in data.files}
        arrays['encoded_state'][0,0,0] += 1
        np.savez_compressed(position, **arrays)
        with self.assertRaises(ValueError): self.clean()
        self.assertTrue(position.exists())
        self.assertTrue((self.epoch/'policy.pth').exists())

    def test_receipt_cannot_escape_run_with_a_game_path(self):
        self.generate()
        ready = json.loads((self.epoch/'ready.json').read_text())
        (self.epoch/'cleanup.json').write_text(json.dumps(dict(
            run_id=self.run_id, epoch=1, sha256=ready['sha256'], state='deleting',
            games=[dict(episode='../source',files={})], retained_positions=0)))
        with self.assertRaises(ValueError): self.clean()
        self.assertTrue(self.source.exists())
        self.assertTrue((self.epoch/'policy.pth').exists())

    def test_cleanup_is_applied_per_epoch_during_training(self):
        self.generate(epochs=2, cleanup=True)
        for epoch in (1,2):
            directory = self.output/'epochs'/f'epoch-{epoch:06d}'
            self.assertEqual(json.loads((directory/'cleanup.json').read_text())['state'], 'complete')
            self.assertFalse((directory/'policy.pth').exists())
        checkpoint = torch.load(self.output/'last.pth', map_location='cpu', weights_only=True)
        self.assertEqual(checkpoint['epoch'], 2)
        self.assertEqual(checkpoint['total_updates'], 2)

    def test_failed_retry_of_later_epoch_never_rolls_latest_back(self):
        self.generate(epochs=2)
        for directory in (self.output/'epochs').glob('epoch-*'):
            (directory/'uploads.json').write_text('{}')
        last_hash = digest(self.output/'last.pth')
        with patch('rl.train.upload_epoch_value'), \
             patch('rl.train.upload_training', side_effect=[None,ConnectionError('offline')]):
            with self.assertRaises(ConnectionError):
                main(['--output',str(self.output),'--upload-only'])
        self.assertEqual(digest(self.output/'last.pth'), last_hash)

    def test_cleanup_cannot_be_combined_with_no_upload(self):
        with self.assertRaises(SystemExit):
            main(['--output',str(self.output),'--no-upload','--cleanup-uploaded'])
        self.assertFalse(self.output.exists())


if __name__ == '__main__': unittest.main()
