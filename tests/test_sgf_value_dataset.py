"""Offline fixtures only: no real SGF scan, training or Hugging Face traffic."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from sgfmill import sgf

from sgf_value_dataset import (TRANSFORMS, export_dataset, game_info, sample_game,
                               split_for, symmetries, upload_dataset)

GAME = b'(;GM[1]FF[4]SZ[19]KM[6.5]RE[B+R];B[dd];W[pp];B[pd];W[dp])'


class SgfValueDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base/'sgfs'; self.root.mkdir()
        self.output = self.base/'export'

    def export(self):
        return export_dataset(self.root,self.output,games_per_chunk=1,seed=42)

    def test_eight_unique_maps_transform_all_planes_and_include_transpose(self):
        x = np.arange(8*19*19,dtype=np.int16).reshape(8,19,19)
        augmented = symmetries(x)
        self.assertEqual(augmented.shape,(8,8,19,19))
        self.assertEqual(len({a.tobytes() for a in augmented}),8)
        np.testing.assert_array_equal(augmented[0],x)
        np.testing.assert_array_equal(augmented[4],x.swapaxes(-2,-1))
        # Includes a left-right reflection, not only rotations.
        self.assertTrue(any(np.array_equal(a,x[...,::-1]) for a in augmented))
        for a in augmented:
            for plane in range(8):
                np.testing.assert_array_equal(np.sort(a[plane].ravel()),np.sort(x[plane].ravel()))

    def test_collection_duplicates_skip_and_eight_samples_per_game(self):
        (self.root/'a.sgf').write_bytes(GAME)
        (self.root/'duplicate.SGF').write_bytes(GAME.replace(b'RE[B+R]',b'RE[B+R]C[comment]'))
        (self.root/'collection.sgf').write_bytes(
            b'(;GM[1]FF[4]SZ[19]RE[W+2.5];B[cc];W[qq])'
            b'(;GM[1]FF[4]SZ[19];B[dd])'
            b'(;GM[1]FF[4]SZ[19]HA[2]AB[dd][pp]RE[B+R];W[dp])')
        manifest = self.export()
        self.assertEqual(manifest['stats']['accepted_games'],2)
        self.assertEqual(manifest['stats']['duplicate_games'],1)
        self.assertEqual(manifest['stats']['skipped_games'],2)
        self.assertEqual(manifest['stats']['samples'],16)
        split_ids = {'train':set(),'validation':set()}
        for row in manifest['chunks']:
            with np.load(self.output/row['filename'],allow_pickle=False) as data:
                self.assertEqual(data['states'].shape,(8,8,19,19))
                self.assertEqual(len(set(data['game_ids'])),1)
                self.assertEqual(len(set(data['results'])),1)
                self.assertLess(data['move_indices'][0],4)
                np.testing.assert_array_equal(data['transform_ids'],np.arange(8))
                split_ids[row['split']].update(data['game_ids'])
        self.assertFalse(split_ids['train'] & split_ids['validation'])
        self.assertEqual(len(TRANSFORMS),8)

    def test_sample_reuses_existing_encoding_and_is_reproducible(self):
        from sgf_loader import sgf_loader
        game=sgf.Sgf_game.from_bytes(GAME);info=game_info(game)
        state,index,player=sample_game(game,info,self.base/'temp.sgf',42)
        loader=sgf_loader(str(self.base/'temp.sgf'));loader.load()
        np.testing.assert_array_equal(state,loader.states[index])
        self.assertLess(index,4) # Synthetic resignation is index 4, excluded.
        self.assertIn(player,[-1,1])
        a,i,p=sample_game(game,info,self.base/'temp.sgf',42)
        np.testing.assert_array_equal(a,state);self.assertEqual(i,index)
        self.assertEqual(split_for(info['game_id'],42,.2),split_for(info['game_id'],42,.2))

    def test_later_illegal_move_rejects_entire_game(self):
        (self.root/'bad.sgf').write_bytes(b'(;SZ[19]RE[B+R];B[dd];W[dd])')
        with self.assertRaisesRegex(ValueError,'No usable'):
            self.export()
        self.assertFalse((self.output/'manifest.json').exists())
        self.assertTrue((self.output/'incomplete.json').exists())
        self.assertEqual(json.loads((self.output/'incomplete.json').read_text())['stats']['accepted_games'],0)

    def test_upload_acknowledgements_retry_and_completion_marker(self):
        (self.root/'a.sgf').write_bytes(GAME);self.export()
        api=Mock()
        api.create_commit.side_effect=[RuntimeError('offline')]
        with self.assertRaisesRegex(RuntimeError,'offline'):
            upload_dataset(self.output,api=api)
        self.assertTrue(list((self.output/'data').rglob('*.npz')))
        api=Mock();upload_dataset(self.output,api=api)
        self.assertEqual(api.create_commit.call_count,2)
        final=api.create_commit.call_args.kwargs['operations']
        self.assertTrue(any(o.path_in_repo.endswith('/manifest.json') for o in final))
        calls=api.create_commit.call_count
        upload_dataset(self.output,api=api)
        self.assertEqual(api.create_commit.call_count,calls)
        self.assertEqual(json.loads((self.output/'uploads.json').read_text())['repo_id'],'Jycccc111/Go_Value_Dataset')

    def test_game_groups_never_cross_splits_and_labels_survive(self):
        black=GAME
        white=b'(;GM[1]FF[4]SZ[19]RE[W+2.5];B[cc];W[qq])'
        (self.root/'black.sgf').write_bytes(black)
        (self.root/'white.sgf').write_bytes(white)
        ids=[game_info(sgf.Sgf_game.from_bytes(raw))['game_id'] for raw in (black,white)]
        seed=next(seed for seed in range(1000) if split_for(ids[0],seed,.2)!=split_for(ids[1],seed,.2))
        manifest=export_dataset(self.root,self.output,games_per_chunk=1,seed=seed)
        self.assertEqual(manifest['stats']['train_games'],1)
        self.assertEqual(manifest['stats']['validation_games'],1)
        labels={}
        for row in manifest['chunks']:
            with np.load(self.output/row['filename'],allow_pickle=False) as data:
                key=str(data['game_ids'][0]); labels[key]=data['results'].tolist()
                self.assertEqual(len(set(data['game_ids'])),1)
        self.assertEqual(labels[ids[0]],[1]*8)
        self.assertEqual(labels[ids[1]],[0]*8)

    def test_retry_final_manifest_does_not_reupload_acknowledged_chunks(self):
        (self.root/'a.sgf').write_bytes(GAME);self.export()
        api=Mock();api.create_commit.side_effect=[None,RuntimeError('final commit failed')]
        with self.assertRaisesRegex(RuntimeError,'final commit'):
            upload_dataset(self.output,api=api)
        self.assertEqual(len(json.loads((self.output/'uploads.json').read_text())['chunks']),1)
        api=Mock();upload_dataset(self.output,api=api)
        self.assertEqual(api.create_commit.call_count,1)
        self.assertTrue(any(op.path_in_repo.endswith('/manifest.json')
                            for op in api.create_commit.call_args.kwargs['operations']))

    def test_modified_payload_never_uploads(self):
        (self.root/'a.sgf').write_bytes(GAME);manifest=self.export()
        (self.output/manifest['chunks'][0]['filename']).write_bytes(b'damaged')
        api=Mock()
        with self.assertRaisesRegex(ValueError,'Changed chunk'):
            upload_dataset(self.output,api=api)
        api.create_repo.assert_not_called()


if __name__=='__main__': unittest.main()
