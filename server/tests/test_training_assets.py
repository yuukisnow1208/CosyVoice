"""Unit tests for persistent training-asset registry helpers."""
import os
import sys
import tempfile
import unittest

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

import training_ops as tp  # noqa: E402


def _touch(path, data='x'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(data)
    return path


class TrainingAssetRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.environ.get('COSYVOICE_USER_DIR')
        os.environ['COSYVOICE_USER_DIR'] = self.tmp.name

    def tearDown(self):
        if self.old is None:
            os.environ.pop('COSYVOICE_USER_DIR', None)
        else:
            os.environ['COSYVOICE_USER_DIR'] = self.old
        self.tmp.cleanup()

    def test_record_and_describe_cosy_profile(self):
        art = os.path.join(self.tmp.name, 'training', 'cosyvoice', 'exp-aaaa1111bbbb', 'artifacts')
        llm = _touch(os.path.join(art, 'llm.pt'), 'llm')
        flow = _touch(os.path.join(art, 'flow.pt'), 'flow')
        hift = _touch(os.path.join(art, 'hift.pt'), 'hift')
        job = {
            'id': 'aaaa1111bbbb', 'state': 'done', 'exp_name': 'exp',
            'artifacts': {'llm': llm, 'flow': flow, 'hifigan': hift},
            'created_at': 10.0, 'finished_at': 20.0,
        }
        tp.record_asset('cosyvoice', job)
        assets = tp.list_assets('cosyvoice')
        self.assertEqual(len(assets), 1)
        a = assets[0]
        self.assertEqual(a['id'], 'aaaa1111bbbb')
        self.assertEqual(a['targets'], ['llm', 'flow', 'hifigan'])
        self.assertTrue(a['ready'])
        self.assertFalse(a['partial'])
        self.assertEqual(a['missing'], [])

    def test_partial_when_one_artifact_missing(self):
        art = os.path.join(self.tmp.name, 'training', 'cosyvoice', 'x-cccc2222dddd', 'artifacts')
        llm = _touch(os.path.join(art, 'llm.pt'), 'llm')
        flow = _touch(os.path.join(art, 'flow.pt'), 'flow')
        job = {'id': 'cccc2222dddd', 'state': 'done', 'artifacts': {'llm': llm, 'flow': flow}}
        tp.record_asset('cosyvoice', job)
        os.remove(llm)
        a = tp.list_assets('cosyvoice')[0]
        self.assertFalse(a['ready'])
        self.assertTrue(a['partial'])
        self.assertEqual(a['missing'], ['llm'])

    def test_gsv_and_vox_assets(self):
        gpt = _touch(os.path.join(self.tmp.name, 'gpt.ckpt'))
        sovits = _touch(os.path.join(self.tmp.name, 'sv.pth'))
        tp.record_asset('gsv5', {
            'id': 'gsv123', 'state': 'done', 'exp_name': 'g', 'variant': 'v5turbo',
            'finished_at': 5.0,
            'artifacts': {'gpt': gpt, 'sovits': sovits},
        })
        lora = os.path.join(self.tmp.name, 'lora')
        _touch(os.path.join(lora, 'lora_config.json'), '{}')
        _touch(os.path.join(lora, 'lora_weights.safetensors'), 'w')
        tp.record_asset('voxcpm', {
            'id': 'vox123', 'state': 'done', 'exp_name': 'v', 'finished_at': 6.0,
            'artifacts': {'lora': lora},
        })
        g = tp.list_assets('gsv5')[0]
        self.assertTrue(g['ready'])
        self.assertEqual(g['variant'], 'v5turbo')
        v = tp.list_assets('voxcpm')[0]
        self.assertTrue(v['ready'])
        self.assertEqual(v['targets'], [])

    def test_legacy_backfill_and_model_dir_llm(self):
        exp = os.path.join(self.tmp.name, 'training', 'cosyvoice', 'old-exp-deadbeef0001')
        _touch(os.path.join(exp, 'artifacts', 'flow.pt'), 'flow')
        vox = os.path.join(self.tmp.name, 'training', 'voxcpm', 'v-old-1234abcd5678')
        _touch(os.path.join(vox, 'latest', 'lora_config.json'), '{}')
        _touch(os.path.join(vox, 'latest', 'lora_weights.safetensors'), 'w')
        model_dir = os.path.join(self.tmp.name, 'model')
        _touch(os.path.join(model_dir, 'llm.trained-ffff9999eeee.pt'), 'llm')
        assets = tp.list_assets('', model_dir)
        cosy = [a for a in assets if a['engine'] == 'cosyvoice']
        self.assertEqual(len(cosy), 2)
        self.assertTrue(any(a['targets'] == ['flow'] for a in cosy))
        llm_asset = next(a for a in cosy if a['id'] == 'llm-ffff9999eeee')
        self.assertTrue(llm_asset['ready'])
        self.assertEqual(llm_asset['resolved_files']['llm'], os.path.join(model_dir, 'llm.trained-ffff9999eeee.pt'))
        vox_assets = [a for a in assets if a['engine'] == 'voxcpm']
        self.assertEqual(len(vox_assets), 1)
        self.assertTrue(vox_assets[0]['ready'])

    def test_active_state_roundtrip(self):
        tp.set_active_state('cosyvoice', {'asset_id': 'abc', 'targets': ['llm']})
        self.assertEqual(tp.get_active_state('cosyvoice')['asset_id'], 'abc')
        tp.set_active_state('cosyvoice', None)
        self.assertEqual(tp.get_active_state('cosyvoice'), {})

    def test_ignores_incomplete_jobs(self):
        self.assertIsNone(tp.asset_from_job('cosyvoice', {'id': 'x', 'state': 'running', 'artifacts': {}}))
        self.assertIsNone(tp.asset_from_job('cosyvoice', {'id': 'x', 'state': 'done', 'artifacts': {}}))
        self.assertIsNone(tp.asset_from_job('index25', {'id': 'x', 'state': 'done', 'artifacts': {'a': 'b'}}))

    def test_asset_model_keys(self):
        gpt = _touch(os.path.join(self.tmp.name, 'gpt.ckpt'))
        sovits = _touch(os.path.join(self.tmp.name, 'sv.pth'))
        tp.record_asset('gsv5', {
            'id': 'gsvvar', 'state': 'done', 'exp_name': 'g', 'finished_at': 5.0,
            'params': {'variant': 'v5turbo'},
            'artifacts': {'gpt': gpt, 'sovits': sovits},
        })
        lora = os.path.join(self.tmp.name, 'lora2')
        _touch(os.path.join(lora, 'lora_config.json'), '{}')
        _touch(os.path.join(lora, 'lora_weights.safetensors'), 'w')
        tp.record_asset('voxcpm', {
            'id': 'voxkey', 'state': 'done', 'exp_name': 'v', 'finished_at': 6.0,
            'artifacts': {'lora': lora},
        })
        cosy = tp.describe_asset({'engine': 'cosyvoice', 'params': {}})
        self.assertEqual(cosy['base_llm'], 'llm.pt')
        self.assertEqual(cosy['model_key'], 'llm.pt')
        rl = tp.describe_asset({'engine': 'cosyvoice', 'base_llm': 'llm.rl.pt'})
        self.assertEqual(rl['model_key'], 'llm.rl.pt')
        gsv = tp.list_assets('gsv5')[0]
        self.assertEqual(gsv['variant'], 'v5turbo')
        self.assertEqual(gsv['model_key'], 'v5turbo')
        vox = tp.list_assets('voxcpm')[0]
        self.assertEqual(vox['model_key'], 'voxcpm2')
        self.assertEqual(tp.asset_model_key({'engine': 'index25'}), '')
        cosy_llm = _touch(os.path.join(self.tmp.name, 'cosy-llm.pt'), 'llm')
        cosy_job = {
            'id': 'cosykey', 'state': 'done', 'params': {}, 'base_llm': 'llm.pt',
            'artifacts': {'llm': cosy_llm},
        }
        self.assertEqual(tp.asset_model_key(tp.asset_from_job('cosyvoice', cosy_job) or {}), 'llm.pt')


if __name__ == '__main__':
    unittest.main()
