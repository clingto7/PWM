import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.acceptance import run_e2e as e2e


class E2ETests(unittest.TestCase):
    def test_nonempty_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); out = root / 'out'; out.mkdir(); marker = out / 'keep'; marker.write_text('safe')
            with self.assertRaises(ValueError): e2e.run_e2e(root / 'missing.json', out)
            self.assertEqual(marker.read_text(), 'safe')

    def test_missing_preflight_does_not_create_output_root(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); out = root / 'not-created'
            with self.assertRaises(OSError): e2e.run_e2e(root / 'missing-config.json', out)
            self.assertFalse(out.exists())

    def test_missing_observation_manifest_does_not_create_output_root(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); out = root / 'not-created'; obs = root / 'rgb'; obs.mkdir()
            actions = root / 'actions.json'; actions.write_text(json.dumps({'actions': [
                {'move': {}, 'look_delta_deg': [0, 0], 'jump': False, 'dt_s': .1}]}))
            prompt = root / 'prompt'; prompt.write_text('pinned'); yaml = root / 'resolved.yaml'; yaml.write_text('ok')
            dirs = []
            for name in ('weights', 'eden-source', 'ndf', 'physics'):
                p = root / name; p.mkdir(); dirs.append(str(p))
            config = {'schema': e2e.SCHEMA, 'runtime_python': 'python', 'edenlive_python': 'eden-python',
                'edenlive_config': str(yaml), 'prompt_file': str(prompt), 'sam2_weights': dirs[0],
                'edenlive_pythonpath_source': dirs[1], 'edenlive_pythonpath_nvdiffrast': dirs[2],
                'pwm_physics_site_packages': dirs[3], 'routes': {name: {'observations': str(obs),
                'actions': str(actions)} for name in e2e.ROUTES}}
            path = root / 'config.json'; path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'observations need directory and manifest.json'):
                e2e.run_e2e(path, out)
            self.assertFalse(out.exists())

    def test_source_anchor_derived_and_hash_checked(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td); obs = d / 'rgb'; obs.mkdir(); frame = obs / 'f.png'; frame.write_bytes(b'rgb')
            (obs / 'manifest.json').write_text(json.dumps({'schema': 'pwm.rgb-observation.v1',
                'frames': [{'file': frame.name, 'sha256': e2e.sha(frame)}]}))
            pipe = d / 'pipe'; (pipe / 'scene-chain/scene').mkdir(parents=True)
            chain = {'inputs': {'observation_directory': str(obs)}}
            (pipe / 'scene-chain/chain.json').write_text(json.dumps(chain))
            scene = pipe / 'scene-chain/scene/scene.json'
            # The current #32 scene schema records the anchor name, while the
            # observation manifest owns the source frame digest.
            scene.write_text(json.dumps({'evidence': {'anchor_view': 'f.png'}}))
            self.assertEqual(e2e.source_anchor('single', pipe, scene), frame)
            (obs / 'manifest.json').write_text(json.dumps({'schema': 'pwm.rgb-observation.v1',
                'frames': [{'file': frame.name, 'sha256': '0' * 64}]}))
            with self.assertRaises(ValueError): e2e.source_anchor('single', pipe, scene)
            (obs / 'manifest.json').write_text(json.dumps({'schema': 'pwm.rgb-observation.v1',
                'frames': [{'file': frame.name, 'sha256': e2e.sha(frame)}]}))
            frame.write_bytes(b'changed')
            with self.assertRaises(ValueError): e2e.source_anchor('single', pipe, scene)

    def test_routes_continue_after_independent_failure(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td); config_path = d / 'config.json'; out = d / 'out'
            for name in e2e.ROUTES:
                obs = d / name; obs.mkdir(); (obs / 'frame.png').write_bytes(name.encode())
                (obs / 'manifest.json').write_text(json.dumps({'schema': 'pwm.rgb-observation.v1',
                    'frames': [{'file': 'frame.png', 'sha256': e2e.sha(obs / 'frame.png')}]}))
                act = d / f'{name}.json'; act.write_text(json.dumps({'actions': [{'move': {}, 'look_delta_deg': [0, 0], 'jump': False, 'dt_s': .1}]}))
            prompt = d / 'prompt'; prompt.write_text('pinned')
            yaml = d / 'eden.yaml'; yaml.write_text('resolved: true')
            weights = d / 'weights'; weights.mkdir(); (weights / 'model.safetensors').write_bytes(b'weights')
            env_dirs = []
            for name in ('eden-source', 'ndf-target', 'physics-site'):
                path = d / name; path.mkdir(); env_dirs.append(str(path))
            config = {'schema': e2e.SCHEMA, 'runtime_python': 'python', 'edenlive_python': 'eden-python',
                      'edenlive_config': str(yaml), 'prompt_file': str(prompt), 'sam2_weights': str(weights),
                      'edenlive_pythonpath_source': env_dirs[0], 'edenlive_pythonpath_nvdiffrast': env_dirs[1],
                      'pwm_physics_site_packages': env_dirs[2],
                      'routes': {n: {'observations': str(d / n), 'actions': str(d / f'{n}.json')} for n in e2e.ROUTES}}
            config_path.write_text(json.dumps(config))
            calls = []
            def fake_run(argv, python=e2e.sys.executable, timeout=3600, env=None):
                args = [str(x) for x in argv]; calls.append(args)
                # Fail just the multi pipeline. Other routes still dispatch their pipeline stages.
                if 'indoor_static/run.py' in ' '.join(args): return 4, '', 'synthetic failure', .01
                return 0, '{"passed": true}', '', .01
            with patch.object(e2e, 'run', side_effect=fake_run):
                manifest = e2e.run_e2e(config_path, out)
            self.assertEqual(set(manifest['routes']), {'single', 'multi', 'video'})
            self.assertEqual(manifest['routes']['multi']['stages'][0]['exit_code'], 4)
            self.assertTrue(any('single_input.py' in ' '.join(c) for c in calls))
            self.assertTrue(any('video.py' in ' '.join(c) for c in calls))
            self.assertEqual(manifest['routes']['multi']['status'], 'failed')

    def test_invalid_checker_report_is_not_passed(self):
        result = e2e.checker_record((0, '{"passed": false}', '', .01))
        self.assertFalse(result['passed'])

    def test_invalid_pipeline_checker_report_stops_route(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); obs = root / 'rgb'; obs.mkdir(); actions = root / 'actions.json'
            actions.write_text(json.dumps({'actions': [{'move': {}, 'look_delta_deg': [0, 0], 'jump': False, 'dt_s': .1}]}))
            config = {'_base': root}
            def fake_run(argv, python=e2e.sys.executable, timeout=3600, env=None):
                if 'check' in [str(x) for x in argv]: return 0, '{"passed": false}', '', .01
                return 0, '{}', '', .01
            with patch.object(e2e, 'run', side_effect=fake_run):
                record = e2e.execute_route('single', {'observations': str(obs), 'actions': str(actions)},
                                           root / 'out', config, 'python', 'eden-python', {})
            self.assertEqual(record['failed_stage'], 'pipeline')
            self.assertEqual(len(record['stages']), 1)
            self.assertFalse(record['stages'][0]['checker']['passed'])

    def test_complete_route_requires_exact_stages_and_failure_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = {'schema': e2e.SCHEMA, 'input_hashes': {}, 'source_hashes': {},
                'routes': {'single': {'status': 'complete', 'stages': []}, 'multi': {'status': 'failed',
                    'failed_stage': 'controller', 'stages': [{'name': 'pipeline'}]}, 'video': {'status': 'failed',
                    'failed_stage': 'preflight', 'stages': []}}}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'complete route has invalid stage sequence'):
                e2e.check_output(root)
            manifest['routes']['single'] = {'status': 'failed', 'failed_stage': 'preflight', 'stages': [], 'error': 'bad input'}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'failed route is not a valid stage prefix'):
                e2e.check_output(root)

    def test_check_refuses_unpinned_checker_command(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); stage_dir = root / 'single/pipeline'; stage_dir.mkdir(parents=True)
            config = root / 'config.json'
            config.write_text(json.dumps({'schema': e2e.SCHEMA, 'runtime_python': 'python',
                'edenlive_python': 'eden-python', 'routes': {'single': {'actions': 'actions.json'}}}))
            failed = {'status': 'failed', 'failed_stage': 'preflight', 'stages': [], 'error': 'missing input'}
            manifest = {'schema': e2e.SCHEMA,
                'input_hashes': {'config': {'path': str(config), 'sha256': e2e.sha(config)}},
                'source_hashes': {}, 'routes': {
                    'single': {'status': 'failed', 'failed_stage': 'pipeline', 'error': 'failed check',
                        'stages': [{'name': 'pipeline', 'output': str(stage_dir), 'output_hashes': {},
                            'exit_code': 0, 'checker': {'passed': False},
                            'checker_argv': ['python', '-c', "print('{\"passed\": true}')"]}]},
                    'multi': failed, 'video': failed}}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'checker command differs from pinned route'):
                e2e.check_output(root)

    def test_check_refuses_tampered_output(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); artifact = root / 'artifact'; artifact.mkdir(); f = artifact / 'data'; f.write_text('original')
            manifest = {'schema': e2e.SCHEMA, 'input_hashes': {}, 'source_hashes': {},
                        'routes': {'single': {'status': 'failed', 'stages': [{'name': 'pipeline', 'output': str(artifact), 'output_hashes': {'data': e2e.sha(f)}, 'exit_code': 0}]}}}
            (root / 'manifest.json').write_text(json.dumps(manifest)); f.write_text('tampered')
            with self.assertRaises(ValueError): e2e.check_output(root)


if __name__ == '__main__': unittest.main()
