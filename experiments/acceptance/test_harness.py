"""Contract tests for the fail-closed #40 preflight."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location('pwm_acceptance_harness', Path(__file__).with_name('harness.py'))
harness = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(harness)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


class PreflightTests(unittest.TestCase):
    def test_missing_runs_fail_closed_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = write(root / 'config.json', {'schema': 'pwm.acceptance-config.v1',
                'inputs': {name: {} for name in harness.INPUTS}})
            before = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            report = harness.evaluate(config)
            self.assertFalse(report['passed'])
            self.assertEqual(set(report['input_matrix']), set(harness.INPUTS))
            self.assertTrue(all(not row['checks']['pipeline'] for row in report['input_matrix'].values()))
            self.assertEqual(before, {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_each_input_uses_its_own_pipeline_checker_and_scene_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actions = write(root / 'actions.json', {'actions': [
                {'move': {'forward': 1}, 'look_delta_deg': [0, 0], 'jump': False, 'dt_s': .1}]})
            seen = []
            def fake_checker(script, arguments, **kwargs):
                seen.append((script, tuple(arguments)))
                return {'passed': True}
            with patch.object(harness, 'run_checker', side_effect=fake_checker):
                for name, (_, scene_rel, replay_rel) in harness.PIPELINES.items():
                    run = root / name
                    scene = write(run / scene_rel, {'trusted_extent': {'source': 'fixture',
                        'area_m2': 1, 'polygon_xz_m': [[0, 0], [1, 0], [1, 1]]}})
                    replay_root = run / replay_rel if replay_rel else root / 'multi-controller' / 'replay.json'
                    write(replay_root, {'actions_sha256': harness.sha(actions),
                        'scene_sha256': harness.sha(scene), 'steps': []})
                    obj = write(root / (name + '-object') / 'replay.json', {
                        'actions_sha256': harness.sha(actions), 'scene_sha256': harness.sha(scene), 'steps': []})
                    v2v = root / (name + '-v2v')
                    write(v2v / 'action_timeline.json', {'actions_sha256': harness.sha(actions),
                        'scene_sha256': harness.sha(scene)})
                    if name == 'video':
                        write(run / 'source.json', {'semantic_actions_sha256': harness.sha(actions)})
                    row = harness._check_input(name, {'pipeline': str(run),
                        'controller': str(replay_root.parent) if name == 'multi' else None,
                        'object': str(obj.parent), 'v2v': str(v2v), 'actions': str(actions)},
                        root, 10)
                    self.assertTrue(row['checks']['scene_action_links'], name)
                    self.assertEqual(row['semantic_action_class'], 'pwm.first-person-semantic-actions.v1')
            scripts = [item[0] for item in seen if item[0] in {
                'experiments/indoor_static/single_input.py',
                'experiments/indoor_static/run.py', 'experiments/first_person/video.py'}]
            self.assertEqual(scripts, [harness.PIPELINES[name][0] for name in harness.INPUTS])
            self.assertTrue(any(str(root / 'single' / 'scene-chain' / 'scene' / 'scene.json') in
                map(str, args) for script, args in seen if script.endswith('edenlive_online_check.py')))

    def test_human_queue_only_lists_verified_generated_model_video(self):
        report = {'input_matrix': {
            'single': {'generated_video': {'path': '/run/model/final.mp4', 'sha256': 'abc'}},
            'multi': {'generated_video': None}, 'video': {'generated_video': None}}}
        with patch.object(harness, 'evaluate', return_value=report):
            queue = harness.review_queue('unused.json')
        self.assertFalse(queue['auto_pass_allowed'])
        self.assertEqual(queue['items'], [{'input': 'single',
            'video_path': '/run/model/final.mp4', 'video_sha256': 'abc'}])

    def test_first_step_object_push_counts_as_contact_displacement(self):
        object_replay = {'object': {'pose': {'position_m': [0, 0, 0]}},
            'steps': [{'contact': {'type': 'player_object_contact'},
                       'object': {'pose': {'position_m': [0.1, 0, 0]}}}]}
        behavior = harness._replay_behavior({'steps': []}, object_replay, 0)
        self.assertTrue(behavior['object_contact_displacement'])

    def test_source_manifest_follows_each_route_stage_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chain_paths = {'single': 'scene-chain/chain.json', 'multi': 'chain.json',
                           'video': 'reconstruction/chain.json'}
            for name, relative in chain_paths.items():
                pipeline = root / name
                chain_path = pipeline / relative
                observations = root / (name + '-observations')
                observations.mkdir()
                manifest = write(observations / 'manifest.json', {'frames': []})
                write(chain_path, {'inputs': {'observation_directory': str(observations)}})
                self.assertEqual(harness._source_manifest(name, pipeline), manifest)
            broken = root / 'missing'
            self.assertIsNone(harness._source_manifest('single', broken))

    def test_object_run_binding_requires_exact_directory_and_artifact_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            object_run = root / 'object-run'
            replay = write(object_run / 'replay.json', {'steps': []})
            manifest = write(object_run / 'manifest.json', {'outputs_sha256': {}})
            binding = {'path': str(object_run.resolve()),
                       'replay_sha256': harness.sha(replay),
                       'manifest_sha256': harness.sha(manifest)}
            self.assertTrue(harness._object_run_binding_matches(object_run, binding))
            changed_path = dict(binding, path=str((root / 'other-object-run').resolve()))
            self.assertFalse(harness._object_run_binding_matches(object_run, changed_path))
            changed_replay_hash = dict(binding, replay_sha256='0' * 64)
            self.assertFalse(harness._object_run_binding_matches(object_run, changed_replay_hash))
            replay.write_text('{"steps":[1]}')
            self.assertFalse(harness._object_run_binding_matches(object_run, binding))

    def test_first_frame_must_be_the_source_manifest_anchor_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipeline = root / 'single'
            source = root / 'observations'
            frame = write(source / 'anchor.ppm', {'fixture': 'source-frame'})
            write(source / 'manifest.json', {'frames': [{'file': 'anchor.ppm',
                'sha256': harness.sha(frame)}]})
            write(pipeline / 'scene-chain' / 'chain.json',
                  {'inputs': {'observation_directory': str(source)}})
            scene = {'evidence': {'anchor_view': 'anchor.ppm'}}
            anchor = harness._source_anchor('single', pipeline, scene)
            self.assertEqual(anchor, frame.resolve())
            ledger = {'first_frame_path': str(frame.resolve()),
                      'first_frame_sha256': harness.sha(frame)}
            self.assertTrue(harness._first_frame_matches(root / 'v2v', ledger, anchor))
            duplicate = write(root / 'copy.ppm', {'fixture': 'source-frame'})
            ledger['first_frame_path'] = str(duplicate.resolve())
            self.assertFalse(harness._first_frame_matches(root / 'v2v', ledger, anchor))
            ledger.update(first_frame_path=str(frame.resolve()), first_frame_sha256='0' * 64)
            self.assertFalse(harness._first_frame_matches(root / 'v2v', ledger, anchor))

    def test_nonapplicable_route_still_meets_geometry_and_counts_for_coverage(self):
        thresholds = {'minimum_doorway_sample_passability_fraction': 1}
        report = {'valid': True, 'metrics': {
            'supported_route_fraction': .9,
            'doorway_sample_passability_fraction': .2,
            'fixed_column_in_trusted_extent': False,
            'fixed_column_blocked_by_wall': None}}
        self.assertEqual(harness._heldout_checks(report, thresholds, False, .8),
                         (True, True, False))
        matrix = {name: {'checks': {'held_out_doorway_and_column': name == 'single',
                                   'held_out_geometry_thresholds': True}}
                  for name in harness.INPUTS}
        policy = {'landmark_applicability': {'single': True, 'multi': False, 'video': False},
                  'minimum_landmark_routes': 1}
        passed, detail = harness._landmark_coverage(matrix, policy)
        self.assertTrue(passed)
        self.assertEqual(detail['declared_routes'], ['single'])

    def test_missing_policy_and_required_route_miss_fail_closed(self):
        matrix = {name: {'checks': {'held_out_doorway_and_column': True,
                                   'held_out_geometry_thresholds': True}}
                  for name in harness.INPUTS}
        self.assertFalse(harness._landmark_coverage(matrix, {})[0])
        policy = {'landmark_applicability': {'single': True, 'multi': False, 'video': False},
                  'minimum_landmark_routes': 1}
        matrix['single']['checks']['held_out_doorway_and_column'] = False
        self.assertFalse(harness._landmark_coverage(matrix, policy)[0])
        self.assertEqual(harness._heldout_checks({'valid': False, 'metrics': {}}, {
            'minimum_doorway_sample_passability_fraction': 1}, False, .8),
            (False, False, None))

    def test_required_landmarks_and_geometry_thresholds_fail_when_missed(self):
        thresholds = {'minimum_doorway_sample_passability_fraction': 1}
        missed = {'valid': True, 'metrics': {
            'supported_route_fraction': .79,
            'doorway_sample_passability_fraction': 1,
            'fixed_column_in_trusted_extent': True,
            'fixed_column_blocked_by_wall': True}}
        self.assertEqual(harness._heldout_checks(missed, thresholds, True, .8),
                         (True, False, True))
        missed['metrics']['supported_route_fraction'] = .9
        missed['metrics']['fixed_column_in_trusted_extent'] = False
        self.assertEqual(harness._heldout_checks(missed, thresholds, True, .8),
                         (False, True, False))
        self.assertEqual(harness._heldout_checks(missed, thresholds, True, None),
                         (False, False, False))

    def test_supported_route_thresholds_require_exact_finite_per_route_values(self):
        valid = {'minimum_supported_route_fraction': {
            'single': .5, 'multi': .8, 'video': .9}}
        self.assertTrue(harness._route_support_thresholds_valid(valid))
        for invalid in (
            {'minimum_supported_route_fraction': {'single': 0, 'multi': .8}},
            {'minimum_supported_route_fraction': {'single': 0, 'multi': .8,
                                                   'video': None}},
            {'minimum_supported_route_fraction': {'single': True, 'multi': .8,
                                                   'video': .9}},
        ):
            self.assertFalse(harness._route_support_thresholds_valid(invalid))

    def test_development_sample_hash_freezes_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / 'development.json'
            sample.write_text('{"sample":"frozen"}')
            thresholds = {'schema': 'pwm.acceptance-thresholds.v1',
                          'frozen_from_sha256': harness.sha(sample)}
            self.assertTrue(harness._thresholds_frozen(thresholds, sample))
            thresholds['frozen_from_sha256'] = '0' * 64
            self.assertFalse(harness._thresholds_frozen(thresholds, sample))


if __name__ == '__main__':
    unittest.main()
