#!/usr/bin/env python3
"""Unattended RGB-to-EdenLive acceptance driver for issue #40."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import shutil
from datetime import datetime, timezone
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'pwm.e2e-run.v1'
A800_ASSIGNED_DIR = '/KAIROS_vepfs-2/KAIROS_vepfs/liwenhao/agent/666777'
RESOURCE_TIMEOUT_SECONDS = 10
RESOURCE_OUTPUT_LIMIT = 65536
ROUTES = {
    'single': {'pipeline': ('experiments/indoor_static/single_input.py', 'scene-chain/scene/scene.json', 'scene-chain/chain.json'), 'controller': None},
    'multi': {'pipeline': ('experiments/indoor_static/run.py', 'scene/scene.json', 'chain.json'), 'controller': 'experiments/first_person/controller.py'},
    'video': {'pipeline': ('experiments/first_person/video.py', 'reconstruction/scene/scene.json', 'reconstruction/chain.json'), 'controller': None},
}
OBJECT = 'experiments/indoor_objects/object_physics.py'
EDEN = 'experiments/first_person/edenlive_online.py'
CHECKERS = {'single': [('pipeline', 'experiments/indoor_static/single_input.py')],
            'multi': [('pipeline', 'experiments/indoor_static/run.py'), ('controller', 'experiments/first_person/controller.py')],
            'video': [('pipeline', 'experiments/first_person/video.py')]}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def resolved(base, value):
    p = Path(value).expanduser()
    return (base / p).resolve() if not p.is_absolute() else p.resolve()


def run(argv, python=sys.executable, timeout=3600, env=None):
    start = time.monotonic()
    try:
        p = subprocess.run([str(x) for x in argv], capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, p.stdout, p.stderr[-4000:], time.monotonic() - start
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, '', f'{type(e).__name__}: {e}', time.monotonic() - start


def json_report(path):
    try: return json.loads(Path(path).read_text())
    except (OSError, ValueError): return {}


def source_anchor(route, pipeline, scene_path):
    chain_rel = ROUTES[route]['pipeline'][2]
    chain_path = pipeline / chain_rel
    chain = json_report(chain_path)
    obs = chain.get('inputs', {}).get('observation_directory')
    if not isinstance(obs, str) or not obs: raise ValueError(f'{route}: missing observation_directory in {chain_path}')
    obs_dir = Path(obs)
    if not obs_dir.is_absolute(): obs_dir = (chain_path.parent / obs_dir).resolve()
    obs_manifest = json_report(obs_dir / 'manifest.json')
    if obs_manifest.get('schema') != 'pwm.rgb-observation.v1': raise ValueError(f'{route}: missing or unsupported observation manifest')
    frames = obs_manifest.get('frames')
    if not isinstance(frames, list): raise ValueError(f'{route}: observation manifest has no frames')
    scene = json_report(scene_path)
    evidence = scene.get('evidence', {})
    anchor = evidence.get('anchor_view')
    if not isinstance(anchor, str) or not anchor: raise ValueError(f'{route}: missing scene.evidence.anchor_view')
    # The scene records a source frame name; the verified observation manifest
    # owns its byte digest. Older scene schemas do not repeat that digest.
    candidate = Path(anchor)
    if candidate.is_absolute() or candidate.name != anchor or '..' in candidate.parts:
        raise ValueError(f'{route}: anchor must be a frame name in the source observation directory')
    candidate = obs_dir / anchor
    if not candidate.is_file(): raise ValueError(f'{route}: anchor RGB is missing: {candidate}')
    matches = [f for f in frames if isinstance(f, dict) and f.get('file') == anchor]
    if len(matches) != 1 or not isinstance(matches[0].get('sha256'), str) or sha(candidate) != matches[0]['sha256']:
        raise ValueError(f'{route}: anchor is not the matching frame recorded in observation manifest')
    if evidence.get('anchor_sha256') is not None and evidence['anchor_sha256'] != matches[0]['sha256']:
        raise ValueError(f'{route}: scene anchor RGB hash mismatch')
    return candidate



def resource_command(argv):
    """Run one bounded, read-only host probe without a shell."""
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=RESOURCE_TIMEOUT_SECONDS)
        stdout = result.stdout[:RESOURCE_OUTPUT_LIMIT]
        stderr = result.stderr[:1000]
        return {'status': 'valid' if result.returncode == 0 else 'unavailable',
                'exit_code': result.returncode, 'stdout': stdout, 'stderr': stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'status': 'unavailable', 'stdout': '', 'error': f'{type(exc).__name__}: {exc}'}


def resource_snapshot(label, route=None, stage_name=None):
    """Capture bounded GPU and assigned-storage evidence; never chooses a GPU."""
    stamp = datetime.now(timezone.utc).isoformat()
    smi = shutil.which('nvidia-smi')
    probes = {}
    if smi:
        gpu = resource_command([smi, '--query-gpu=index,name,memory.total,memory.used,utilization.gpu',
                                '--format=csv,noheader,nounits'])
        jobs = resource_command([smi, '--query-compute-apps=pid,process_name,used_memory',
                                 '--format=csv,noheader,nounits'])
    else:
        missing = {'status': 'unavailable', 'stdout': '', 'error': 'nvidia-smi not found on PATH'}
        gpu, jobs = missing.copy(), missing.copy()
    probes['gpu_inventory'] = gpu
    probes['compute_jobs'] = jobs
    assigned = A800_ASSIGNED_DIR
    probes['shared_filesystem'] = resource_command(['df', '-P', '-B1', assigned])
    probes['assigned_directory'] = resource_command(['du', '-s', '-B1', assigned])
    parsed = {'gpu_count': None, 'gpus': [], 'compute_jobs': [],
              'filesystem': None, 'assigned_directory_bytes': None}
    try:
        rows = [line.strip() for line in gpu['stdout'].splitlines() if line.strip()]
        if gpu['status'] != 'valid' or len(rows) > 64:
            raise ValueError('GPU inventory unavailable or exceeds 64 rows')
        for row in rows:
            cells = [part.strip() for part in row.split(',')]
            if len(cells) != 5: raise ValueError('malformed GPU inventory row')
            parsed['gpus'].append({'index': int(cells[0]), 'name': cells[1],
                'memory_total_mib': int(cells[2]), 'memory_used_mib': int(cells[3]),
                'utilization_percent': int(cells[4])})
        if not rows: raise ValueError('no GPUs reported')
        parsed['gpu_count'] = len(rows)
        if jobs['status'] != 'valid': raise ValueError('compute jobs unavailable')
        job_rows = [line.strip() for line in jobs['stdout'].splitlines() if line.strip()]
        if len(job_rows) > 512: raise ValueError('compute job inventory exceeds 512 rows')
        for row in job_rows:
            cells = [part.strip() for part in row.split(',', 2)]
            if len(cells) != 3: raise ValueError('malformed compute job row')
            parsed['compute_jobs'].append({'pid': int(cells[0]), 'process_name': cells[1],
                                           'memory_used_mib': int(cells[2])})
        fs = probes['shared_filesystem']
        if fs['status'] != 'valid': raise ValueError('shared filesystem capacity unavailable')
        lines = fs['stdout'].splitlines()
        if len(lines) < 2: raise ValueError('malformed df output')
        fields = lines[-1].split()
        if len(fields) < 6: raise ValueError('malformed df row')
        parsed['filesystem'] = {'filesystem': fields[0], 'capacity_bytes': int(fields[1]),
                                'used_bytes': int(fields[2]), 'free_bytes': int(fields[3]),
                                'mount': fields[5]}
        du = probes['assigned_directory']
        if du['status'] != 'valid': raise ValueError('assigned directory size unavailable')
        du_fields = du['stdout'].split()
        if len(du_fields) < 2: raise ValueError('malformed du output')
        parsed['assigned_directory_bytes'] = int(du_fields[0])
        status = 'valid'
    except (ValueError, IndexError) as exc:
        status = 'unavailable'
        parsed['error'] = str(exc)
    return {'label': label, 'route': route, 'stage': stage_name, 'timestamp_utc': stamp,
            'status': status, 'assigned_directory': assigned, 'probes': probes, **parsed}


class ResourceEvidence:
    def __init__(self): self.snapshots = []

    def capture(self, label, route=None, stage_name=None):
        snapshot = resource_snapshot(label, route, stage_name)
        snapshot['id'] = len(self.snapshots)
        self.snapshots.append(snapshot)
        return snapshot['id']


def stage(name, argv, python, output, env=None):
    code, stdout, stderr, elapsed = run(argv, python, env=env)
    logged = [str(x) for x in argv]
    if '--prompt' in logged:
        i = logged.index('--prompt') + 1
        if i < len(logged): logged[i] = '<prompt-redacted>'
    return {'name': name, 'argv': logged, 'exit_code': code,
            'stdout': stdout[-4000:], 'stderr': stderr, 'seconds': round(elapsed, 6), 'output': str(output)}


def invoke_checker(script, output, python):
    return run([python, ROOT / script, 'check', output], python)


def execute_route(name, entry, root, config, python, eden_python, eden_env, resources=None):
    record = {'status': 'failed', 'stages': [], 'failed_stage': 'preflight'}
    resources = resources or ResourceEvidence()
    def failed():
        record['route_failure_resource_snapshot'] = resources.capture('route_failure', name, record.get('failed_stage'))
        return record
    try:
        observations = resolved(config['_base'], entry['observations'])
        actions = resolved(config['_base'], entry['actions'])
        if not observations.is_dir() or not actions.is_file(): raise ValueError('observations directory or actions file missing')
        if action_class(actions) != 'pwm.first-person-semantic-actions.v1': raise ValueError('actions do not match the #33 semantic action class')
        out = root / name
        pipe = out / 'pipeline'; controller = out / 'controller'; obj = out / 'object'; eden = out / 'edenlive'
        script, scene_rel, _ = ROUTES[name]['pipeline']
        if name == 'single': pargv = [python, ROOT / script, 'run', observations, actions, pipe]
        elif name == 'multi': pargv = [python, ROOT / script, 'run', observations, pipe]
        else: pargv = [python, ROOT / script, 'run', observations, actions, pipe]
        record['failed_stage'] = 'pipeline'
        record['stages'].append(stage('pipeline', pargv, python, pipe))
        if record['stages'][-1]['exit_code']: return failed()
        cc = invoke_checker(script, pipe, python)
        record['stages'][-1]['checker'] = checker_record(cc)
        record['stages'][-1]['checker_argv'] = [str(python), str(ROOT / script), 'check', str(pipe)]
        if not record['stages'][-1]['checker']['passed']: return failed()
        scene = pipe / scene_rel
        anchor = source_anchor(name, pipe, scene)
        if name == 'multi':
            cargv = [python, ROOT / ROUTES[name]['controller'], 'run', scene, actions, controller]
            record['stages'].append(stage('controller', cargv, python, controller))
            record['failed_stage'] = 'controller'
            if record['stages'][-1]['exit_code']: return failed()
            cc = invoke_checker(ROUTES[name]['controller'], controller, python)
            record['stages'][-1]['checker'] = checker_record(cc)
            record['stages'][-1]['checker_argv'] = [str(python), str(ROOT / ROUTES[name]['controller']), 'check', str(controller)]
            if not record['stages'][-1]['checker']['passed']: return failed()
        sam = resolved(config['_base'], config['sam2_weights'])
        proposals = out / 'sam2-proposals.npz'
        oargv = [python, ROOT / OBJECT, 'run', scene, anchor, actions, obj, '--sam2-weights', sam,
                 '--generate-sam2-proposals', proposals]
        object_before = resources.capture('before_model_stage', name, 'object')
        record['stages'].append(stage('object', oargv, python, obj))
        record['stages'][-1]['resource_snapshots'] = {'before': object_before, 'after': resources.capture('after_model_stage', name, 'object')}
        record['failed_stage'] = 'object'
        if record['stages'][-1]['exit_code']: return failed()
        cc = invoke_checker(OBJECT, obj, python)
        record['stages'][-1]['checker'] = checker_record(cc)
        record['stages'][-1]['checker_argv'] = [str(python), str(ROOT / OBJECT), 'check', str(obj)]
        if not record['stages'][-1]['checker']['passed']: return failed()
        prompt = resolved(config['_base'], config['prompt_file'])
        eden_conf = resolved(config['_base'], config['edenlive_config'])
        prompt_text = prompt.read_text()
        first_frame = anchor
        eargv = [eden_python, ROOT / EDEN, scene, actions, first_frame, eden, '--config', eden_conf,
                 '--prompt', prompt_text, '--object-run', obj]
        eden_before = resources.capture('before_model_stage', name, 'edenlive')
        record['stages'].append(stage('edenlive', eargv, eden_python, eden, env=eden_env))
        record['stages'][-1]['resource_snapshots'] = {'before': eden_before, 'after': resources.capture('after_model_stage', name, 'edenlive')}
        record['failed_stage'] = 'edenlive'
        if record['stages'][-1]['exit_code']: return failed()
        check_script = 'experiments/first_person/edenlive_online_check.py'
        cargv = [eden_python, ROOT / check_script, eden, scene, actions]
        code, stdout, stderr, elapsed = run(cargv, eden_python, env=eden_env)
        report = parse_report(stdout)
        passed = code == 0 and isinstance(report.get('frames'), int) and report['frames'] > 0
        record['stages'][-1]['checker'] = {'exit_code': code, 'stderr': stderr, 'seconds': round(elapsed, 6), 'report': report, 'passed': passed}
        record['stages'][-1]['checker_argv'] = [str(eden_python), str(ROOT / check_script), str(eden), str(scene), str(actions)]
        if not passed: return failed()
        record['status'] = 'complete'
        record.pop('failed_stage', None)
    except (KeyError, OSError, ValueError, TypeError) as e:
        if record.get('failed_stage') == 'preflight' and record['stages']:
            record['failed_stage'] = record['stages'][-1]['name']
        record['error'] = f'{type(e).__name__}: {e}'
        return failed()
    return record


def parse_report(stdout):
    try:
        value = json.loads(stdout)
        return value if isinstance(value, dict) else {'invalid_report': True}
    except (ValueError, TypeError): return {'invalid_report': True}


def checker_record(result):
    report = parse_report(result[1])
    return {'exit_code': result[0], 'stderr': result[2], 'seconds': round(result[3], 6),
            'report': report, 'passed': result[0] == 0 and report.get('passed') is True}


def action_class(path):
    try:
        actions = json.loads(Path(path).read_text()).get('actions')
        if not isinstance(actions, list) or not actions: return None
        for action in actions:
            if (not isinstance(action, dict) or not isinstance(action.get('move'), dict) or
                    not isinstance(action.get('look_delta_deg'), list) or len(action['look_delta_deg']) != 2 or
                    not isinstance(action.get('jump'), bool) or not isinstance(action.get('dt_s'), (int, float)) or
                    isinstance(action['dt_s'], bool) or not 0 < float(action['dt_s']) <= .25): return None
        return 'pwm.first-person-semantic-actions.v1'
    except (OSError, ValueError, TypeError, AttributeError): return None


def hash_manifest_inputs(config, base):
    files = {'config': config['_config_path']}
    for route, row in config['routes'].items():
        files[f'{route}.actions'] = resolved(base, row['actions'])
        obs = resolved(base, row['observations'])
        # Hash all RGB/source files as a stable inventory, not private sibling diagnostics.
        files.update({f'{route}.observation:{p.relative_to(obs)}': p for p in sorted(obs.rglob('*')) if p.is_file()})
    for key in ('prompt_file', 'edenlive_config', 'sam2_weights', 'edenlive_pythonpath_source',
                'edenlive_pythonpath_nvdiffrast', 'pwm_physics_site_packages'):
        files[key] = resolved(base, config[key])
    result = {}
    for key, value in sorted(files.items()):
        path = Path(value).resolve()
        if path.is_dir():
            digest = hashlib.sha256()
            for child in sorted(p for p in path.rglob('*') if p.is_file()):
                digest.update(str(child.relative_to(path)).encode()); digest.update(bytes.fromhex(sha(child)))
            result[key] = {'path': str(path), 'sha256': digest.hexdigest(), 'directory': True}
        else: result[key] = {'path': str(path), 'sha256': sha(path)}
    return result


def run_e2e(config_path, output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise ValueError(f'refusing nonempty output root: {output}')
    config_path = Path(config_path).resolve(); config = json.loads(config_path.read_text())
    if config.get('schema') != SCHEMA: raise ValueError(f'expected schema {SCHEMA}')
    base = config_path.parent
    config['_base'] = base; config['_config_path'] = config_path
    if set(config.get('routes', {})) != set(ROUTES): raise ValueError('routes must define single, multi, and video')
    required = ('runtime_python', 'edenlive_python', 'edenlive_config', 'prompt_file', 'sam2_weights',
                'edenlive_pythonpath_source', 'edenlive_pythonpath_nvdiffrast', 'pwm_physics_site_packages')
    missing = [key for key in required if not isinstance(config.get(key), str) or not config[key]]
    if missing: raise ValueError(f'missing config fields: {", ".join(missing)}')
    # Complete all path/hash preflight before creating even an empty output root.
    hashes = hash_manifest_inputs(config, base)
    for route, row in config['routes'].items():
        observations = resolved(base, row['observations']); actions = resolved(base, row['actions'])
        if not observations.is_dir() or not (observations / 'manifest.json').is_file(): raise ValueError(f'{route}: observations need directory and manifest.json')
        if not actions.is_file() or action_class(actions) != 'pwm.first-person-semantic-actions.v1': raise ValueError(f'{route}: invalid #33 action input')
    for key in ('edenlive_config', 'prompt_file'):
        if not resolved(base, config[key]).is_file(): raise ValueError(f'missing configured file: {key}')
    for key in ('sam2_weights', 'edenlive_pythonpath_source', 'edenlive_pythonpath_nvdiffrast', 'pwm_physics_site_packages'):
        if not resolved(base, config[key]).is_dir(): raise ValueError(f'missing configured directory: {key}')
    output.mkdir(parents=True, exist_ok=True)
    try: revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError): revision = None
    runtime = config.get('runtime_python', sys.executable); eden_python = config.get('edenlive_python', runtime)
    env_paths = {key: str(resolved(base, config[key])) for key in ('edenlive_pythonpath_source', 'edenlive_pythonpath_nvdiffrast', 'pwm_physics_site_packages')}
    eden_env = os.environ.copy()
    pythonpath = [env_paths['edenlive_pythonpath_source'], env_paths['edenlive_pythonpath_nvdiffrast']]
    eden_env['PYTHONPATH'] = os.pathsep.join(pythonpath)
    eden_env['PWM_PHYSICS_SITE_PACKAGES'] = env_paths['pwm_physics_site_packages']
    resources = ResourceEvidence()
    manifest = {'schema': SCHEMA, 'code_revision': revision, 'input_hashes': hashes,
                'resource_evidence': {'assigned_directory': A800_ASSIGNED_DIR, 'snapshots': resources.snapshots},
                'edenlive_environment_paths': env_paths,
                'source_hashes': {p: sha(ROOT / p) for p in sorted(set([x[1] for x in sum((v for v in CHECKERS.values()), [])] + [OBJECT, EDEN, 'experiments/first_person/edenlive_online_check.py', str(Path(__file__).resolve().relative_to(ROOT))]))},
                'routes': {}}
    for route in ROUTES:
        manifest['routes'][route] = execute_route(route, config['routes'][route], output, config, runtime, eden_python, eden_env, resources)
    for route in manifest['routes'].values():
        for st in route['stages']:
            target = Path(st['output'])
            st['output_hashes'] = {str(f.relative_to(target)): sha(f) for f in sorted(target.rglob('*')) if f.is_file()} if target.is_dir() else {}
    tmp = output / 'manifest.json.tmp'
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n'); tmp.replace(output / 'manifest.json')
    return manifest


def check_output(output):
    output = Path(output).resolve(); manifest_path = output / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != SCHEMA: raise ValueError('unsupported manifest schema')
    expected = {'single': ['pipeline', 'object', 'edenlive'],
                'multi': ['pipeline', 'controller', 'object', 'edenlive'],
                'video': ['pipeline', 'object', 'edenlive']}
    if set(manifest.get('routes', {})) != set(expected): raise ValueError('manifest route set is incomplete')
    for route, sequence in expected.items():
        record = manifest['routes'][route]
        names = [stage.get('name') for stage in record.get('stages', [])]
        if record.get('status') == 'complete':
            if names != sequence or record.get('failed_stage') is not None:
                raise ValueError(f'{route}: complete route has invalid stage sequence')
            for st in record['stages']:
                if st.get('exit_code') != 0 or st.get('checker', {}).get('passed') is not True or not st.get('checker_argv'):
                    raise ValueError(f'{route}: complete route has unchecked stage {st.get("name")}')
        elif record.get('status') == 'failed':
            failed = record.get('failed_stage')
            if failed == 'preflight':
                if names or not isinstance(record.get('error'), str): raise ValueError(f'{route}: malformed preflight failure')
            elif failed not in sequence or names != sequence[:sequence.index(failed) + 1]:
                raise ValueError(f'{route}: failed route is not a valid stage prefix')
            else:
                for prior in record['stages'][:-1]:
                    if prior.get('exit_code') != 0 or prior.get('checker', {}).get('passed') is not True or not prior.get('checker_argv'):
                        raise ValueError(f'{route}: prior stage is not checker-verified')
                final = record['stages'][-1]
                failed_evidence = (final.get('exit_code') != 0 or
                                   (final.get('checker') is not None and final['checker'].get('passed') is not True) or
                                   bool(record.get('error')))
                if not failed_evidence: raise ValueError(f'{route}: failed stage has no failure evidence')
                if final.get('exit_code') == 0 and not final.get('checker_argv'):
                    raise ValueError(f'{route}: successful failed-stage command has no checker')
        else: raise ValueError(f'{route}: invalid route status')
        for st in record.get('stages', []):
            target = Path(st.get('output', '')).resolve()
            expected_target = (output / route / st['name']).resolve()
            if target != expected_target: raise ValueError(f'{route}: unexpected stage output path')
            try: target.relative_to(output)
            except ValueError: raise ValueError(f'{route}: stage output escapes output root')
            if st.get('exit_code') == 0 and not target.is_dir(): raise ValueError(f'{route}: completed stage output missing: {target}')
    for row in manifest['input_hashes'].values():
        path = Path(row['path'])
        if row.get('directory'):
            digest = hashlib.sha256()
            if not path.is_dir(): raise ValueError(f'input missing: {path}')
            for child in sorted(p for p in path.rglob('*') if p.is_file()):
                digest.update(str(child.relative_to(path)).encode()); digest.update(bytes.fromhex(sha(child)))
            actual = digest.hexdigest()
        else: actual = sha(path) if path.is_file() else None
        if actual != row['sha256']: raise ValueError(f"input changed: {row['path']}")
    for key, digest in manifest['source_hashes'].items():
        if sha(ROOT / key) != digest: raise ValueError(f'source changed: {key}')
    config_path = Path(manifest['input_hashes']['config']['path'])
    checked_config = json.loads(config_path.read_text())
    if checked_config.get('schema') != SCHEMA:
        raise ValueError('recorded config has unsupported schema')
    env_paths = manifest.get('edenlive_environment_paths', {})
    eden_env = os.environ.copy()
    eden_pythonpath = [env_paths.get('edenlive_pythonpath_source', ''), env_paths.get('edenlive_pythonpath_nvdiffrast', '')]
    eden_pythonpath = [p for p in eden_pythonpath if p]
    if eden_pythonpath: eden_env['PYTHONPATH'] = os.pathsep.join(eden_pythonpath)
    if env_paths.get('pwm_physics_site_packages'):
        eden_env['PWM_PHYSICS_SITE_PACKAGES'] = env_paths['pwm_physics_site_packages']
    for record in manifest['routes'].values():
        for st in record.get('stages', []):
            target = Path(st['output'])
            actual = {str(f.relative_to(target)): sha(f) for f in sorted(target.rglob('*')) if f.is_file()} if target.is_dir() else {}
            if actual != st.get('output_hashes', {}): raise ValueError(f"stage output changed: {st['name']} at {target}")
    resource_evidence = manifest.get('resource_evidence', {})
    if not isinstance(resource_evidence, dict): resource_evidence = {}
    snapshots = resource_evidence.get('snapshots', [])
    if not isinstance(snapshots, list): snapshots = []
    resource_ok = (resource_evidence.get('assigned_directory') == A800_ASSIGNED_DIR and bool(snapshots) and all(
        isinstance(item, dict) and item.get('status') == 'valid' and
        item.get('assigned_directory') == A800_ASSIGNED_DIR and
        isinstance(item.get('probes'), dict) and all(
            isinstance(item['probes'].get(key), dict) and item['probes'][key].get('status') == 'valid'
            for key in ('gpu_inventory', 'compute_jobs', 'shared_filesystem', 'assigned_directory')) and
        isinstance(item.get('gpu_count'), int) and item['gpu_count'] > 0 and
        len(item.get('gpus', [])) == item.get('gpu_count') and
        isinstance(item.get('filesystem'), dict) and
        isinstance(item.get('assigned_directory_bytes'), int)
        for item in snapshots))
    for route, record in manifest['routes'].items():
        failure_id = record.get('route_failure_resource_snapshot')
        if record.get('status') == 'failed' and (not isinstance(failure_id, int) or failure_id < 0 or failure_id >= len(snapshots)):
            raise ValueError(f'{route}: missing route failure resource evidence')
        for st in record.get('stages', []):
            if st.get('name') in ('object', 'edenlive'):
                pair = st.get('resource_snapshots', {})
                ids = [pair.get('before'), pair.get('after')]
                if any(not isinstance(i, int) or i < 0 or i >= len(snapshots) for i in ids):
                    raise ValueError(f"{route}: missing resource snapshots around {st.get('name')}")
    reports = {}
    for route, record in manifest['routes'].items():
        reports[route] = {'passed': record.get('status') == 'complete', 'stages': []}
        for st in record.get('stages', []):
            if st.get('exit_code') != 0: reports[route]['passed'] = False; continue
            output_path = Path(st['output'])
            if st['name'] in ('pipeline', 'controller', 'object'):
                script = (ROUTES[route]['pipeline'][0] if st['name'] == 'pipeline' else ROUTES[route]['controller'] if st['name'] == 'controller' else OBJECT)
                if not script: reports[route]['passed'] = False; continue
                expected_argv = [str(checked_config['runtime_python']), str(ROOT / script),
                                 'check', str(output_path)]
            elif st['name'] == 'edenlive':
                scene = output / route / 'pipeline' / ROUTES[route]['pipeline'][1]
                actions = resolved(config_path.parent, checked_config['routes'][route]['actions'])
                expected_argv = [str(checked_config['edenlive_python']),
                                 str(ROOT / 'experiments/first_person/edenlive_online_check.py'),
                                 str(output_path), str(scene), str(actions)]
            else: continue
            if st.get('checker_argv') != expected_argv:
                raise ValueError(f'{route}: checker command differs from pinned route')
            code, stdout, err, sec = run(expected_argv, sys.executable,
                                         env=eden_env if st['name'] == 'edenlive' else None)
            item = {'exit_code': code, 'stderr': err, 'seconds': round(sec, 6)}
            reports[route]['stages'].append(item)
            report = parse_report(stdout)
            passed = code == 0 and (report.get('passed') is True if st['name'] != 'edenlive' else isinstance(report.get('frames'), int) and report['frames'] > 0)
            item.update({'report': report, 'passed': passed})
            if not passed: reports[route]['passed'] = False
    passed = all(x['passed'] for x in reports.values()) and resource_ok
    return {'schema': SCHEMA, 'passed': passed, 'resource_evidence_valid': resource_ok,
            'resource_snapshot_count': len(snapshots) if isinstance(snapshots, list) else 0, 'routes': reports}


def main():
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    r = s.add_parser('run'); r.add_argument('--config', required=True); r.add_argument('--output', required=True)
    c = s.add_parser('check'); c.add_argument('output')
    a = p.parse_args()
    result = run_e2e(a.config, a.output) if a.cmd == 'run' else check_output(a.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    if a.cmd == 'check' and not result['passed']: raise SystemExit(1)

if __name__ == '__main__': main()
