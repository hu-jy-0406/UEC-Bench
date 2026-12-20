"""Checks of the released benchmark data and evaluator wiring (no model calls, no GPU).

    python -m pytest -q tests
"""
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))

import episode_contract as contract_io  # noqa: E402
import episode_requirements as compiler  # noqa: E402

EPISODES = contract_io.benchmark_episodes()


def test_episode_list():
    assert len(EPISODES) == 200
    assert [r['priority'] for r in EPISODES] == list(range(1, 201))
    assert sorted(r['shots'] for r in EPISODES).count(4) == 120
    assert len({r['episode_id'] for r in EPISODES}) == 200


def test_jsonl_files_match_episode_folders():
    lines = {name: [json.loads(x) for x in (ROOT / 'data' / name).read_text().splitlines()]
             for name in ('contracts.jsonl', 'contracts_with_evidence.jsonl', 'prompts.jsonl')}
    for k, row in enumerate(EPISODES):
        eid = row['episode_id']
        folder = ROOT / 'data' / 'contracts' / eid
        assert lines['contracts.jsonl'][k] == json.loads((folder / 'contract.json').read_text())
        full = json.loads((folder / 'contract_with_evidence.json').read_text())
        assert lines['contracts_with_evidence.jsonl'][k] == full
        prompt = lines['prompts.jsonl'][k]
        assert prompt['episode_id'] == eid and prompt['shots'] == full['prompt']['shots']
        assert len(full['shots']) == row['shots']


@pytest.mark.parametrize('row', EPISODES, ids=lambda r: r['episode_id'])
def test_compiled_package_matches_contract(row):
    eid = row['episode_id']
    contract = contract_io.resolve_v2_contract(eid)
    folder = contract_io.resolve_compiled(eid, contract)
    package = compiler.compile_episode(contract)
    stored = json.loads((folder / 'requirements.json').read_text())
    fresh = package['requirements.json']
    for key in ('template', 'requirements', 'model_contract_sha256', 'source_contract_sha256', 'shot_ids',
                'prompt_registry_sha256', 'narrative_sha256'):
        assert fresh[key] == stored[key], key
    for name in ('prompt_registry.json', 'narrative.json'):
        assert package[name] == json.loads((folder / name).read_text())


def test_branch_schemas_match_config():
    subprocess.run([sys.executable, str(SCRIPTS / 'build_vl_vv_branch_schemas.py'), '--check'], check=True, cwd=ROOT)


@pytest.mark.parametrize('module', ['run_vl_vv_pipeline', 'run_vl_vv_detection', 'run_vl_vv_branch_detection',
                                    'run_vl_vv_branch_review', 'run_vl_vv_branch_scoring', 'run_vl_vv_unspecified_plugin',
                                    'vl_vv_background_frontend', 'gs_shot_prompt_recovery', 'run_wedetect_shot_entities'])
def test_referenced_files_exist(module):
    """Every module-level path inside the repository that a stage reads (prompts, schemas, configs) exists."""
    mod = importlib.import_module(module)
    missing = []
    for name, value in vars(mod).items():
        values = value.values() if isinstance(value, dict) else [value]
        for v in values:
            if isinstance(v, Path) and v.suffix in ('.txt', '.json', '.md', '.py', '.sh') and ROOT in v.parents:
                if not v.exists():
                    missing.append(f'{name}: {v.relative_to(ROOT)}')
    assert not missing, missing


def _write_video_stub(path, payload=b'video'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_worklist_both_layouts(tmp_path):
    first, second = EPISODES[0], EPISODES[1]
    videos = tmp_path / 'videos'
    for k in range(first['shots']):
        _write_video_stub(videos / first['episode_id'] / 'shots' / f'{k + 1:02d}.mp4')
    episode = videos / second['episode_id'] / 'episode.mp4'
    _write_video_stub(episode)
    ranges = [[81 * k, 81 * (k + 1)] for k in range(second['shots'])]
    (episode.parent / 'metadata.json').write_text(json.dumps(dict(fps=16, shot_frame_ranges=ranges,
                                                                  video_sha256=hashlib.sha256(b'video').hexdigest())))
    out = tmp_path / 'worklist.jsonl'
    subprocess.run([sys.executable, str(SCRIPTS / 'build_worklist.py'), '--videos', str(videos), '--model-name',
                    'Test Model', '--limit', '2', '--output', str(out)], check=True)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r['source_scope'] for r in rows] == ['shot', 'episode']
    assert rows[0]['task_id'] == 'priority_001__testmodel'
    assert [s['source_shot_id'] for s in rows[0]['shots']] == [f'{k + 1:02d}' for k in range(first['shots'])]
    assert rows[1]['shots'][1]['episode_offset_sec'] == pytest.approx(81 / 16)
    assert rows[1]['total_target_duration_seconds'] == pytest.approx(81 * second['shots'] / 16)


def test_worklist_rejects_shot_count_mismatch(tmp_path):
    first = EPISODES[0]
    _write_video_stub(tmp_path / 'videos' / first['episode_id'] / 'shots' / '01.mp4')
    run = subprocess.run([sys.executable, str(SCRIPTS / 'build_worklist.py'), '--videos', str(tmp_path / 'videos'),
                          '--model-name', 'm', '--limit', '1', '--output', str(tmp_path / 'w.jsonl')],
                         capture_output=True, text=True)
    assert run.returncode != 0 and 'contract has' in run.stderr


def test_api_key_from_environment(monkeypatch, tmp_path):
    import eec_api_codex_shim as shim
    monkeypatch.setenv('EECBENCH_API_PROVIDER', 'openrouter')
    monkeypatch.delenv('EECBENCH_OPENROUTER_API_KEY', raising=False)
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-value')
    assert shim.key() == 'test-value'
    monkeypatch.delenv('OPENROUTER_API_KEY')
    monkeypatch.setenv('EECBENCH_OPENROUTER_KEY_FILE', str(tmp_path / 'none.key'))
    with pytest.raises(RuntimeError, match='OPENROUTER_API_KEY'):
        shim.key()


def test_inner_loader_keeps_openrouter(tmp_path):
    env = dict(os.environ, EECBENCH_API_PROVIDER='openrouter', OPENROUTER_API_KEY='x')
    env.pop('OPENAI_API_KEY', None)
    out = subprocess.run(['bash', str(SCRIPTS / 'openai_api_env.sh'), 'bash', '-c', 'echo $EECBENCH_API_PROVIDER'],
                         env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == 'openrouter'


@pytest.mark.parametrize('discovery', ['v6', 'v5'])
@pytest.mark.parametrize('vl_format', ['answers', 'checks', 'answers_no_contract'])
def test_chain_source_files_exist(discovery, vl_format):
    """The prompts, schemas and scripts the pipeline hashes before a run (some named by template) all exist."""
    import run_vl_vv_pipeline as pipeline
    paths = set(pipeline.TRANSPORT) | set(pipeline.FRONTEND_FILES) | set(pipeline.PLUGIN_FILES)
    paths |= set(pipeline.chain_source_files(discovery, None, vl_format))
    missing = sorted(str(Path(p).relative_to(ROOT)) for p in paths if not Path(p).exists())
    assert not missing, missing
