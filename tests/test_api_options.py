"""User-selected API and model: presets, the generic OpenAI-compatible provider, per-group stage environment, the
runs-folder guard and cost estimates. No network calls."""
import argparse
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import eec_api_codex_shim as shim  # noqa: E402
import model_config  # noqa: E402

SECRET = 'test-secret-compatible-key'
SCHEMA = {'type': 'object', 'properties': {'a': {'type': 'string'}}, 'required': ['a'], 'additionalProperties': False}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def chat_reply(content='{"a":"x"}', finish='stop', model='served-name', usage=None):
    return {'id': 'c-1', 'model': model, 'choices': [{'index': 0, 'finish_reason': finish,
                                                      'message': {'role': 'assistant', 'content': content}}],
            'usage': usage if usage is not None else {'prompt_tokens': 100, 'completion_tokens': 7}}


def run_compatible(form=None, reply=None, env=None, schema=None, effort='low', images=1):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'schema.json').write_text(json.dumps(schema or SCHEMA))
        image_args = []
        for i in range(images):
            (tmp / f'i{i}.jpg').write_bytes(b'\xff\xd8jpeg' + bytes([i]))
            image_args += ['--image', str(tmp / f'i{i}.jpg'), '--image-label', f'Shot1 frame {i}']
        captured = {}

        def fake_urlopen(request, timeout=None):
            captured.update(url=request.full_url, body=json.loads(request.data),
                            auth=request.headers.get('Authorization'))
            return FakeResponse(json.dumps(reply or chat_reply()).encode())
        argv = ['shim', 'exec', '--model', 'my-vlm', '-c', f'model_reasoning_effort="{effort}"', '--output-schema',
                str(tmp / 'schema.json'), '--output-last-message', str(tmp / 'out.json'), *image_args, '-']
        environment = {'EECBENCH_API_PROVIDER': 'compatible', 'EECBENCH_API_MODEL': 'my-vlm',
                       'EECBENCH_API_BASE_URL': 'http://localhost:8000/v1', 'UEC_API_KEY': SECRET,
                       **({'EECBENCH_STRUCTURED_OUTPUT': form} if form else {}), **(env or {})}
        out = io.StringIO()
        with mock.patch.dict(os.environ, environment, clear=False), mock.patch.object(sys, 'argv', argv), \
                mock.patch.object(sys, 'stdin', io.StringIO('THE PROMPT')), mock.patch.object(sys, 'stdout', out), \
                mock.patch.object(shim.urllib.request, 'urlopen', fake_urlopen):
            shim.main()
        event = json.loads(out.getvalue().strip().splitlines()[-1])
        files = {p.name: p.read_text() for p in tmp.iterdir() if p.suffix == '.json'}
        return captured, event, files


def test_compatible_default_is_strict_json_schema():
    captured, event, files = run_compatible()
    assert captured['url'] == 'http://localhost:8000/v1/chat/completions'
    assert captured['auth'] == 'Bearer ' + SECRET
    body = captured['body']
    assert body['model'] == 'my-vlm' and body['reasoning_effort'] == 'low' and 'max_tokens' not in body
    assert body['response_format'] == dict(type='json_schema', json_schema=dict(name='eec_stage_output', schema=SCHEMA,
                                                                                strict=True))
    assert [p['type'] for p in body['messages'][0]['content']] == ['text', 'text', 'image_url']
    assert len(body['messages']) == 1  # no schema text added
    assert json.loads(files['out.json']) == {'a': 'x'}
    assert event['type'] == 'turn.completed' and event['backend'] == 'openai_compatible_chat'
    assert event['usage']['input_tokens'] == 100 and event['usage']['output_tokens'] == 7  # no total_tokens given
    record = json.loads(files['api_request.json'])
    assert record['structured_output'] == 'json_schema' and record['endpoint'].endswith('/chat/completions')
    assert all(SECRET not in text for text in files.values())


@pytest.mark.parametrize('form, response_format', [('json_object', {'type': 'json_object'}), ('prompt_only', None)])
def test_compatible_schema_in_the_prompt(form, response_format):
    captured, _, files = run_compatible(form, reply=chat_reply(content='Here it is:\n```json\n{"a": "y"}\n```'))
    body = captured['body']
    assert body.get('response_format') == response_format
    last = body['messages'][-1]
    assert last['role'] == 'user' and last['content'][0]['text'].startswith(shim.SCHEMA_INSTRUCTION)
    assert json.loads(last['content'][0]['text'][len(shim.SCHEMA_INSTRUCTION):]) == SCHEMA
    assert json.loads(files['out.json']) == {'a': 'y'}  # fenced JSON is taken out of the reply


def test_compatible_array_form_uses_the_google_transform():
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['verdicts'],
              'properties': {'verdicts': {'type': 'object', 'additionalProperties': False, 'required': ['V1', 'V2'],
                                          'properties': {'V1': {'$ref': '#/$defs/v'}, 'V2': {'$ref': '#/$defs/v'}}}},
              '$defs': {'v': {'type': 'object', 'additionalProperties': False, 'required': ['verdict'],
                              'properties': {'verdict': {'type': 'string'}}}}}
    reply = json.dumps({'verdicts': [{'issue_id': 'V2', 'verdict': 'rejected'}, {'issue_id': 'V1', 'verdict': 'confirmed'}]})
    captured, _, files = run_compatible('json_schema_array', reply=chat_reply(content=reply), schema=schema)
    sent = captured['body']['response_format']['json_schema']['schema']
    assert sent['properties']['verdicts']['type'] == 'array'
    assert json.loads(files['out.json']) == {'verdicts': {'V1': {'verdict': 'confirmed'}, 'V2': {'verdict': 'rejected'}}}


def test_compatible_options():
    captured, _, _ = run_compatible(effort='none', env={'EECBENCH_API_MAX_TOKENS': '8192',
                                                        'EECBENCH_API_BASE_URL': 'https://x.example/v1/chat/completions/',
                                                        'EECBENCH_API_KEY_ENV': 'MY_KEY', 'MY_KEY': 'other'})
    assert 'reasoning_effort' not in captured['body'] and captured['body']['max_tokens'] == 8192
    assert captured['url'] == 'https://x.example/v1/chat/completions' and captured['auth'] == 'Bearer other'


def test_compatible_cut_off_is_retryable_and_other_served_model_is_accepted():
    import run_wedetect_shot_entities as wd
    with pytest.raises(RuntimeError) as err:
        run_compatible(reply=chat_reply(finish='length'))
    assert 'OpenAI API incomplete (compatible)' in str(err.value) and wd.TRANSIENT_API_ERROR.search(str(err.value))
    _, event, _ = run_compatible(reply=chat_reply(model='org/another-name', finish='STOP'))
    assert event['type'] == 'turn.completed' and event['served_model'] == 'org/another-name'


def test_compatible_needs_a_base_url_and_refuses_continuations():
    with pytest.raises(RuntimeError, match='EECBENCH_API_BASE_URL'):
        run_compatible(env={'EECBENCH_API_BASE_URL': ''})
    with mock.patch.dict(os.environ, {'EECBENCH_API_PROVIDER': 'compatible', 'UEC_API_KEY': ''}):
        os.environ.pop('UEC_API_KEY')
        with mock.patch.dict(os.environ, {'EECBENCH_API_KEY_FILE': '/nonexistent/key'}):
            with pytest.raises(RuntimeError, match='UEC_API_KEY'):
                shim.key()


def test_extract_json():
    assert shim.extract_json('{"a": 1}') == '{"a": 1}'
    assert json.loads(shim.extract_json('Sure.\n{"a": {"b": 2}}\nDone.')) == {'a': {'b': 2}}
    with pytest.raises(ValueError):
        shim.extract_json('no json here')


def test_presets():
    paper = model_config.resolve()
    assert paper['config'] == 'paper' and paper['paper_configuration'] and paper['note'] is None
    assert [(s['provider'], s['model'], s['reasoning']) for s in (paper['frontend'], paper['evaluation'])] == \
        [('openai', 'gpt-6-luna', 'low')] * 2
    assert model_config.resolve(provider='openrouter')['evaluation']['provider'] == 'openrouter'
    gemini = model_config.resolve('paper-gemini', provider='openrouter')
    assert (gemini['frontend']['provider'], gemini['frontend']['model'], gemini['frontend']['reasoning']) == \
        ('openrouter', 'gpt-6-luna', 'low')
    assert (gemini['evaluation']['provider'], gemini['evaluation']['model'], gemini['evaluation']['reasoning']) == \
        ('google', 'gemini-3.8-flash', 'medium')
    medium = model_config.resolve('paper-luna-medium')
    assert medium['frontend']['reasoning'] == 'low' and medium['evaluation']['reasoning'] == 'medium'
    # explicit settings that equal a preset get its label
    same = model_config.resolve(provider='google', reasoning='medium', frontend_provider='openai',
                                frontend_reasoning='low')
    assert same['config'] == 'paper-gemini'


def test_custom_configurations():
    allg = model_config.resolve(provider='google', reasoning='medium')
    assert allg['config'] == 'custom' and not allg['paper_configuration'] and 'not comparable' in allg['note']
    assert allg['frontend']['model'] == allg['evaluation']['model'] == 'gemini-3.8-flash'
    local = model_config.resolve(provider='compatible', model='qwen-vl', base_url='http://h:8000/v1',
                                 structured_output='json_object')
    assert local['evaluation']['api_key_env'] == 'UEC_API_KEY' and local['frontend']['structured_output'] == 'json_object'
    with pytest.raises(ValueError, match='--base-url'):
        model_config.resolve(provider='compatible', model='qwen-vl')
    with pytest.raises(ValueError, match='needs --model'):
        model_config.resolve(provider='compatible', base_url='http://h')
    with pytest.raises(ValueError, match='fixes the models'):
        model_config.resolve('paper-gemini', model='x')
    with pytest.raises(ValueError):
        model_config.resolve(provider='openai', reasoning='huge')


def test_stage_env_and_roles():
    config = model_config.resolve('paper-gemini')
    assert model_config.stage_env(config['evaluation']) == dict(
        EECBENCH_CODEX_BACKEND='api', EECBENCH_API_PROVIDER='google', EECBENCH_API_MODEL='gemini-3.8-flash',
        EECBENCH_API_REASONING='medium')
    local = model_config.resolve(provider='compatible', model='m', base_url='http://h/v1', max_output_tokens=4096)
    env = model_config.stage_env(local['evaluation'])
    assert env['EECBENCH_API_BASE_URL'] == 'http://h/v1' and env['EECBENCH_API_MAX_TOKENS'] == '4096'
    import run_vl_vv_pipeline as pipeline
    names = pipeline.full_stages('v6', 'cuda', True, True)
    calling = {'detect', 'bg_discover', 'bg_choose', 'redetect', 'match', 'vl_detection', 'vv_detection', 'vv_plugin',
               'vl_review', 'vv_review', 'episode_scoring'}
    assert {n for n in names if model_config.stage_role(n)} == calling
    assert {n for n in names if model_config.stage_role(n) == 'frontend'} == set(model_config.FRONTEND_STAGES)


def test_pipeline_plan_records_models_and_refuses_historical_chains(monkeypatch, tmp_path):
    import run_vl_vv_pipeline as pipeline
    monkeypatch.setattr(pipeline, 'validate_case', lambda *a, **k: (tmp_path / 'case', tmp_path / 'out', 4, 24))
    config = model_config.resolve('paper-gemini')
    plan = pipeline.build_plan(tmp_path / 'case', tmp_path / 'out', 'full', 0, 'GPU-abc', models=config)
    assert plan['models'] == config and plan['evaluator_config'] == 'paper-gemini'
    assert plan['model'] == 'gemini-3.8-flash' and plan['reasoning'] == 'medium'
    roles = {s['name']: s['role'] for s in plan['stages']}
    assert roles['detect'] == 'frontend' and roles['vv_plugin'] == 'evaluation' and roles['dino'] is None
    assert all(not str(s['command'][0]).endswith('.sh') for s in plan['stages'])
    with pytest.raises(ValueError, match='historical chain'):
        pipeline.build_plan(tmp_path / 'case', tmp_path / 'out', 'full', 0, 'GPU-abc', discovery_protocol='v4',
                            models=config)
    plan = pipeline.build_plan(tmp_path / 'case', tmp_path / 'out', 'full', 0, 'GPU-abc', discovery_protocol='v4')
    assert plan['evaluator_config'] == 'paper'


def test_runs_folder_keeps_one_configuration(monkeypatch, tmp_path):
    import run_server_eval as server
    monkeypatch.setenv('OPENAI_API_KEY', 'x')
    monkeypatch.setenv('GEMINI_API_KEY', 'y')

    def args(**kw):
        a = argparse.Namespace(preset=None, provider=None, model=None, reasoning=None, frontend_provider=None,
                               frontend_model=None, frontend_reasoning=None, base_url=None, api_key_env=None,
                               structured_output=None, max_output_tokens=None, evaluator_config=None,
                               frontend_from=None, runs=tmp_path / 'runs')
        a.__dict__.update(kw)
        return a
    (tmp_path / 'runs').mkdir()
    first = server.evaluator_config(args())
    assert json.loads((tmp_path / 'runs/evaluator_config.json').read_text()) == first
    server.evaluator_config(args())  # same configuration: resumes
    with pytest.raises(SystemExit, match='another configuration'):
        server.evaluator_config(args(preset='paper-gemini'))
    # --frontend-from: the frontend of the source folder must match
    (tmp_path / 'gem').mkdir()
    cfg = server.evaluator_config(args(preset='paper-gemini', runs=tmp_path / 'gem', frontend_from=tmp_path / 'runs'))
    assert cfg['frontend_from'] == str((tmp_path / 'runs').resolve())
    (tmp_path / 'allg').mkdir()
    with pytest.raises(SystemExit, match='used frontend'):
        server.evaluator_config(args(provider='google', runs=tmp_path / 'allg', frontend_from=tmp_path / 'runs'))


def test_missing_key_stops_before_work(monkeypatch, tmp_path):
    for name in ('GEMINI_API_KEY', 'EECBENCH_GEMINI_API_KEY'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('EECBENCH_GEMINI_KEY_FILE', str(tmp_path / 'none.key'))
    monkeypatch.setenv('OPENAI_API_KEY', 'x')
    with pytest.raises(RuntimeError, match='GEMINI_API_KEY'):
        model_config.check_keys(model_config.resolve('paper-gemini'))


def test_cost_estimates(monkeypatch):
    usage = [dict(input_tokens=2_000_000, cached_input_tokens=1_000_000, output_tokens=1_000_000)]
    assert model_config.cost(usage, 'gpt-6-luna')['estimated_usd'] == pytest.approx(0.61)
    assert model_config.cost(usage, 'gemini-3.8-flash')['estimated_usd'] == pytest.approx(4.575)
    assert model_config.cost(usage, 'unknown-model')['estimated_usd'] is None
    monkeypatch.setenv('EECBENCH_PRICE_USD_PER_M', '1,0.5,2')
    assert model_config.cost(usage, 'unknown-model')['estimated_usd'] == pytest.approx(3.5)
    monkeypatch.delenv('EECBENCH_PRICE_USD_PER_M')
    import summarize_runs
    rows = [dict(group='frontend', input=1_000_000, cached=0, output=0, billed=None),
            dict(group='evaluation', input=1_000_000, cached=0, output=0, billed=None)]
    t = summarize_runs.totals(rows, model_config.resolve('paper-gemini'))
    assert t['estimated_usd'] == pytest.approx(0.10 + 0.75) and t['billed_usd'] is None
    assert set(t['pricing_basis']) == {'frontend', 'evaluation'}


def test_summary_counts_every_response_once(tmp_path):
    import summarize_runs
    task = tmp_path / 'task'
    call = task / 'prepare/case/entities/shots/Shot2_invalid_exact_once'
    call.mkdir(parents=True)
    done = lambda rid, n: json.dumps(dict(type='turn.completed', api_response_id=rid,
                                          usage=dict(input_tokens=n, cached_input_tokens=0, output_tokens=1)))
    (call / 'events.jsonl').write_text(done('r1', 10) + '\n')  # rejected reply: billed, only in its event log
    retry = task / 'results/vl_review/call'
    retry.mkdir(parents=True)
    cut = json.dumps(dict(type='response.incomplete', api_response_id='r2',
                          usage=dict(input_tokens=20, cached_input_tokens=5, output_tokens=2)))
    (retry / 'events.jsonl.transport_failed1').write_text(cut + '\n')
    (retry / 'events.jsonl').write_text(done('r3', 30) + '\n' + done('r3', 30) + '\n')  # repeated line counted once
    no_id = json.dumps(dict(type='turn.completed', usage=dict(input_tokens=7, cached_input_tokens=0, output_tokens=0)))
    cache = json.dumps(dict(type='turn.completed', kind='cache_creation',
                            usage=dict(input_tokens=50, cached_input_tokens=0, output_tokens=0, cache_name='c/1')))
    (retry / 'other').mkdir()
    (retry / 'other/events.jsonl').write_text('\n'.join([no_id, no_id, cache, cache]) + '\n')
    rows = summarize_runs.calls(task)
    assert sorted((r['group'], r['input']) for r in rows) == [('evaluation', 7), ('evaluation', 7), ('evaluation', 20),
                                                              ('evaluation', 30), ('evaluation', 50), ('frontend', 10)]
