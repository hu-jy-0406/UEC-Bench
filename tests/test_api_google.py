"""Google provider (the paper's Gemini run, ported unchanged) and the model choice of the evaluation stages:
EECBENCH_API_MODEL / EECBENCH_API_REASONING set the stage model, and EECBENCH_API_PROVIDER=google sends the shim's
request to Google's OpenAI-compatible Chat Completions endpoint. No network calls."""
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('shim_swap', ROOT / 'scripts/eec_api_codex_shim.py')
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
SECRET = 'test-secret-gemini-key'


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def chat_reply(content='{"a":"x"}', finish='stop', model='gemini-3.8-flash', usage=None):
    return {'id': 'g-1', 'model': model, 'choices': [{'index': 0, 'finish_reason': finish,
                                                      'message': {'role': 'assistant', 'content': content}}],
            'usage': usage or {'prompt_tokens': 100, 'completion_tokens': 7, 'total_tokens': 140,
                               'prompt_tokens_details': {'cached_tokens': 60}}}


def run_google(extra_args=(), reply=None, urlopen=None, events=None, images=0, labels=True, schema=None, env=None,
               keep=None):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'schema.json').write_text(json.dumps(schema or {'type': 'object', 'properties': {'a': {'type': 'string'}},
                                                               'required': ['a'], 'additionalProperties': False}))
        image_args = []
        for i in range(images):
            (tmp / f'i{i}.jpg').write_bytes(b'\xff\xd8jpeg' + bytes([i]))
            image_args += ['--image', str(tmp / f'i{i}.jpg')] + (['--image-label', f'Shot1 frame {i}'] if labels else [])
        captured = {}

        def fake_urlopen(request, timeout=None):
            captured['url'] = request.full_url
            captured['body'] = json.loads(request.data)
            captured['auth'] = request.headers.get('Authorization')
            return FakeResponse(json.dumps(reply or chat_reply()).encode())
        argv = ['shim', 'exec', '--model', 'gemini-3.8-flash', '-c', 'model_reasoning_effort="low"', '--output-schema',
                str(tmp / 'schema.json'), '--output-last-message', str(tmp / 'out.json'), *image_args, *extra_args, '-']
        environment = {'EECBENCH_API_PROVIDER': 'google', 'EECBENCH_API_MODEL': 'gemini-3.8-flash', 'GEMINI_API_KEY': SECRET,
                       'EECBENCH_GOOGLE_CACHE_DIR': str(tmp / 'cache'), **(env or {})}
        out = io.StringIO()
        with mock.patch.dict(os.environ, environment, clear=False), mock.patch.object(sys, 'argv', argv), \
                mock.patch.object(sys, 'stdin', io.StringIO('THE PROMPT')), mock.patch.object(sys, 'stdout', out), \
                mock.patch.object(shim.urllib.request, 'urlopen', urlopen or fake_urlopen):
            try:
                shim.main()
            finally:
                if events is not None:
                    events.extend(json.loads(line) for line in out.getvalue().splitlines() if line.strip())
        event = json.loads(out.getvalue().strip().splitlines()[-1])
        files = {p.name: p.read_text(errors='replace') for p in tmp.iterdir() if p.suffix in ('.json', '.txt')}
        if keep is not None:
            keep.update(lines=out.getvalue().splitlines(), cache=sorted(p.name for p in (tmp / 'cache').glob('*.json'))
                        if (tmp / 'cache').is_dir() else [])
        return captured, event, files


class GoogleTransport(unittest.TestCase):
    def test_request_translation(self):
        captured, event, files = run_google(['--trailing-text-file', '/dev/null'], images=2)
        self.assertEqual(captured['url'], 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions')
        self.assertEqual(captured['auth'], 'Bearer ' + SECRET)
        body = captured['body']
        self.assertEqual(body['model'], 'gemini-3.8-flash')
        self.assertEqual(body['reasoning_effort'], 'low')
        self.assertEqual(body['response_format']['type'], 'json_schema')
        self.assertTrue(body['response_format']['json_schema']['strict'])
        self.assertEqual(body['response_format']['json_schema']['schema']['required'], ['a'])
        self.assertNotIn('prompt_cache_key', body)
        content = body['messages'][0]['content']
        self.assertEqual([p['type'] for p in content], ['text', 'text', 'image_url', 'text', 'image_url'])
        self.assertEqual(content[0]['text'], 'THE PROMPT')
        self.assertEqual(content[1]['text'], 'Shot1 frame 0')
        self.assertTrue(content[2]['image_url']['url'].startswith('data:image/jpeg;base64,'))
        self.assertEqual(json.loads(files['out.json']), {'a': 'x'})
        self.assertEqual(event['type'], 'turn.completed')
        # output includes thinking (total - prompt), as Google bills it; cached is a subset of input
        self.assertEqual(event['usage'], dict(input_tokens=100, cached_input_tokens=60, output_tokens=40,
                                              reasoning_output_tokens=33))
        self.assertEqual(event['backend'], 'google_gemini_openai_compatible')
        record = json.loads(files['api_request.json'])
        self.assertEqual(record['wire_format'], 'chat_completions')
        self.assertFalse(record['prompt_cache_key_sent'])
        for name, text in files.items():
            self.assertNotIn(SECRET, text, name)

    def test_developer_prompt_becomes_a_system_message_and_trailing_text_follows(self):
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as h:
            h.write('ITEM W3')
        try:
            captured, _, _ = run_google(['--prompt-role', 'developer', '--trailing-text-file', h.name,
                                         '--prompt-cache-key', 'video-1'], images=1,
                                        env={'EECBENCH_GOOGLE_EXPLICIT_CACHE': 'off'})
        finally:
            os.unlink(h.name)
        messages = captured['body']['messages']
        self.assertEqual([m['role'] for m in messages], ['system', 'user', 'user'])
        self.assertEqual(messages[0]['content'], 'THE PROMPT')
        self.assertEqual([p['type'] for p in messages[1]['content']], ['text', 'image_url'])
        self.assertEqual(messages[2]['content'], [{'type': 'text', 'text': 'ITEM W3'}])
        self.assertNotIn('prompt_cache_key', captured['body'])

    def test_refuses_a_continuation(self):
        with self.assertRaises(RuntimeError):
            run_google(['--previous-response-id', 'resp_1'])

    def test_cut_off_or_empty_reply_is_a_retryable_failure_with_usage(self):
        spec2 = importlib.util.spec_from_file_location('wd', ROOT / 'scripts/run_wedetect_shot_entities.py')
        wd = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(wd)
        for reply in (chat_reply(finish='length'), chat_reply(content='{"a":"unterm'), chat_reply(content=None)):
            events = []
            with self.assertRaises(RuntimeError) as ctx:
                run_google(reply=reply, events=events)
            self.assertIn('OpenAI API incomplete (google)', str(ctx.exception))
            self.assertTrue(wd.TRANSIENT_API_ERROR.search(str(ctx.exception)))
            self.assertEqual([e['type'] for e in events], ['response.incomplete'])
            self.assertEqual(events[0]['usage']['input_tokens'], 100)

    def test_other_served_model_is_refused_and_not_retried(self):
        spec2 = importlib.util.spec_from_file_location('wd', ROOT / 'scripts/run_wedetect_shot_entities.py')
        wd = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(wd)
        with self.assertRaises(RuntimeError) as ctx:
            run_google(reply=chat_reply(model='gemini-3.5-flash'))
        self.assertIn('Unexpected served model', str(ctx.exception))
        self.assertFalse(wd.TRANSIENT_API_ERROR.search(str(ctx.exception)))
        _, event, _ = run_google(reply=chat_reply(model='models/gemini-3.8-flash'))
        self.assertEqual(event['type'], 'turn.completed')

    def test_http_error_is_redacted_and_rate_limits_are_retryable(self):
        spec2 = importlib.util.spec_from_file_location('wd', ROOT / 'scripts/run_wedetect_shot_entities.py')
        wd = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(wd)

        def limited(request, timeout=None):
            raise urllib.error.HTTPError(request.full_url, 429, 'Too Many Requests', {},
                                         io.BytesIO(('quota exceeded for ' + SECRET).encode()))
        with self.assertRaises(RuntimeError) as ctx:
            run_google(urlopen=limited)
        self.assertNotIn(SECRET, str(ctx.exception))
        self.assertIn('[REDACTED]', str(ctx.exception))
        self.assertTrue(wd.TRANSIENT_API_ERROR.search(str(ctx.exception)))


KEYED = {'type': 'object', 'additionalProperties': False, 'required': ['protocol', 'answers'],
         'properties': {'protocol': {'type': 'string', 'enum': ['p']},
                        'answers': {'type': 'object', 'additionalProperties': False, 'required': ['S1-a', 'S1-b', 'S2-c'],
                                    'properties': {'S1-a': {'$ref': '#/$defs/answer'}, 'S1-b': {'$ref': '#/$defs/answer'},
                                                   'S2-c': {'$ref': '#/$defs/cut'}}}},
         '$defs': {'answer': {'anyOf': [{'type': 'object', 'additionalProperties': False, 'required': ['verdict'],
                                         'properties': {'verdict': {'type': 'string', 'enum': ['satisfied']}}},
                                        {'type': 'object', 'additionalProperties': False, 'required': ['verdict', 'refs'],
                                         'properties': {'verdict': {'type': 'string', 'enum': ['violated']},
                                                        'refs': {'type': 'array', 'items': {'$ref': '#/$defs/ref'}}}}]},
                   'cut': {'type': 'object', 'additionalProperties': False, 'required': ['verdict'],
                           'properties': {'verdict': {'type': 'string', 'enum': ['satisfied', 'violated']}}},
                   'ref': {'type': 'object', 'additionalProperties': False, 'required': ['frame_id'],
                           'properties': {'frame_id': {'type': 'integer'}}}}}


class GoogleArrayForm(unittest.TestCase):
    def test_wire_schema(self):
        wire, transforms = shim.google_wire_schema(KEYED)
        self.assertEqual(transforms, {'answers': dict(id_field='requirement_id', keys=['S1-a', 'S1-b', 'S2-c'])})
        self.assertNotIn('$ref', json.dumps(wire))
        self.assertNotIn('$defs', wire)
        rows = wire['properties']['answers']
        self.assertEqual(rows['type'], 'array')
        alts = rows['items']['anyOf']
        self.assertEqual(len(alts), 3)  # two forms of "answer" and one of "cut"
        self.assertEqual([a['properties']['requirement_id']['enum'] for a in alts], [['S1-a', 'S1-b']] * 2 + [['S2-c']])
        self.assertTrue(all(a['required'][0] == 'requirement_id' for a in alts))
        self.assertEqual(alts[1]['properties']['refs']['items']['properties']['frame_id'], {'type': 'integer'})
        self.assertEqual(shim.google_wire_schema({'type': 'object', 'properties': {'a': {'type': 'string'}}}),
                         ({'type': 'object', 'properties': {'a': {'type': 'string'}}}, {}))

    def test_verdicts_are_keyed_by_issue_id(self):
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['verdicts'],
                  'properties': {'verdicts': {'type': 'object', 'additionalProperties': False, 'required': ['V1', 'V2'],
                                              'properties': {'V1': {'$ref': '#/$defs/verdict'}, 'V2': {'$ref': '#/$defs/verdict'}}}},
                  '$defs': {'verdict': {'type': 'object', 'additionalProperties': False, 'required': ['verdict'],
                                        'properties': {'verdict': {'type': 'string'}}}}}
        wire, transforms = shim.google_wire_schema(schema)
        self.assertEqual(transforms['verdicts']['id_field'], 'issue_id')
        self.assertEqual(wire['properties']['verdicts']['items']['properties']['issue_id']['enum'], ['V1', 'V2'])

    def test_decode_round_trip_and_problems_left_to_validation(self):
        _, transforms = shim.google_wire_schema(KEYED)
        rows = [{'requirement_id': 'S2-c', 'verdict': 'violated'}, {'requirement_id': 'S1-a', 'verdict': 'satisfied'},
                {'requirement_id': 'S1-b', 'verdict': 'violated', 'refs': [{'frame_id': 2}]}]
        value, notes = shim.google_decode({'protocol': 'p', 'answers': rows}, transforms)
        self.assertEqual(list(value['answers']), ['S1-a', 'S1-b', 'S2-c'])  # key order of the original schema
        self.assertEqual(value['answers']['S1-b'], {'verdict': 'violated', 'refs': [{'frame_id': 2}]})
        import jsonschema
        jsonschema.validate(value, KEYED)
        rows = [{'requirement_id': 'S1-a', 'verdict': 'satisfied'}, {'requirement_id': 'S1-a', 'verdict': 'satisfied'},
                {'requirement_id': 'S2-c', 'verdict': 'satisfied'}]
        value, notes = shim.google_decode({'protocol': 'p', 'answers': rows}, transforms)
        self.assertEqual(sorted(value['answers']), ['S2-c'])  # repeated S1-a dropped, S1-b missing
        self.assertEqual(notes['answers']['repeated_ids_dropped'], ['S1-a'])
        self.assertEqual(notes['answers']['missing_ids'], ['S1-b'])
        errors = sorted(e.message for e in jsonschema.Draft202012Validator(KEYED).iter_errors(value))
        self.assertTrue(any("'S1-a' is a required property" in e for e in errors), errors)
        self.assertTrue(any("'S1-b' is a required property" in e for e in errors), errors)

    def test_shim_sends_the_array_form_and_writes_the_keyed_object(self):
        wire_reply = json.dumps({'protocol': 'p', 'answers': [{'requirement_id': 'S1-b', 'verdict': 'satisfied'},
                                                              {'requirement_id': 'S1-a', 'verdict': 'satisfied'},
                                                              {'requirement_id': 'S2-c', 'verdict': 'violated'}]})
        captured, event, files = run_google(reply=chat_reply(content=wire_reply), schema=KEYED)
        sent = captured['body']['response_format']['json_schema']['schema']
        self.assertEqual(sent['properties']['answers']['type'], 'array')
        self.assertEqual(json.loads(files['out.json'])['answers'],
                         {'S1-a': {'verdict': 'satisfied'}, 'S1-b': {'verdict': 'satisfied'}, 'S2-c': {'verdict': 'violated'}})
        self.assertEqual(json.loads(files['google_wire_output.json']), json.loads(wire_reply))
        self.assertEqual(json.loads(files['api_response_meta.json'])['decoded']['answers']['decoded'], 3)
        self.assertEqual(json.loads(files['api_request.json'])['wire_output_form'],
                         {'answers': {'id_field': 'requirement_id', 'keys': 3}})


class GoogleExplicitCache(unittest.TestCase):
    def fake(self, log):
        def urlopen(request, timeout=None):
            body = json.loads(request.data)
            log.append((request.full_url, body))
            if request.full_url.endswith('/cachedContents'):
                self.assertEqual(request.headers.get('X-goog-api-key'), SECRET)
                return FakeResponse(json.dumps({'name': 'cachedContents/abc', 'usageMetadata': {'totalTokenCount': 5000},
                                                'expireTime': 'later'}).encode())
            return FakeResponse(json.dumps(chat_reply(usage={'prompt_tokens': 5010, 'completion_tokens': 7, 'total_tokens': 5100,
                                                             'prompt_tokens_details': {'cached_tokens': 5000}})).encode())
        return urlopen

    def test_item_calls_share_one_cache(self):
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as h:
            h.write('ITEM W3')
        log, keep = [], {}
        try:
            args = ['--prompt-role', 'developer', '--trailing-text-file', h.name, '--prompt-cache-key', 'video-1']
            with tempfile.TemporaryDirectory() as cache_dir:
                env = {'EECBENCH_GOOGLE_CACHE_DIR': cache_dir}
                events = []
                _, event, files = run_google(args, images=2, urlopen=self.fake(log), env=env, events=events)
                self.assertEqual([e.get('kind') for e in events], ['cache_creation', None])
                self.assertEqual(events[0]['usage'], dict(input_tokens=5000, cached_input_tokens=0, output_tokens=0,
                                                          reasoning_output_tokens=0, cache_creation=True,
                                                          cache_ttl_seconds=600, cache_name='cachedContents/abc'))
                create, call = log
                self.assertTrue(create[0].endswith('/v1beta/cachedContents'))
                self.assertEqual(create[1]['systemInstruction'], {'parts': [{'text': 'THE PROMPT'}]})
                parts = create[1]['contents'][0]['parts']
                self.assertEqual([list(p)[0] for p in parts], ['text', 'inline_data', 'text', 'inline_data'])
                self.assertEqual(parts[0], {'text': 'Shot1 frame 0'})
                self.assertEqual(parts[1]['inline_data']['mime_type'], 'image/jpeg')
                self.assertEqual(create[1]['ttl'], '600s')
                self.assertEqual(call[1]['messages'], [{'role': 'user', 'content': [{'type': 'text', 'text': 'ITEM W3'}]}])
                self.assertEqual(call[1]['extra_body'], {'google': {'cached_content': 'cachedContents/abc'}})
                self.assertEqual(event['usage']['cached_input_tokens'], 5000)
                self.assertEqual(json.loads(files['api_request.json'])['explicit_cache'],
                                 dict(name='cachedContents/abc', created_here=True, ttl_seconds=600))
                # a second item call with the same prefix reuses the cache: no creation
                log.clear(); events = []
                run_google(args, images=2, urlopen=self.fake(log), env=env, events=events)
                self.assertEqual(len(log), 1)
                self.assertEqual([e.get('kind') for e in events], [None])
                for text in [json.dumps(x) for x in log] + list(files.values()):
                    self.assertNotIn(SECRET, text)
        finally:
            os.unlink(h.name)

    def test_calls_without_a_cache_key_send_everything(self):
        log = []
        run_google(['--prompt-role', 'developer'], images=1, urlopen=self.fake(log))
        self.assertEqual(len(log), 1)
        self.assertNotIn('extra_body', log[0][1])


def import_in_subprocess(env, code):
    environment = {k: v for k, v in os.environ.items() if not k.startswith('EECBENCH_')}
    environment.update(env)
    out = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, "scripts"); ' + code], cwd=ROOT,
                         env=environment, capture_output=True, text=True)
    if out.returncode:
        raise AssertionError(out.stderr[-2000:])
    return json.loads(out.stdout.strip().splitlines()[-1])


class EvaluationPin(unittest.TestCase):
    CODE = ('import json, vl_vv_branch_common as c, run_vl_vv_unspecified_plugin as p; '
            'print(json.dumps([c.MODEL, c.REASONING, p.MODEL, p.EFFORT, c.estimated_cost([dict(input_tokens=2000000, '
            'cached_input_tokens=1000000, output_tokens=1000000)])["estimated_usd"]]))')

    def test_default_is_the_paper_configuration(self):
        self.assertEqual(import_in_subprocess({}, self.CODE),
                         ['gpt-6-luna', 'low', 'gpt-6-luna', dict(u1='low', u3='low', identity='low'), 0.61])

    def test_override(self):
        got = import_in_subprocess({'EECBENCH_API_MODEL': 'gemini-3.8-flash', 'EECBENCH_API_REASONING': 'low'}, self.CODE)
        self.assertEqual(got, ['gemini-3.8-flash', 'low', 'gemini-3.8-flash', dict(u1='low', u3='low', identity='low'),
                               4.575])
        got = import_in_subprocess({'EECBENCH_API_REASONING': 'medium'}, self.CODE)
        self.assertEqual(got[:4], ['gpt-6-luna', 'medium', 'gpt-6-luna', dict(u1='medium', u3='medium', identity='medium')])

    def test_require_api_follows_the_override(self):
        code = ('import json, vl_vv_branch_common as c\n'
                'out = []\n'
                'for m, r in ((c.MODEL, c.REASONING), ("gpt-6-luna", "low")):\n'
                '    try:\n        c.require_api(m, r, "x"); out.append("ok")\n'
                '    except RuntimeError as e:\n        out.append(str(e))\n'
                'print(json.dumps(out))')
        env = {'EECBENCH_CODEX_BACKEND': 'api', 'EECBENCH_API_MODEL': 'gemini-3.8-flash', 'EECBENCH_API_REASONING': 'low'}
        self.assertEqual(import_in_subprocess(env, code),
                         ['ok', 'x: model gpt-6-luna differs from EECBENCH_API_MODEL gemini-3.8-flash'])

    def test_branch_cli_defaults_follow_the_override(self):
        for script in ('run_vl_vv_branch_detection.py', 'run_vl_vv_branch_review.py', 'run_vl_vv_branch_scoring.py'):
            text = (ROOT / 'scripts' / script).read_text()
            self.assertIn("default=common.REASONING, choices=[common.REASONING]", text, script)

    def test_repair_loop_continues_only_on_openai(self):
        text = (ROOT / 'scripts/vl_vv_repair_loop.py').read_text()
        self.assertIn("os.environ.get('EECBENCH_API_PROVIDER', 'openai').strip().lower() == 'openai'", text)


if __name__ == '__main__':
    unittest.main()
