#!/usr/bin/env python3
"""API transport behind the pipeline's narrow ``codex exec`` call contract: one structured-output model call.

Provider (EECBENCH_API_PROVIDER) and model (EECBENCH_API_MODEL) come from the environment the pipeline sets for each
stage (scripts/model_config.py). Keys come from an environment variable or a key file and are never printed or logged.

  openai      OpenAI Responses API (the paper's configuration). Key OPENAI_API_KEY or ~/.config/uec-bench/openai.key.
  openrouter  OpenRouter's Responses API, model "openai/<model>", routed only to OpenAI. Key OPENROUTER_API_KEY or
              ~/.config/uec-bench/openrouter.key. Stateless: a repair resends the full task.
  google      Google's OpenAI-compatible Chat Completions endpoint, as in the paper's Gemini run: keyed answer and
              verdict maps sent as arrays of ID-carrying rows, explicit context cache for the V-V item calls. Key
              GEMINI_API_KEY or ~/.config/uec-bench/gemini.key.
  compatible  any OpenAI-compatible Chat Completions endpoint at EECBENCH_API_BASE_URL. Key in the environment
              variable named by EECBENCH_API_KEY_ENV (default UEC_API_KEY) or ~/.config/uec-bench/api.key; a server
              without authentication accepts any value. Structured output (EECBENCH_STRUCTURED_OUTPUT):
                json_schema        strict JSON schema in response_format (default; the request the paper's models got)
                json_schema_array  as json_schema, keyed answer/verdict maps sent as arrays (the google form), for
                                   servers that reject schemas with many properties
                json_object        JSON mode; the schema is appended to the request as text
                prompt_only        no response_format; the schema is appended as text and the JSON is taken from the
                                   reply (fenced or surrounded by text)
              EECBENCH_API_MAX_TOKENS sets max_tokens; reasoning effort "none" sends no reasoning_effort.
Every reply is validated against the stage's schema by the stage itself; the validation-repair loop sends the errors
back to the model.
"""
import argparse, base64, copy, json, os, socket, sys, urllib.error, urllib.request
from pathlib import Path

CONFIG_DIR = Path.home() / '.config/uec-bench'
PROVIDERS = {
    'openai': dict(url='https://api.openai.com/v1/responses', key_env='EECBENCH_OPENAI_API_KEY', std_env='OPENAI_API_KEY',
                   key_file_env='EECBENCH_OPENAI_KEY_FILE', key_file=CONFIG_DIR / 'openai.key', backend='openai_api'),
    # OpenRouter: the same Responses API request, model "openai/<model>", provider routing pinned to OpenAI without
    # fallbacks and only to endpoints that support every request parameter; previous_response_id is rejected there.
    # The billed cost OpenRouter returns is recorded as usage.cost_usd.
    'openrouter': dict(url='https://openrouter.ai/api/v1/responses', key_env='EECBENCH_OPENROUTER_API_KEY',
                       std_env='OPENROUTER_API_KEY', key_file_env='EECBENCH_OPENROUTER_KEY_FILE',
                       key_file=CONFIG_DIR / 'openrouter.key', backend='openrouter_api'),
    # Google (paper's Gemini run): the Responses request below is translated message by message (developer -> system,
    # text and labelled images in the same order, trailing text as a second user message), with the same strict
    # json_schema output and reasoning effort; prompt_cache_key has no equivalent there and is not sent. Stateless.
    # Usage: output = total - prompt tokens (thinking included, as Google bills it). Google returns no billed amount.
    'google': dict(url=None, key_env='EECBENCH_GEMINI_API_KEY', std_env='GEMINI_API_KEY',
                   key_file_env='EECBENCH_GEMINI_KEY_FILE', key_file=CONFIG_DIR / 'gemini.key',
                   backend='google_gemini_openai_compatible'),
    'compatible': dict(url=None, key_env=None, std_env=None, key_file_env='EECBENCH_API_KEY_FILE',
                       key_file=CONFIG_DIR / 'api.key', backend='openai_compatible_chat'),
}
CHAT_PROVIDERS = ('google', 'compatible')
GOOGLE_MAX_TOKENS = 65536  # Gemini 3.8 Flash's output limit
STRUCTURED_OUTPUT = ('json_schema', 'json_schema_array', 'json_object', 'prompt_only')
SCHEMA_INSTRUCTION = ('Reply with exactly one JSON object and no other text. The object must conform to this JSON '
                      'schema:\n')


def endpoint(name):
    if name == 'google':
        return (os.environ.get('GEMINI_OPENAI_BASE_URL')
                or 'https://generativelanguage.googleapis.com/v1beta/openai/').rstrip('/') + '/chat/completions'
    if name == 'compatible':
        base = (os.environ.get('EECBENCH_API_BASE_URL') or '').strip().rstrip('/')
        if not base:
            raise RuntimeError('Provider compatible needs EECBENCH_API_BASE_URL (e.g. http://localhost:8000/v1)')
        return base if base.endswith('/chat/completions') else base + '/chat/completions'
    return PROVIDERS[name]['url']


def key_names(name):
    if name == 'compatible':
        return [os.environ.get('EECBENCH_API_KEY_ENV') or 'UEC_API_KEY']
    spec = PROVIDERS[name]
    return [spec['key_env'], spec['std_env']]


def key(name=None):
    name = name or provider()
    spec = PROVIDERS[name]
    for env in key_names(name):
        value = os.environ.get(env)
        if value and value.strip():
            return value.strip()
    path = Path(os.environ.get(spec['key_file_env']) or spec['key_file'])
    if not path.is_file():
        raise RuntimeError(f"API key unavailable: set {key_names(name)[-1]} or write the key to {path}")
    value = path.read_text().strip()
    if not value:
        raise RuntimeError('Configured API key file is empty')
    return value


def redact(text, name):
    try:
        secret = key(name)
    except Exception:  # noqa: BLE001 - no key, nothing to redact
        return text
    return text.replace(secret, '[REDACTED]') if secret else text


def provider():
    name = os.environ.get('EECBENCH_API_PROVIDER', 'openai').strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f'EECBENCH_API_PROVIDER must be one of {sorted(PROVIDERS)}')
    return name


def chat_messages(messages):
    """Chat Completions messages from the Responses-style messages (same order; developer -> system)."""
    chat = []
    for message in messages:
        parts = []
        for part in message['content']:
            if part['type'] == 'input_text':
                parts.append(dict(type='text', text=part['text']))
            elif part['type'] == 'input_image':
                parts.append(dict(type='image_url', image_url=dict(url=part['image_url'], detail=part.get('detail', 'high'))))
            else:
                raise ValueError(f"Unsupported content part {part['type']!r}")
        if message['role'] == 'developer':
            if any(p['type'] != 'text' for p in parts):
                raise ValueError('A developer message holds text only')
            chat.append(dict(role='system', content=''.join(p['text'] for p in parts)))
        else:
            chat.append(dict(role=message['role'], content=parts))
    return chat


def google_body(model, messages, effort, schema):
    """Chat Completions body for Google's OpenAI-compatible endpoint (the paper's Gemini request)."""
    return dict(model=model, messages=chat_messages(messages), reasoning_effort=effort, max_tokens=GOOGLE_MAX_TOKENS,
                response_format=dict(type='json_schema', json_schema=dict(name='eec_stage_output', schema=schema,
                                                                          strict=True)))


def compatible_body(model, messages, effort, schema, form, max_tokens=None):
    """Chat Completions body for a generic OpenAI-compatible endpoint."""
    chat = chat_messages(messages)
    if form in ('json_object', 'prompt_only'):
        chat.append(dict(role='user', content=[dict(type='text', text=SCHEMA_INSTRUCTION + json.dumps(schema))]))
    body = dict(model=model, messages=chat)
    if effort and effort != 'none':
        body['reasoning_effort'] = effort
    if max_tokens:
        body['max_tokens'] = int(max_tokens)
    if form in ('json_schema', 'json_schema_array'):
        body['response_format'] = dict(type='json_schema', json_schema=dict(name='eec_stage_output', schema=schema,
                                                                            strict=True))
    elif form == 'json_object':
        body['response_format'] = dict(type='json_object')
    return body


def chat_usage(usage, strict=True):
    prompt = int(usage.get('prompt_tokens') or 0)
    completion = int(usage.get('completion_tokens') or 0)
    total = int(usage.get('total_tokens') or prompt + completion)
    if total < prompt + completion:
        if strict:
            raise ValueError('Inconsistent Gemini token usage')
        total = prompt + completion
    details = usage.get('completion_tokens_details') or {}
    return dict(input_tokens=prompt, cached_input_tokens=int((usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0),
                output_tokens=total - prompt,
                reasoning_output_tokens=int(details.get('reasoning_tokens') or (total - prompt - completion)))


def extract_json(text):
    """The JSON object of a reply that may be fenced (```json ... ```) or surrounded by text."""
    stripped = text.strip()
    if stripped.startswith('```'):
        stripped = stripped.split('\n', 1)[1] if '\n' in stripped else ''
        stripped = stripped.rsplit('```', 1)[0].strip()
    try:
        json.loads(stripped)
        return stripped
    except ValueError:
        start, end = stripped.find('{'), stripped.rfind('}')
        if start == -1 or end <= start:
            raise
        candidate = stripped[start:end + 1]
        json.loads(candidate)
        return candidate


# Array output form (paper's Gemini run; also compatible json_schema_array). Google rejects a strict schema with many
# keyed properties (probe: 3 accepted, 40 rejected, with or without $ref), which the V-L answers (one property per
# requirement ID) and the review verdicts (one per issue ID) use. Each such keyed map is sent as an array of rows that
# carry the ID (requirement_id / issue_id, from an enum of the keys) next to the unchanged row content, and the reply is
# decoded back to the keyed object before it is written. A missing ID stays missing and a repeated ID is dropped
# entirely, so the stage's validation against the original schema reports both and the validation-repair loop asks
# again. Prompts, rules and decoded content are unchanged; all other $refs are inlined.
KEYED_FIELDS = {'answers': 'requirement_id', 'verdicts': 'issue_id'}


def _inline(node, defs):
    if isinstance(node, dict):
        if '$ref' in node:
            return _inline(copy.deepcopy(defs[node['$ref'].split('/')[-1]]), defs)
        return {k: _inline(v, defs) for k, v in node.items() if k != '$defs'}
    if isinstance(node, list):
        return [_inline(v, defs) for v in node]
    return node


def google_wire_schema(schema):
    """(wire schema, transforms): top-level keyed maps -> arrays of ID-carrying rows; else unchanged."""
    defs, props = schema.get('$defs', {}), schema.get('properties', {})
    wire, transforms = copy.deepcopy(schema), {}
    for field, id_field in KEYED_FIELDS.items():
        node = props.get(field)
        if not (isinstance(node, dict) and node.get('type') == 'object' and isinstance(node.get('properties'), dict)
                and node['properties'] and node.get('required') == list(node['properties'])
                and node.get('additionalProperties') is False
                and all(isinstance(v, dict) and set(v) == {'$ref'} for v in node['properties'].values())):
            continue
        groups = {}
        for key_name, ref in node['properties'].items():
            groups.setdefault(ref['$ref'], []).append(key_name)
        alternatives = []
        for ref, keys in groups.items():
            row = _inline({'$ref': ref}, defs)
            for alt in (row['anyOf'] if 'anyOf' in row else [row]):
                if alt.get('type') != 'object' or id_field in alt.get('properties', {}):
                    raise ValueError(f'Cannot add {id_field} to a row of {field}')
                alternatives.append(dict(alt, properties={id_field: dict(type='string', enum=keys), **alt['properties']},
                                         required=[id_field] + list(alt.get('required', []))))
        wire['properties'][field] = dict(type='array', items=alternatives[0] if len(alternatives) == 1
                                         else dict(anyOf=alternatives))
        transforms[field] = dict(id_field=id_field, keys=list(node['properties']))
    return (_inline(wire, defs), transforms) if transforms else (schema, {})


def google_decode(value, transforms):
    """The keyed object of a reply in the array form, and what was dropped."""
    notes = {}
    for field, t in transforms.items():
        rows = value.get(field) if isinstance(value, dict) else None
        if not isinstance(rows, list):
            continue  # left as it is: validation against the original schema reports it
        seen = {}
        for row in rows:
            seen.setdefault(row.get(t['id_field']) if isinstance(row, dict) else None, []).append(row)
        value[field] = {k: {f: v for f, v in seen[k][0].items() if f != t['id_field']}
                        for k in t['keys'] if len(seen.get(k, [])) == 1}
        notes[field] = dict(rows=len(rows), decoded=len(value[field]),
                            repeated_ids_dropped=sorted(str(k) for k, v in seen.items() if len(v) > 1),
                            unknown_ids_dropped=sorted(str(k) for k in seen if k not in t['keys']),
                            missing_ids=[k for k in t['keys'] if k not in seen])
    return value, notes


# Explicit context cache (google only; Google's implicit cache missed the V-V item calls that share a 57k-token prefix).
# For a call with --prompt-role developer, a trailing text and a prompt cache key (the V-V item calls), the instructions
# (system) and the labelled keyframes go into one cachedContents object (native API, TTL 600 s) per identical prefix and
# node; each call sends only its trailing item text and references the cache. The model sees the same system
# instruction, images and item text. The creating call records the cache's tokens as one uncached-input usage row
# (cache_creation: true) with the TTL for a storage estimate. EECBENCH_GOOGLE_EXPLICIT_CACHE=off sends the whole request.
GOOGLE_CACHE_TTL_SECONDS = 600


def google_native_base():
    return endpoint('google').rsplit('/openai/', 1)[0] + '/'


def google_native_parts(chat_parts):
    parts = []
    for p in chat_parts:
        if p['type'] == 'text':
            parts.append(dict(text=p['text']))
        else:
            head, data = p['image_url']['url'].split(',', 1)
            parts.append(dict(inline_data=dict(mime_type=head[len('data:'):].split(';')[0], data=data)))
    return parts


def google_cache_dir():
    import tempfile
    return Path(os.environ.get('EECBENCH_GOOGLE_CACHE_DIR') or Path(tempfile.gettempdir()) / 'uec_bench_google_cache')


def google_cache(model, system_text, user_parts, cache_key, timeout):
    """(cache name, creation usage row or None): one cache per identical prefix, created under a file lock."""
    import fcntl, hashlib, time
    folder = google_cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(json.dumps([model, system_text, user_parts], sort_keys=True).encode()).hexdigest()
    record = folder / f'{digest}.json'
    with open(folder / f'{digest}.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if record.is_file():
            known = json.loads(record.read_text())
            if known['expires_epoch'] - time.time() > 180:
                return known['name'], None
        body = dict(model='models/' + model, systemInstruction=dict(parts=[dict(text=system_text)]),
                    contents=[dict(role='user', parts=google_native_parts(user_parts))], ttl=f'{GOOGLE_CACHE_TTL_SECONDS}s')
        request = urllib.request.Request(google_native_base() + 'cachedContents', data=json.dumps(body).encode(),
                                         headers={'x-goog-api-key': key('google'), 'Content-Type': 'application/json'},
                                         method='POST')
        started = time.time()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as stream:
                created = json.loads(stream.read())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(redact('OpenAI API ' + str(exc.code) + ' (google cache): '
                                      + exc.read().decode(errors='replace'), 'google')) from None
        tokens = int((created.get('usageMetadata') or {}).get('totalTokenCount') or 0)
        record.write_text(json.dumps(dict(name=created['name'], created_epoch=started, expires_epoch=started + GOOGLE_CACHE_TTL_SECONDS,
                                          tokens=tokens, prompt_cache_key=cache_key, expire_time=created.get('expireTime'))))
        return created['name'], dict(input_tokens=tokens, cached_input_tokens=0, output_tokens=0, reasoning_output_tokens=0,
                                     cache_creation=True, cache_ttl_seconds=GOOGLE_CACHE_TTL_SECONDS, cache_name=created['name'])


def google_drop_cache_record(name):
    for record in google_cache_dir().glob('*.json'):
        try:
            if json.loads(record.read_text()).get('name') == name:
                record.unlink()
        except (OSError, ValueError):
            pass


# EECBENCH_INSTRUCTIONS_MESSAGE=developer sends a prompt's fixed instructions (the text before its last
# INPUT block, or before the <shot> block of shot clustering) as a separate developer message and the rest
# as the user message.  The API reuses an identical leading message from its prompt cache across calls,
# but not a shared prefix of one message.  The text is unchanged.  Repair calls (previous response) and
# prompts whose fixed part is too short to be cached stay one user message.  Unset: one user message.
SPLIT_MARKERS = ('\nINPUT:\n', '\n<shot>\n')
MIN_INSTRUCTION_CHARS = 4096
# Seconds to wait for the response before giving up. The longest normal GPT-6 Luna call in 989 calls took 82 s; four
# stalled calls took 913-918 s. A timeout is reported as "OpenAI API timeout", which the callers retry like other
# transient failures. The stalled request may still be billed; its usage is not recorded.
DEFAULT_TIMEOUT_SECONDS = 300
# --trailing-text-file: the file's text is sent as a second user message after the first one (prompt, labels and
# images), so calls that share the first message and differ only in the trailing text can reuse it from the prompt
# cache. --prompt-cache-key: sent as the Responses API prompt_cache_key, which routes requests with the same key to the
# same prompt cache. --prompt-role developer: the whole prompt text (instructions and INPUT) is sent as a developer
# message and the labelled images as the user message. GPT-6 Luna serves an identical leading developer message from the
# prompt cache, but neither a shared prefix of a user message nor images in a user message followed by a different
# message, and a developer message cannot hold images.


def timeout_seconds():
    value = float(os.environ.get('EECBENCH_API_TIMEOUT_SECONDS', DEFAULT_TIMEOUT_SECONDS))
    if value <= 0:
        raise ValueError('EECBENCH_API_TIMEOUT_SECONDS must be positive')
    return value


def parse(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output-schema', required=True)
    parser.add_argument('--output-last-message', required=True)
    parser.add_argument('--image', action='append', default=[])
    # Optional text label sent immediately before each image (same order).
    parser.add_argument('--image-label', action='append', default=[])
    parser.add_argument('--previous-response-id')
    parser.add_argument('--trailing-text-file')
    parser.add_argument('--prompt-cache-key')
    parser.add_argument('--prompt-role', choices=('user', 'developer'), default='user')
    parser.add_argument('-c', action='append', default=[])
    parser.add_argument('rest', nargs='*')
    args, _ = parser.parse_known_args(argv)
    effort = 'medium'
    for item in args.c:
        if item.startswith('model_reasoning_effort='):
            effort = item.split('=', 1)[1].strip().strip('"')
    return args, effort


def output_text(response):
    if response.get('output_text'):
        return response['output_text']
    for item in response.get('output', []):
        for part in item.get('content', []):
            if part.get('type') in ('output_text', 'text') and part.get('text'):
                return part['text']
    raise RuntimeError('Responses API returned no output text')


def build_content(prompt, images, labels):
    if labels and len(labels) != len(images):
        raise ValueError(f'{len(labels)} image labels for {len(images)} images')
    content = [dict(type='input_text', text=prompt)]
    for index, image in enumerate(images):
        if labels:
            content.append(dict(type='input_text', text=labels[index]))
        path = Path(image)
        mime = 'image/jpeg' if path.suffix.lower() in ('.jpg', '.jpeg') else 'image/png'
        encoded = base64.b64encode(path.read_bytes()).decode('ascii')
        content.append(dict(type='input_image', image_url=f'data:{mime};base64,{encoded}', detail='high'))
    return content


def split_instructions(prompt, previous_response_id=None):
    if os.environ.get('EECBENCH_INSTRUCTIONS_MESSAGE', '').strip() != 'developer' or previous_response_id:
        return None, prompt
    for marker in SPLIT_MARKERS:
        index = prompt.rfind(marker)
        if index >= MIN_INSTRUCTION_CHARS:
            return prompt[:index], prompt[index + 1:]
    return None, prompt


def structured_output_form(name):
    if name == 'google':
        return 'json_schema_array'
    form = os.environ.get('EECBENCH_STRUCTURED_OUTPUT', 'json_schema').strip().lower()
    if form not in STRUCTURED_OUTPUT:
        raise ValueError(f'EECBENCH_STRUCTURED_OUTPUT must be one of {STRUCTURED_OUTPUT}')
    return form


def main():
    argv = sys.argv[1:]
    if 'exec' in argv:
        argv = argv[argv.index('exec') + 1:]
    args, effort = parse(argv)
    prompt = sys.stdin.read()
    schema = json.loads(Path(args.output_schema).read_text())
    if args.prompt_role == 'developer' and not args.previous_response_id:
        instructions, content = prompt, build_content('', args.image, args.image_label)[1:]
    else:
        instructions, user_text = split_instructions(prompt, args.previous_response_id)
        content = build_content(user_text, args.image, args.image_label)
    messages = [dict(role='user', content=content)] if content else []
    trailing = Path(args.trailing_text_file).read_text() if args.trailing_text_file else None
    if trailing:
        messages.append(dict(role='user', content=[dict(type='input_text', text=trailing)]))
    if instructions:
        messages.insert(0, dict(role='developer', content=[dict(type='input_text', text=instructions)]))
    model = os.environ.get('EECBENCH_API_MODEL', 'gpt-6-luna')
    name = provider()
    spec = PROVIDERS[name]
    url = endpoint(name)
    wire_model = 'openai/' + model if name == 'openrouter' and '/' not in model else model
    transforms, cache, form = {}, None, None
    if name in CHAT_PROVIDERS:
        if args.previous_response_id:
            raise RuntimeError(f'Provider {name} (Chat Completions) is stateless: previous_response_id is not supported')
        form = structured_output_form(name)
        wire_schema, transforms = google_wire_schema(schema) if form == 'json_schema_array' else (schema, {})
        if name == 'google':
            body = google_body(wire_model, messages, effort, wire_schema)
        else:
            body = compatible_body(wire_model, messages, effort, wire_schema, form,
                                   os.environ.get('EECBENCH_API_MAX_TOKENS') or None)
        if transforms:
            Path(args.output_last_message).with_name('google_wire_schema.json').write_text(json.dumps(wire_schema, indent=1))
        if (name == 'google' and args.prompt_role == 'developer' and args.prompt_cache_key and trailing
                and len(body['messages']) == 3
                and os.environ.get('EECBENCH_GOOGLE_EXPLICIT_CACHE', 'on').strip().lower() != 'off'):
            system, images, item = body['messages']
            cache_name, creation = google_cache(wire_model, system['content'], images['content'], args.prompt_cache_key,
                                                timeout_seconds())
            if creation:  # printed first, so a retried call's renamed log keeps it
                print(json.dumps(dict(type='turn.completed', usage=creation, backend=spec['backend'], model=model,
                                      wire_model=wire_model, kind='cache_creation')), flush=True)
            body['messages'] = [item]
            body['extra_body'] = dict(google=dict(cached_content=cache_name))
            cache = dict(name=cache_name, created_here=bool(creation), ttl_seconds=GOOGLE_CACHE_TTL_SECONDS)
    else:
        body = dict(model=wire_model, input=messages, reasoning=dict(effort=effort),
                    text=dict(format=dict(type='json_schema', name='eec_stage_output', schema=schema, strict=True)))
    if name == 'openrouter':
        if args.previous_response_id:
            raise RuntimeError('OpenRouter Responses API is stateless: previous_response_id is not supported')
        body['provider'] = dict(order=['openai'], allow_fallbacks=False, require_parameters=True)
    if args.previous_response_id:
        body['previous_response_id'] = args.previous_response_id
    if args.prompt_cache_key and name not in CHAT_PROVIDERS:
        body['prompt_cache_key'] = args.prompt_cache_key
    Path(args.output_last_message).with_name('api_request.json').write_text(json.dumps(dict(
        backend=spec['backend'], model=model, wire_model=wire_model, provider_routing=body.get('provider'), reasoning=effort,
        image_count=len(args.image), image_labels=args.image_label or None,
        previous_response_id=args.previous_response_id,
        instructions_message='developer' if instructions else None,
        instructions_chars=len(instructions) if instructions else None,
        trailing_text_chars=len(trailing) if trailing else None, prompt_cache_key=args.prompt_cache_key,
        prompt_role=args.prompt_role,
        **(dict(endpoint=url, wire_format='chat_completions', developer_message_sent_as='system',
                prompt_cache_key_sent=False, max_tokens=body.get('max_tokens'), explicit_cache=cache,
                structured_output=form, reasoning_effort_sent=body.get('reasoning_effort'),
                wire_output_form={f: dict(id_field=v['id_field'], keys=len(v['keys'])) for f, v in transforms.items()} or None)
           if name in CHAT_PROVIDERS else {}),
        schema_path=str(Path(args.output_schema).resolve())), indent=2))
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
        headers={'Authorization': 'Bearer ' + key(name), 'Content-Type': 'application/json'}, method='POST')
    timeout = timeout_seconds()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as stream:
            response = json.loads(stream.read())
    except urllib.error.HTTPError as exc:
        # The "OpenAI API <code>" prefix is what the transient-error retry matches, for every provider.
        text = redact('OpenAI API ' + str(exc.code) + f' ({name}): ' + exc.read().decode(errors='replace'), name)
        if cache and exc.code in (400, 403, 404) and 'cache' in text.lower():
            # expired or missing cache: forget it, and let the transport retry create a new one
            google_drop_cache_record(cache['name'])
            raise RuntimeError('OpenAI API incomplete (google): cached content unavailable; ' + text[:300]) from None
        raise RuntimeError(text) from None
    except (TimeoutError, socket.timeout) as exc:
        raise RuntimeError(f'OpenAI API timeout: no response within {timeout:g} s') from exc
    if name in CHAT_PROVIDERS:
        return chat_reply(args, response, model, wire_model, effort, spec, name, transforms, form)
    usage = response.get('usage') or {}
    record = dict(input_tokens=usage.get('input_tokens', 0),
                  cached_input_tokens=(usage.get('input_tokens_details') or {}).get('cached_tokens', 0),
                  output_tokens=usage.get('output_tokens', 0),
                  reasoning_output_tokens=(usage.get('output_tokens_details') or {}).get('reasoning_tokens', 0))
    if usage.get('cost') is not None:  # OpenRouter: billed amount of this call in USD
        record['cost_usd'] = usage['cost']
    meta = dict(api_response_id=response.get('id'), backend=spec['backend'], model=model, wire_model=wire_model, reasoning=effort)
    # A response cut off before the end (status "incomplete", or strict-schema output that is not complete JSON) is a
    # transport failure; the "OpenAI API incomplete" prefix makes the callers retry it like other transient failures.
    # The cut-off call is still billed: its usage goes out as a "response.incomplete" event, which the retry keeps.
    # A reply with status "failed" and no output text is the same kind of transport failure.
    Path(args.output_last_message).with_name('api_response_meta.json').write_text(json.dumps(dict(
        id=response.get('id'), status=response.get('status'), incomplete_details=response.get('incomplete_details'),
        error=response.get('error')), indent=2))
    problem, text = None, None
    if response.get('status') not in (None, 'completed'):
        problem = (f"status {response.get('status')}, "
                   f"{response.get('incomplete_details') or str(response.get('error'))[:300]}")
    else:
        try:
            text = output_text(response)
            json.loads(text)
        except RuntimeError as exc:
            problem = str(exc)
        except ValueError as exc:
            problem = f'output is not complete JSON ({exc})'
    if problem:
        print(json.dumps(dict(type='response.incomplete', usage=record, **meta)), flush=True)
        raise RuntimeError(f'OpenAI API incomplete ({name}): {problem}')
    Path(args.output_last_message).write_text(text)
    print(json.dumps(dict(type='turn.completed', usage=record, **meta)), flush=True)


def chat_reply(args, response, model, wire_model, effort, spec, name, transforms=None, form=None):
    """Same files and events as the Responses path: api_response_meta.json, the output text, and one usage event."""
    strict = name == 'google'
    record = chat_usage(response.get('usage') or {}, strict=strict)
    served = response.get('model')
    meta = dict(api_response_id=response.get('id'), backend=spec['backend'], model=model, wire_model=wire_model,
                served_model=served, reasoning=effort)
    choices = response.get('choices') or []
    choice = choices[0] if choices else {}
    message = choice.get('message') or {}
    finish = choice.get('finish_reason')
    Path(args.output_last_message).with_name('api_response_meta.json').write_text(json.dumps(dict(
        id=response.get('id'), served_model=served, finish_reason=finish,
        usage_raw=response.get('usage'), error=response.get('error')), indent=2))
    problem, text = None, None
    cut_off = (finish != 'stop') if strict else (str(finish).lower() in ('length', 'max_tokens', 'content_filter'))
    if len(choices) != 1 or cut_off or message.get('tool_calls'):
        problem = f"finish_reason {finish!r}, {len(choices)} choices"
    elif strict and served and str(served).split('/')[-1] != model:
        # A different served model is not a transient failure: it is never retried.
        print(json.dumps(dict(type='response.incomplete', usage=record, **meta)), flush=True)
        raise RuntimeError(f'Unexpected served model {served!r} for {model!r}')
    else:
        text = message.get('content')
        try:
            if not isinstance(text, str) or not text:
                raise RuntimeError('Chat Completions returned no message content')
            if strict:
                value = json.loads(text)
            else:
                text = extract_json(text)
                value = json.loads(text)
            if transforms:  # array form back to the keyed object (google_wire_schema)
                Path(args.output_last_message).with_name('google_wire_output.json').write_text(text)
                value, notes = google_decode(value, transforms)
                text = json.dumps(value, ensure_ascii=False)
                meta_path = Path(args.output_last_message).with_name('api_response_meta.json')
                meta_path.write_text(json.dumps(dict(json.loads(meta_path.read_text()), decoded=notes), indent=2))
        except RuntimeError as exc:
            problem = str(exc)
        except ValueError as exc:
            problem = f'output is not complete JSON ({exc})'
    if problem:
        print(json.dumps(dict(type='response.incomplete', usage=record, **meta)), flush=True)
        raise RuntimeError(f'OpenAI API incomplete ({name}): {problem}')
    Path(args.output_last_message).write_text(text)
    print(json.dumps(dict(type='turn.completed', usage=record, **meta)), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        name = os.environ.get('EECBENCH_API_PROVIDER', 'openai').strip().lower()
        known = name in PROVIDERS
        print(json.dumps(dict(type='error', message=redact(str(exc), name) if known else str(exc),
                              backend=PROVIDERS[name if known else 'openai']['backend'])), flush=True)
        raise
