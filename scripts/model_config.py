#!/usr/bin/env python3
"""Evaluator model configuration: which API, model and reasoning effort each group of stages uses.

Two stage groups have their own setting:
  frontend    entity discovery: shot clustering, prompt binding, background objects, cross-shot matching
  evaluation  V-L and V-V detection, the unspecified-object check, verification and severity scoring

Presets reproduce the configurations reported in the paper:
  paper              every call GPT-6 Luna at low effort (main results)
  paper-luna-medium  frontend GPT-6 Luna low, evaluation stages GPT-6 Luna medium
  paper-gemini       frontend GPT-6 Luna low, evaluation stages Gemini 3.8 Flash medium through Google's API
In the paper the two variants reused the entity ledgers of the Luna-low run; run_server_eval.py --frontend-from does
the same. GPT-6 Luna runs through --provider openai (default) or openrouter.

Any other setting is a custom configuration: --provider openai | openrouter | google | compatible, --model and
--reasoning for the evaluation stages, optionally --frontend-provider/--frontend-model/--frontend-reasoning (default:
the evaluation setting). Provider compatible is any OpenAI-compatible Chat Completions endpoint (--base-url,
--api-key-env, --structured-output). Scores of a custom configuration are not comparable with the paper's tables.

Each stage reads its model from the environment the pipeline sets for it (stage_model()).
"""
import os

PROVIDERS = ('openai', 'openrouter', 'google', 'compatible')
GPT_PROVIDERS = ('openai', 'openrouter')
DEFAULT_MODEL, DEFAULT_REASONING = 'gpt-6-luna', 'low'
PROVIDER_DEFAULT_MODEL = {'openai': DEFAULT_MODEL, 'openrouter': DEFAULT_MODEL, 'google': 'gemini-3.8-flash'}
REASONING_LEVELS = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh')
STRUCTURED_OUTPUT = ('json_schema', 'json_schema_array', 'json_object', 'prompt_only')
DEFAULT_KEY_ENV = 'UEC_API_KEY'
FRONTEND_STAGES = ('detect', 'bg_discover', 'bg_choose', 'redetect', 'match')
EVALUATION_STAGES = ('vl_detection', 'vv_detection', 'vv_plugin', 'vl_review', 'vv_review', 'episode_scoring',
                     'issue_discovery', 'issue_review')
GPT = 'gpt'  # in a preset: the provider chosen for GPT-6 Luna (--provider openai or openrouter)
PRESETS = {
    'paper': dict(frontend=(GPT, 'gpt-6-luna', 'low'), evaluation=(GPT, 'gpt-6-luna', 'low'),
                  description='GPT-6 Luna, low effort, every stage (the paper\'s main configuration)'),
    'paper-luna-medium': dict(frontend=(GPT, 'gpt-6-luna', 'low'), evaluation=(GPT, 'gpt-6-luna', 'medium'),
                              description='frontend GPT-6 Luna low; evaluation stages GPT-6 Luna medium'),
    'paper-gemini': dict(frontend=(GPT, 'gpt-6-luna', 'low'), evaluation=('google', 'gemini-3.8-flash', 'medium'),
                         description='frontend GPT-6 Luna low; evaluation stages Gemini 3.8 Flash medium (Google API)'),
}
DEFAULT_PRESET = 'paper'
# Standard prices, USD per million tokens: uncached input, cached input (a subset of input), output. Estimates, not
# bills. Gemini 3.8 Flash: Google's paid tier as listed by third-party price trackers on 2026-11-14; Google also bills
# explicit-cache storage, which these estimates leave out. EECBENCH_PRICE_USD_PER_M="in,cached,out" sets the price of
# any model.
PRICES = {
    'gpt-6-luna': (0.10, 0.01, 0.50, 'GPT-6 Luna standard API price'),
    'gemini-3.8-flash': (0.75, 0.075, 3.75, 'Gemini 3.8 Flash standard API price (Google paid tier, third-party '
                                            'listing of 2026-11-14; cache storage not included)'),
}


def stage_model():
    """(model, reasoning effort) of the running stage, from the environment the pipeline sets."""
    model = os.environ.get('EECBENCH_API_MODEL', DEFAULT_MODEL).strip()
    reasoning = os.environ.get('EECBENCH_API_REASONING', DEFAULT_REASONING).strip().lower()
    if not model:
        raise ValueError('EECBENCH_API_MODEL is empty')
    if reasoning not in REASONING_LEVELS:
        raise ValueError(f'EECBENCH_API_REASONING must be one of {REASONING_LEVELS}')
    return model, reasoning


def price(model):
    """(uncached, cached, output, basis) in USD per million tokens, or None when no price is known."""
    override = os.environ.get('EECBENCH_PRICE_USD_PER_M', '').strip()
    if override:
        values = [float(v) for v in override.split(',')]
        if len(values) != 3 or min(values) < 0:
            raise ValueError('EECBENCH_PRICE_USD_PER_M must be "uncached,cached,output" in USD per million tokens')
        return (*values, 'user-supplied price (EECBENCH_PRICE_USD_PER_M)')
    return PRICES.get(model.split('/')[-1])


def cost(usage, model):
    """Estimated USD of usage rows at the price of model; None when no price is known."""
    rows = [row for row in usage if isinstance(row, dict)]
    total = sum(int(row.get('input_tokens') or 0) for row in rows)
    cached = sum(int(row.get('cached_input_tokens') or 0) for row in rows)
    output = sum(int(row.get('output_tokens') or 0) for row in rows)
    known = price(model)
    out = dict(input_tokens=total, cached_input_tokens=cached, uncached_input_tokens=total - cached,
               output_tokens=output)
    if known is None:
        return dict(out, estimated_usd=None, pricing_basis=f'no price known for {model}; set EECBENCH_PRICE_USD_PER_M')
    p_in, p_cached, p_out, basis = known
    return dict(out, estimated_usd=round(((total - cached) * p_in + cached * p_cached + output * p_out) / 1e6, 9),
                pricing_basis=f'{basis}: USD {p_in:g}/M uncached input, {p_cached:g}/M cached input, {p_out:g}/M '
                              f'output; cached input is a subset of input; estimate, not billed amount.')


def _spec(provider, model, reasoning, compat):
    if provider not in PROVIDERS:
        raise ValueError(f'provider must be one of {PROVIDERS}')
    if not model:
        raise ValueError(f'provider {provider} needs --model')
    if reasoning not in REASONING_LEVELS:
        raise ValueError(f'reasoning effort must be one of {REASONING_LEVELS}')
    spec = dict(provider=provider, model=model, reasoning=reasoning)
    if provider == 'compatible':
        if not compat.get('base_url'):
            raise ValueError('provider compatible needs --base-url')
        form = compat.get('structured_output') or 'json_schema'
        if form not in STRUCTURED_OUTPUT:
            raise ValueError(f'--structured-output must be one of {STRUCTURED_OUTPUT}')
        spec.update(base_url=compat['base_url'], api_key_env=compat.get('api_key_env') or DEFAULT_KEY_ENV,
                    structured_output=form, max_output_tokens=compat.get('max_output_tokens'))
    return spec


def resolve(preset=None, provider=None, model=None, reasoning=None, frontend_provider=None, frontend_model=None,
            frontend_reasoning=None, base_url=None, api_key_env=None, structured_output=None, max_output_tokens=None):
    """The configuration for both stage groups, from a preset or from explicit settings."""
    compat = dict(base_url=base_url, api_key_env=api_key_env, structured_output=structured_output,
                  max_output_tokens=max_output_tokens)
    explicit = any(v is not None for v in (model, reasoning, frontend_provider, frontend_model, frontend_reasoning))
    if explicit or (provider is not None and provider not in GPT_PROVIDERS):
        if preset not in (None, 'custom'):
            raise ValueError(f'--preset {preset} fixes the models; drop --model/--reasoning/--frontend-* or the preset')
        provider = provider or 'openai'
        model = model or PROVIDER_DEFAULT_MODEL.get(provider)
        evaluation = _spec(provider, model, reasoning or DEFAULT_REASONING, compat)
        fp = frontend_provider or provider
        frontend = _spec(fp, frontend_model or (model if fp == provider else PROVIDER_DEFAULT_MODEL.get(fp)),
                         frontend_reasoning or (reasoning or DEFAULT_REASONING), compat)
        label = next((name for name, p in PRESETS.items() if _matches(p, frontend, evaluation)), 'custom')
    else:
        label = preset or DEFAULT_PRESET
        if label not in PRESETS:
            raise ValueError(f'--preset must be one of {sorted(PRESETS)} (or give --model for a custom setting)')
        gpt = provider or 'openai'
        frontend, evaluation = (_spec(gpt if p == GPT else p, m, r, compat)
                                for p, m, r in (PRESETS[label]['frontend'], PRESETS[label]['evaluation']))
    paper = label in PRESETS
    return dict(config=label, frontend=frontend, evaluation=evaluation, paper_configuration=paper,
                description=PRESETS[label]['description'] if paper else
                f"custom: frontend {describe(frontend)}; evaluation {describe(evaluation)}",
                note=None if paper else 'Custom evaluator models: scores are not comparable with the paper\'s tables.')


def _matches(preset, frontend, evaluation):
    for (p, m, r), spec in ((preset['frontend'], frontend), (preset['evaluation'], evaluation)):
        if (spec['model'], spec['reasoning']) != (m, r) or (spec['provider'] not in GPT_PROVIDERS if p == GPT
                                                             else spec['provider'] != p):
            return False
    return True


def describe(spec):
    return f"{spec['model']} ({spec['reasoning']} effort, {spec['provider']})"


def stage_role(name):
    return 'frontend' if name in FRONTEND_STAGES else 'evaluation' if name in EVALUATION_STAGES else None


def stage_env(spec):
    """Environment variables a stage needs to call the model of spec."""
    env = dict(EECBENCH_CODEX_BACKEND='api', EECBENCH_API_PROVIDER=spec['provider'], EECBENCH_API_MODEL=spec['model'],
               EECBENCH_API_REASONING=spec['reasoning'])
    if spec['provider'] == 'compatible':
        env.update(EECBENCH_API_BASE_URL=spec['base_url'], EECBENCH_API_KEY_ENV=spec['api_key_env'],
                   EECBENCH_STRUCTURED_OUTPUT=spec['structured_output'])
        if spec.get('max_output_tokens'):
            env['EECBENCH_API_MAX_TOKENS'] = str(int(spec['max_output_tokens']))
    return env


def check_keys(config):
    """Raise before any work starts when the key of a provider in config is missing."""
    import eec_api_codex_shim as shim
    for spec in (config['frontend'], config['evaluation']):
        saved = {k: os.environ.get(k) for k in ('EECBENCH_API_KEY_ENV',)}
        try:
            if spec['provider'] == 'compatible':
                os.environ['EECBENCH_API_KEY_ENV'] = spec['api_key_env']
            shim.key(spec['provider'])
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def add_arguments(parser):
    group = parser.add_argument_group('evaluator models (see scripts/model_config.py and the README)')
    group.add_argument('--preset', choices=sorted(PRESETS) + ['custom'], default=None,
                       help=f'Paper configuration (default {DEFAULT_PRESET}); custom with --model')
    group.add_argument('--provider', choices=PROVIDERS, default=None,
                       help='API of the evaluation stages (and of GPT-6 Luna in a preset): openai (default), '
                            'openrouter, google, compatible')
    group.add_argument('--model', help='Evaluation-stage model (custom configuration)')
    group.add_argument('--reasoning', choices=REASONING_LEVELS, help='Evaluation-stage reasoning effort (default low; '
                                                                     'none sends no effort parameter)')
    group.add_argument('--frontend-provider', choices=PROVIDERS, help='Frontend API (default: --provider)')
    group.add_argument('--frontend-model', help='Frontend model (default: --model)')
    group.add_argument('--frontend-reasoning', choices=REASONING_LEVELS, help='Frontend effort (default: --reasoning)')
    group.add_argument('--base-url', help='provider compatible: base URL of an OpenAI-compatible API '
                                          '(e.g. http://localhost:8000/v1)')
    group.add_argument('--api-key-env', help=f'provider compatible: environment variable with the key '
                                             f'(default {DEFAULT_KEY_ENV})')
    group.add_argument('--structured-output', choices=STRUCTURED_OUTPUT,
                       help='provider compatible: json_schema (strict, default), json_schema_array (keyed maps as '
                            'arrays), json_object (JSON mode, schema in the prompt), prompt_only (schema in the prompt)')
    group.add_argument('--max-output-tokens', type=int, help='provider compatible: max_tokens sent with each call')
    group.add_argument('--evaluator-config', help='A resolved configuration file (written by run_server_eval.py)')


def from_args(args):
    if getattr(args, 'evaluator_config', None):
        import json
        from pathlib import Path
        config = json.loads(Path(args.evaluator_config).read_text())
        if any(getattr(args, k, None) is not None for k in ('preset', 'provider', 'model', 'reasoning')):
            raise ValueError('--evaluator-config already fixes the models')
        return config
    return resolve(args.preset, args.provider, args.model, args.reasoning, args.frontend_provider, args.frontend_model,
                   args.frontend_reasoning, args.base_url, args.api_key_env, args.structured_output,
                   args.max_output_tokens)
