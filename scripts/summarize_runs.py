#!/usr/bin/env python3
"""Summarize a runs folder of scripts/run_server_eval.py: mean scores per model, token usage and API cost.

Scores come from each finished task's results/episode_scoring/result.json (UEC, V-L, V-V within-shot, cross-shot,
overall). Usage is every API response recorded in the per-call event logs (events.jsonl) of the task's prepared case
(frontend) and results (evaluation stages), each response counted once. Cost: the billed amount when every call
carries one (OpenRouter usage.cost_usd); otherwise an estimate at the list price of each stage group's model (scripts/model_config.py),
labelled as such, or no estimate for a model without a known price. The evaluator configuration comes from
<runs>/evaluator_config.json. Writes <runs>/summary_scores.json.
"""
import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_config  # noqa: E402


def read(path):
    return json.loads(Path(path).read_text())


def calls(task_dir):
    """One row per API response, from the per-call event logs (events.jsonl, and the renamed logs of retried calls):
    replies that failed validation or were cut off are billed too, and only these logs hold all of them."""
    seen, rows = set(), []
    for group, root in (('frontend', task_dir / 'prepare' / 'case'), ('evaluation', task_dir / 'results')):
        if not root.is_dir():
            continue
        for log in sorted(root.rglob('events.jsonl*')):
            for number, line in enumerate(log.read_text(errors='replace').splitlines()):
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                usage = event.get('usage') if isinstance(event, dict) else None
                if event.get('type') not in ('turn.completed', 'response.incomplete') or not isinstance(usage, dict):
                    continue
                key = (event.get('api_response_id') or (usage.get('cache_name') and f"cache:{usage['cache_name']}")
                       or f'{log}#{number}')
                if key in seen:
                    continue
                seen.add(key)
                rows.append(dict(group=group, input=int(usage.get('input_tokens') or 0),
                                 cached=int(usage.get('cached_input_tokens') or 0),
                                 output=int(usage.get('output_tokens') or 0), billed=usage.get('cost_usd')))
    return rows


def totals(rows, config):
    t = dict(calls=len(rows), input_tokens=sum(r['input'] for r in rows), cached_input_tokens=sum(r['cached'] for r in rows),
             output_tokens=sum(r['output'] for r in rows))
    estimate, bases = 0.0, {}
    for group in ('frontend', 'evaluation'):
        part = [dict(input_tokens=r['input'], cached_input_tokens=r['cached'], output_tokens=r['output'])
                for r in rows if r['group'] == group]
        if not part:
            continue
        c = model_config.cost(part, config[group]['model'])
        bases[group] = c['pricing_basis']
        estimate = None if estimate is None or c['estimated_usd'] is None else estimate + c['estimated_usd']
    t['estimated_usd'] = None if estimate is None else round(estimate, 4)
    t['pricing_basis'] = bases
    billed = [r['billed'] for r in rows if r['billed'] is not None]
    t['billed_usd'] = round(sum(billed), 4) if rows and len(billed) == len(rows) else None
    return t


def flatten(scores):
    vv = scores.get('v_v') or {}
    return dict(uec=scores.get('uec'), v_l=scores.get('v_l'), v_v_within=vv.get('within_shot'),
                v_v_cross=vv.get('cross_shot'), v_v=vv.get('overall'))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', type=Path)
    a = p.parse_args()
    config_path = a.runs / 'evaluator_config.json'
    config = json.loads(config_path.read_text()) if config_path.is_file() else model_config.resolve()
    print(f"Evaluator: {config['description']}" + (f" (frontend reused from {config['frontend_from']}; its usage is "
                                                    f"counted there)" if config.get('frontend_from') else ''))
    if config.get('note'):
        print(config['note'])
    per_model = collections.defaultdict(lambda: dict(scores=collections.defaultdict(list), calls=[], tasks=0))
    for task_dir in sorted(x for x in a.runs.iterdir() if x.is_dir() and (x / 'stages' / 'pipeline.done').is_file()):
        result = read(task_dir / 'results' / 'episode_scoring' / 'result.json')
        meta_path = task_dir / 'prepare' / 'case' / 'benchmark_metadata.json'
        model = read(meta_path)['model_name'] if meta_path.is_file() else task_dir.name.split('__')[-1]
        entry = per_model[model]
        entry['tasks'] += 1
        for key, value in flatten(result.get('scores') or {}).items():
            if value is not None:
                entry['scores'][key].append(value)
        entry['calls'] += calls(task_dir)
    out = {}
    for model, entry in sorted(per_model.items()):
        usage = totals(entry['calls'], config)
        out[model] = dict(videos=entry['tasks'],
                          mean_scores={k: round(statistics.mean(v), 2) for k, v in entry['scores'].items()},
                          usage=usage, evaluator=dict(config=config['config'], description=config['description'],
                                                      paper_configuration=config['paper_configuration'],
                                                      frontend_from=config.get('frontend_from')))
        cost = (f"billed USD {usage['billed_usd']:.4f}" if usage['billed_usd'] is not None
                else f"estimated USD {usage['estimated_usd']:.4f} (list price, not a bill)"
                if usage['estimated_usd'] is not None else 'cost unavailable (no price for the model)')
        s = out[model]['mean_scores']
        print(f"{model}: {entry['tasks']} videos | UEC {s.get('uec')} | V-L {s.get('v_l')} | V-V within "
              f"{s.get('v_v_within')} cross {s.get('v_v_cross')} | {usage['calls']} calls, "
              f"{usage['input_tokens']} input ({usage['cached_input_tokens']} cached) + {usage['output_tokens']} "
              f"output tokens, {cost}")
    (a.runs / 'summary_scores.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
