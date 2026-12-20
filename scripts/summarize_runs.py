#!/usr/bin/env python3
"""Summarize a runs folder of scripts/run_server_eval.py: mean scores per model, token usage and API cost.

Scores come from each finished task's results/episode_scoring/result.json (UEC, V-L, V-V within-shot, cross-shot,
overall). Usage is every model call recorded in a status.json of the task's prepared case and results, each response
counted once. Cost: the billed amount when every call carries one (OpenRouter usage.cost_usd); otherwise an estimate
at the GPT-6 Luna list price below, labelled as such. Writes <runs>/summary_scores.json.
"""
import argparse
import collections
import json
import statistics
from pathlib import Path

# USD per million tokens (GPT-6 Luna list price): uncached input, cached input, output.
PRICE = dict(uncached=0.10, cached=0.01, output=0.50)


def read(path):
    return json.loads(Path(path).read_text())


def calls(task_dir):
    seen, rows = set(), []
    for root in (task_dir / 'prepare' / 'case', task_dir / 'results'):
        if not root.is_dir():
            continue
        for status_path in sorted(root.rglob('status.json')):
            try:
                status = read(status_path)
            except ValueError:
                continue
            for index, usage in enumerate(status.get('usage') or status.get('known_usage') or []):
                key = usage.get('api_response_id') or f'{status_path}#{index}'
                if key in seen:
                    continue
                seen.add(key)
                rows.append(dict(input=int(usage.get('input_tokens') or 0),
                                 cached=int(usage.get('cached_input_tokens') or 0),
                                 output=int(usage.get('output_tokens') or 0), billed=usage.get('cost_usd')))
    return rows


def totals(rows):
    t = dict(calls=len(rows), input_tokens=sum(r['input'] for r in rows), cached_input_tokens=sum(r['cached'] for r in rows),
             output_tokens=sum(r['output'] for r in rows))
    uncached = t['input_tokens'] - t['cached_input_tokens']
    t['estimated_usd'] = round((uncached * PRICE['uncached'] + t['cached_input_tokens'] * PRICE['cached']
                                + t['output_tokens'] * PRICE['output']) / 1e6, 4)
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
        usage = totals(entry['calls'])
        out[model] = dict(videos=entry['tasks'],
                          mean_scores={k: round(statistics.mean(v), 2) for k, v in entry['scores'].items()},
                          usage=usage, price_basis_usd_per_million=PRICE)
        cost = (f"billed USD {usage['billed_usd']:.4f}" if usage['billed_usd'] is not None
                else f"estimated USD {usage['estimated_usd']:.4f} (list price, not a bill)")
        s = out[model]['mean_scores']
        print(f"{model}: {entry['tasks']} videos | UEC {s.get('uec')} | V-L {s.get('v_l')} | V-V within "
              f"{s.get('v_v_within')} cross {s.get('v_v_cross')} | {usage['calls']} calls, "
              f"{usage['input_tokens']} input ({usage['cached_input_tokens']} cached) + {usage['output_tokens']} "
              f"output tokens, {cost}")
    (a.runs / 'summary_scores.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
