#!/usr/bin/env python3
"""Statistics entity table of one video (owner, 2026-11-12: "U1发现的实体还是需要计入整体的实体表的，这一步对最终评分结果
没有影响，只是统计比例用，所以这部分可以作为一个可选的操作，报告总流程token开销时不报这些"; 2026-11-12: keyframes are
attached, and the entities added by the detection calls go into the same call; 2026-11-13: "实体表这块你看着来就行").

An optional step after V-L detection, V-V detection and the unspecified plug-in. It reads the case ledger and writes a
table in its own output folder; the ledger, every model input of detection, review and scoring, and every score stay
as they are. Report its tokens apart from the pipeline total.

Candidates (tags C1, C2, ...), none of which has a box:
  inventory objects   the plug-in's U1 entries that are not ledger entities (ref "ShotN/oK");
  detection entities  the entities that V-V detection and V-L detection added (n...).
The entities the plug-in added are copies of U1 entries (name, description, frames): they are not sent as candidates
and follow their U1 entry, found by replaying the plug-in's key assignment and checked against the entry's text.

One call per video (GPT-6 Luna low, prompts/vl_vv_entity_table_v1.txt, validation-repair loop) with every keyframe,
the ledger occurrences drawn as boxes (blue P = specified, orange G = ledger unspecified). Every candidate gets one
destination: a ledger entity, a new unspecified entity shared with other candidates, or a new unspecified entity of
its own. The identity rules are those of matching v2. No call when there is no candidate.

Gate (all problems go back to the model together): every candidate exactly once; known tags; a ledger destination names
a P or G tag, a new entity none; two inventory objects of one shot never share a new entity or a G entity (U1 lists
distinct objects of a shot; a specified entity may state several items, so P is not counted, as in matching v2).

Output <output>/entity_table.json: the ledger entities (their ledger IDs) and the new unspecified entities
(ue0001, ...), and for every inventory object and every added entity of V-V detection, V-L detection and the plug-in
the table entity it belongs to."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import vl_vv_branch_common as common  # noqa: E402
import vl_vv_repair_loop as repair_loop  # noqa: E402
import run_vl_vv_issue_discovery as discovery_v4  # noqa: E402
import run_vl_vv_branch_detection as det  # noqa: E402
import episode_contract as contract_io  # noqa: E402
import model_config  # noqa: E402

PROTOCOL = 'vl_vv_entity_table_v1'
MODEL, REASONING = model_config.stage_model()  # scripts/model_config.py
PROMPT = ROOT / 'prompts/vl_vv_entity_table_v1.txt'
SPECIFIED_COLOR, UNSPECIFIED_COLOR = (30, 110, 255), (255, 140, 0)  # as in matching v2
S = dict(type='string')
SCHEMA = dict(type='object', additionalProperties=False, required=['assignments'], properties=dict(assignments=dict(
    type='array', items=dict(type='object', additionalProperties=False,
                             required=['members', 'destination', 'ledger_tag', 'short_description', 'confidence', 'basis'],
                             properties=dict(members=dict(type='array', items=S, minItems=1),
                                             destination=dict(type='string', enum=['ledger', 'new']),
                                             ledger_tag={'type': ['string', 'null']}, short_description=S,
                                             confidence=dict(type='string', enum=['high', 'medium', 'low']), basis=S)))))


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + '\n')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def shot_key(s):
    return int(s[4:])


def ledger_tags(ledger):
    """P<k> per specified and G<k> per unspecified ledger entity, in ledger order."""
    ptag = {e['global_entity_id']: f'P{k}' for k, e in enumerate(ledger['prompt_bound'], 1)}
    gtag = {e['global_entity_id']: f'G{k}' for k, e in enumerate(ledger['prompt_unbound'], 1)}
    return ptag, gtag


def added(detection, source):
    return [e for e in (detection or {}).get('entities') or [] if e.get('source') == source]


def frames_by_shot(frame_refs):
    out = {}
    for r in frame_refs or []:
        out.setdefault(r['shot_id'], set()).add(r['frame_id'])
    return [dict(shot_id=s, frame_ids=sorted(out[s])) for s in sorted(out, key=shot_key)]


def plugin_refs(plugin_dir, ledger_ids):
    """U1 refs of the entities the plug-in added, in the order of their keys (a replay of its key assignment)."""
    refs = []
    files = sorted((Path(plugin_dir) / 'u3').glob('s*/verdict.json'), key=lambda p: int(p.parent.name[1:]))
    for f in files:
        v = read(f)
        r, s = v['result'], v['suspect']
        if r['verdict'] != 'real':
            continue
        objects = [(s['shot'], s['object_ref'])] + [(o['shot_id'], ref) for o in s['others'] if o['shot_id'] in r['shots']
                                                    for ref in o['listed']]
        for shot, ref in objects:
            if ref not in ledger_ids and (shot, ref) not in refs:
                refs.append((shot, ref))
    return refs


def collect(ledger, inventories, vv_detection, vl_detection, plugin_dir, plugin_result):
    """Candidates and the plug-in's added entities with the inventory object each one copies."""
    ledger_ids = {e['global_entity_id'] for kind in ('prompt_bound', 'prompt_unbound') for e in ledger[kind]}
    candidates = []
    for shot in sorted(inventories, key=shot_key):
        for o in inventories[shot]['inventory']:
            if o['ref'] in ledger_ids:
                continue
            candidates.append(dict(source='inventory', key=o['ref'], shot_ids=[shot], name=o['name'], description=o['description'],
                                   location=o['location'], frames=[dict(shot_id=shot, frame_ids=o['frames_visible'])]))
    for branch, detection, source in (('vv_detection', vv_detection, 'added_by_vv_detection'),
                                      ('vl_detection', vl_detection, 'added_by_vl_detection')):
        for e in added(detection, source):
            frames = frames_by_shot(e.get('frame_refs'))
            candidates.append(dict(source=branch, key=e['entity_key'], shot_ids=[f['shot_id'] for f in frames], name=e.get('name'),
                                   description=e.get('description'), location=None, frames=frames))
    for k, c in enumerate(candidates, 1):
        c['tag'] = f'C{k}'
    plugin_map = {}
    if plugin_result is not None:
        main_n = len((vv_detection or {}).get('entities') or [])
        extra = [e for e in plugin_result['entities'][main_n:] if e.get('source') == 'added_by_vv_detection']
        refs = plugin_refs(plugin_dir, ledger_ids)
        if len(refs) != len(extra):
            raise ValueError(f'plug-in added {len(extra)} entities but its verdicts give {len(refs)} new inventory objects')
        entry = {(shot, o['ref']): o for shot in inventories for o in inventories[shot]['inventory']}
        for e, (shot, ref) in zip(extra, refs):
            o = entry[(shot, ref)]
            if (e.get('name'), e.get('description')) != (o['name'], o['description']):
                raise ValueError(f'plug-in entity {e["entity_key"]} does not match inventory object {ref}')
            plugin_map[e['entity_key']] = ref
    return candidates, plugin_map


def payload(contract, manifest, ledger, candidates, images, ptag, gtag):
    prompt = contract.get('prompt') or {}

    def occurrences(e):
        return [dict(shot_id=o['shot_id'], boxed_frame_ids=sorted({b['frame_id'] for b in o.get('boxes') or []}))
                for o in e.get('occurrences') or []]
    return dict(protocol=PROTOCOL, shot_order=common.shot_ids(manifest),
                original_prompt=dict(global_prompt=prompt.get('global_prompt'),
                                     shots=[dict(shot_id=s['shot_id'], text=s['text']) for s in prompt.get('shots', [])]),
                shot_settings=contract_io.shot_settings(contract),
                specified_entities=[dict(tag=ptag[e['global_entity_id']], name=e.get('name'), description=e.get('description'),
                                         occurrences=occurrences(e)) for e in ledger['prompt_bound']],
                ledger_unspecified_entities=[dict(tag=gtag[e['global_entity_id']], name=e.get('name'),
                                                  description=e.get('description'), occurrences=occurrences(e))
                                             for e in ledger['prompt_unbound']],
                candidates=[dict(tag=c['tag'], source='inventory' if c['source'] == 'inventory' else 'detection',
                                 shot_ids=c['shot_ids'], name=c['name'], description=c['description'], location=c['location'],
                                 visible_frames=c['frames']) for c in candidates],
                image_order=common.image_order(images))


def annotate(images, ledger, ptag, gtag, out):
    """Copies of the keyframes with every ledger occurrence drawn and tagged: blue P = specified, orange G = unspecified."""
    from PIL import Image, ImageDraw, ImageFont
    boxes = {}
    for kind, tags, color in (('prompt_bound', ptag, SPECIFIED_COLOR), ('prompt_unbound', gtag, UNSPECIFIED_COLOR)):
        for e in ledger[kind]:
            for o in e.get('occurrences') or []:
                for b in o.get('boxes') or []:
                    if b.get('box_xyxy') is not None:
                        boxes.setdefault((o['shot_id'], b['frame_id']), []).append((tags[e['global_entity_id']], color, b['box_xyxy']))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in images:
        img = Image.open(row['path']).convert('RGB')
        draw = ImageDraw.Draw(img)
        line = max(2, round(min(img.size) / 240))
        size = max(12, round(min(img.size) / 28))
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            font = ImageFont.load_default()
        for tag, color, box in boxes.get((row['shot_id'], row['frame_id']), []):
            x1, y1, x2, y2 = (float(v) for v in box)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
            ty = y1 - size - 2 * line if y1 > size + 2 * line else y1 + line
            width = draw.textlength(tag, font=font) if hasattr(draw, 'textlength') else size * len(tag) * 0.6
            draw.rectangle([x1, ty, x1 + width + 2 * line, ty + size + 2 * line], fill=color)
            draw.text((x1 + line, ty + line), tag, fill=(255, 255, 255), font=font)
        path = out / f'{row["shot_id"]}_frame_{row["frame_id"]:02d}.jpg'
        img.save(path, quality=92)
        rows.append(dict(row, path=str(path), sha256=sha(path)))
    return rows


def errors(raw, candidates, ptag, gtag):
    """Every problem of an answer; the repair loop returns all of them to the model together."""
    by_tag = {c['tag']: c for c in candidates}
    known = set(ptag.values()) | set(gtag.values())
    gtags = set(gtag.values())
    out, seen = [], {}
    in_g = {}
    for i, a in enumerate(raw['assignments']):
        where = f'assignments[{i}]'
        if not a['basis'].strip() or not a['short_description'].strip():
            out.append(f'{where}: needs a short_description and a basis')
        members = []
        for tag in a['members']:
            if tag not in by_tag:
                out.append(f'{where}: unknown candidate tag {tag!r}; use only the supplied C tags')
                continue
            if tag in seen:
                out.append(f'{tag} is in assignments[{seen[tag]}] and {where}; every candidate needs exactly one destination')
            else:
                seen[tag] = i
            members.append(by_tag[tag])
        inventory_shots = [c['shot_ids'][0] for c in members if c['source'] == 'inventory']
        if a['destination'] == 'new':
            if a['ledger_tag'] is not None:
                out.append(f'{where}: destination "new" needs ledger_tag null')
            repeated = sorted({s for s in inventory_shots if inventory_shots.count(s) > 1}, key=shot_key)
            if repeated:
                out.append(f'{where}: two inventory objects of {repeated} in one new entity; inventory objects of the same '
                           f'shot are different objects')
            continue
        if a['ledger_tag'] not in known:
            out.append(f'{where}: destination "ledger" needs one of the supplied P or G tags (got {a["ledger_tag"]!r})')
        elif a['ledger_tag'] in gtags:
            in_g.setdefault(a['ledger_tag'], []).extend(inventory_shots)
    for tag, shots in in_g.items():
        repeated = sorted({s for s in shots if shots.count(s) > 1}, key=shot_key)
        if repeated:
            out.append(f'{tag}: two inventory objects of {repeated} given to it; inventory objects of the same shot are '
                       f'different objects')
    missing = [t for t in by_tag if t not in seen]
    if missing:
        out.append(f'missing candidates {missing}; every one needs exactly one destination')
    return out


def build_table(ledger, candidates, plugin_map, raw, ptag, gtag):
    by_tag = {c['tag']: c for c in candidates}
    tag_entity = {t: gid for gid, t in list(ptag.items()) + list(gtag.items())}
    entities, index = [], {}
    for kind, label in (('prompt_bound', 'specified'), ('prompt_unbound', 'unspecified')):
        for e in ledger[kind]:
            index[e['global_entity_id']] = len(entities)
            entities.append(dict(table_id=e['global_entity_id'], label=label, origin='ledger', name=e.get('name'),
                                 description=e.get('description'), prompt_entity_id=e.get('prompt_entity_id'),
                                 shot_ids=sorted({o['shot_id'] for o in e.get('occurrences') or []}, key=shot_key), members=[]))
    mapping = dict(inventory={}, vv_detection={}, vl_detection={}, plugin={})
    new = 0
    for a in raw['assignments']:
        members = [by_tag[t] for t in a['members']]
        if a['destination'] == 'ledger':
            row = entities[index[tag_entity[a['ledger_tag']]]]
        else:
            new += 1
            row = dict(table_id=f'ue{new:04d}', label='unspecified', origin='new', name=members[0]['name'],
                       description=a['short_description'], prompt_entity_id=None, shot_ids=[], members=[])
            entities.append(row)
        for c in members:
            row['members'].append(dict(tag=c['tag'], source=c['source'], key=c['key'], shot_ids=c['shot_ids'], name=c['name'],
                                       confidence=a['confidence'], basis=a['basis']))
            row['shot_ids'] = sorted(set(row['shot_ids']) | set(c['shot_ids']), key=shot_key)
            mapping[c['source']][c['key']] = row['table_id']
    for key, ref in plugin_map.items():
        mapping['plugin'][key] = mapping['inventory'][ref]
    counts = dict(specified=sum(e['label'] == 'specified' for e in entities),
                  unspecified_ledger=sum(e['label'] == 'unspecified' and e['origin'] == 'ledger' for e in entities),
                  unspecified_new=new, candidates=len(candidates),
                  inventory_objects=sum(c['source'] == 'inventory' for c in candidates),
                  detection_entities=sum(c['source'] != 'inventory' for c in candidates),
                  candidates_given_a_specified_entity=sum(m['tag'] in by_tag for e in entities
                                                          if e['label'] == 'specified' for m in e['members']),
                  candidates_given_a_ledger_unspecified_entity=sum(1 for e in entities if e['label'] == 'unspecified'
                                                                   and e['origin'] == 'ledger' for m in e['members']))
    return entities, mapping, counts


def run(case, plugin, vv_detection, vl_detection, out):
    out = Path(out)
    if (out / 'entity_table.json').is_file():
        raise ValueError(f'{out} already holds an entity table; use a fresh directory')
    case, contract, manifest, ledger = det.load_case(Path(case), False)
    plugin = Path(plugin)
    shots = common.shot_ids(manifest)
    inventories = {s: read(plugin / 'u1' / s / 'inventory.json') for s in shots}
    vv, vl = read(vv_detection), read(vl_detection) if vl_detection else None
    plugin_result = read(plugin / 'result.json')
    ptag, gtag = ledger_tags(ledger)
    candidates, plugin_map = collect(ledger, inventories, vv, vl, plugin, plugin_result)
    write(out / 'candidates.json', dict(tags=dict(specified={t: g for g, t in ptag.items()}, ledger_unspecified={t: g for g, t in gtag.items()}),
                                        candidates=candidates, plugin_entities=plugin_map))
    if candidates:
        images = annotate(discovery_v4.image_rows(case, manifest), ledger, ptag, gtag, out / 'annotated_frames')
        body = payload(contract, manifest, ledger, candidates, images, ptag, gtag)
        raw, _, usage, audit = repair_loop.call_with_repair(
            out / 'call', body, images, 1800, prompt_path=PROMPT, schema=SCHEMA, model=MODEL, reasoning=REASONING,
            collect_errors=lambda c: (errors(c, candidates, ptag, gtag), c), stage='entity table',
            repair_prompt=common.REPAIR_PROMPT)
        calls = dict(model=MODEL, reasoning=REASONING, repair_rounds=audit['repair_rounds'], usage=usage)
    else:
        raw, calls = dict(assignments=[]), dict(model=MODEL, reasoning=REASONING, skipped='no candidates', usage=[])
    problems = errors(raw, candidates, ptag, gtag)
    if problems:
        raise ValueError('Entity table output invalid: ' + json.dumps(problems, ensure_ascii=False))
    entities, mapping, counts = build_table(ledger, candidates, plugin_map, raw, ptag, gtag)
    write(out / 'entity_table.json', dict(
        protocol=PROTOCOL, status='success', note='statistics only; the ledger and every score are unchanged',
        prompt={str(PROMPT.relative_to(ROOT)): sha(PROMPT)}, calls=calls, counts=counts, entities=entities, mapping=mapping,
        assignments=raw['assignments']))
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--case', type=Path, required=True)
    p.add_argument('--plugin', type=Path, required=True, help='Plug-in folder (u1/, u3/, result.json)')
    p.add_argument('--vv-detection', type=Path, required=True, help='Main V-V detection result (chain v6)')
    p.add_argument('--vl-detection', type=Path, help='V-L detection result (chain v6)')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.case.resolve(), a.plugin.resolve(), a.vv_detection.resolve(),
                         a.vl_detection.resolve() if a.vl_detection else None, a.output.resolve())))


if __name__ == '__main__':
    main()
