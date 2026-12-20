#!/usr/bin/env python3
"""Build the worklist of one model's generated videos for scripts/run_server_eval.py (or evaluate.py).

Two layouts are accepted, decided per episode folder <videos>/<episode_id>/:

  one file per shot   <episode_id>/shots/*.mp4 (or <episode_id>/*.mp4): N video files, which in file-name order are
                      Shot1..ShotN of the contract. Keyframes: six uniform timestamps per clip.
  one episode video   <episode_id>/episode.mp4 and <episode_id>/metadata.json with
                          "fps": 16, "shot_frame_ranges": [[0, 81], [81, 161], ...]
                      ([start, end) frame ranges, contiguous from frame 0; optional "video_sha256"). Shots are cut at
                      these recorded ranges, never on a nominal grid (scripts/episode_shot_segments.py).

Episodes follow the benchmark priority order of data/episodes.json. A missing episode folder is an error unless
--allow-missing is given (then it is listed and skipped); a shot-count mismatch with the contract is always an error.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import episode_contract as contract_io  # noqa: E402
import episode_shot_segments as segments  # noqa: E402

VIDEO_SUFFIXES = ('.mp4', '.mov', '.mkv', '.webm', '.avi')
NOMINAL_SHOT_SECONDS = 5.0  # the benchmark prompts describe five-second shots; used only for clip bookkeeping


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def clip_files(folder):
    shots_dir = folder / 'shots'
    base = shots_dir if shots_dir.is_dir() else folder
    return sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
                  and p.stem != 'episode')


def task_for(folder, eid, priority, args):
    contract = contract_io.resolve_v2_contract(eid)
    shots = json.loads(Path(contract).read_text())['shots']
    common = dict(task_id=f'priority_{priority:03d}__{args.model_id}', generation_priority=priority, episode_id=eid,
                  model_id=args.model_id, model_name=args.model_name, variant=args.variant, shot_count=len(shots),
                  contract_path=str(contract), contract_sha256=sha(contract), model_prompt_artifacts=[])
    video, meta = folder / 'episode.mp4', folder / 'metadata.json'
    if video.is_file():
        if not meta.is_file():
            raise FileNotFoundError(f'{eid}: {video} needs {meta} with fps and shot_frame_ranges')
        record = segments.frame_range_record(meta, video)
        ranges = record['record']['shot_frame_ranges']
        if len(ranges) != len(shots):
            raise ValueError(f'{eid}: video has {len(ranges)} shots, contract has {len(shots)}')
        size, fps = video.stat().st_size, record['fps']
        offsets = [a / fps for a, _ in ranges]
        return dict(common, source_scope='episode', total_target_duration_seconds=ranges[-1][1] / fps,
                    canonical_prompt_path=str(meta), canonical_prompt_sha256=sha(meta), source_metadata_path=str(meta),
                    shots=[dict(shot_id=s['shot_id'], target_duration_seconds=(b - a) / fps, source_scope='episode',
                                source_shot_id=None, source_video=str(video), source_bytes=size,
                                source=dict(upstream_path=str(folder)), episode_offset_sec=offsets[k])
                           for k, (s, (a, b)) in enumerate(zip(shots, ranges))])
    clips = clip_files(folder)
    if len(clips) != len(shots):
        raise ValueError(f'{eid}: found {len(clips)} shot videos in {folder}, contract has {len(shots)} shots')
    return dict(common, source_scope='shot', total_target_duration_seconds=NOMINAL_SHOT_SECONDS * len(shots),
                canonical_prompt_path=str(contract), canonical_prompt_sha256=common['contract_sha256'],
                source_metadata_path=str(meta) if meta.is_file() else None,
                shots=[dict(shot_id=s['shot_id'], target_duration_seconds=NOMINAL_SHOT_SECONDS, source_scope='shot',
                            source_shot_id=clip.stem, source_video=str(clip), source_bytes=clip.stat().st_size,
                            source=dict(upstream_path=str(clip)))
                       for s, clip in zip(shots, clips)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--videos', type=Path, required=True,
                   help='Folder with one sub-folder per episode ID (a Hugging Face release may keep them in episodes/)')
    p.add_argument('--model-name', required=True, help='Display name, e.g. "My Model"')
    p.add_argument('--model-id', help='Short ID used in task IDs (default: model name in lower case, no spaces)')
    p.add_argument('--variant', default='default')
    p.add_argument('--limit', type=int, help='Only the first N benchmark episodes')
    p.add_argument('--episodes', nargs='*', help='Only these episode IDs')
    p.add_argument('--allow-missing', action='store_true', help='Skip (and list) episodes without a video folder')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.model_id = a.model_id or ''.join(ch for ch in a.model_name.lower() if ch.isalnum() or ch in '-_.')
    if a.model_id in ('cinetrans', 'holocine'):
        raise SystemExit('cinetrans and holocine are reserved for their own inference records; pick another --model-id')
    if a.output.exists():
        raise FileExistsError(a.output)
    root = a.videos.resolve()
    if (root / 'episodes').is_dir() and not any((root / e).is_dir() for e in
                                                 [r['episode_id'] for r in contract_io.benchmark_episodes()[:5]]):
        root = root / 'episodes'
    rows = contract_io.benchmark_episodes()
    if a.episodes:
        wanted = set(a.episodes)
        unknown = wanted - {r['episode_id'] for r in rows}
        if unknown:
            raise SystemExit(f'Not benchmark episodes: {sorted(unknown)}')
        rows = [r for r in rows if r['episode_id'] in wanted]
    if a.limit:
        rows = rows[:a.limit]
    tasks, missing = [], []
    for row in rows:
        folder = root / row['episode_id']
        if not folder.is_dir():
            if not a.allow_missing:
                raise FileNotFoundError(f'{row["episode_id"]}: no folder {folder} (use --allow-missing to skip)')
            missing.append(row['episode_id'])
            continue
        tasks.append(task_for(folder, row['episode_id'], row['priority'], a))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in tasks))
    layouts = {s: sum(t['source_scope'] == s for t in tasks) for s in ('shot', 'episode')}
    print(f'Wrote {len(tasks)} tasks to {a.output} (one file per shot: {layouts["shot"]}, episode videos: '
          f'{layouts["episode"]}); missing: {len(missing)}')
    if missing:
        print('Missing episodes:', ' '.join(missing))


if __name__ == '__main__':
    main()
