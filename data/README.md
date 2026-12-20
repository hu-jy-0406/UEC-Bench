# UEC-Bench data

200 multi-shot episodes (120 with 4 shots, 60 with 6, 20 with 8). Episode windows were sampled from the SF20K and
MuSS video indices; only text written for the benchmark is released here, no source video.

| File | Content |
|---|---|
| `episodes.json` | the episodes in benchmark order: `priority`, `episode_id`, number of `shots` |
| `prompts.jsonl` | the generation prompts: `global_prompt` and one `text` per shot |
| `contracts.jsonl` | the contracts the evaluator checks a video against (one per line, model-facing form) |
| `contracts_with_evidence.jsonl` | the same contracts with the prompt and the quoted prompt evidence of every entry |
| `contracts/<episode_id>/` | the two contract files of one episode (`contract.json`, `contract_with_evidence.json`) |
| `requirements/<episode_id>/` | requirement list compiled once from the contract (`scripts/compile_episode_requirements.py`) |

A contract (`schema_version: episode_contract_v2`) holds what the prompts fix unambiguously:

- `entity_descriptions`: every entity the prompts name, with an integer ID, a label (`character`, `location` or
  `object`), a name and a description that applies in every shot the entity appears in;
- `shots`: per shot, its location(s), `shot_description` (camera view, camera movement, style), `presence` (entities
  expected in the shot), `absent`, and the `appearance`, `spatial` and `motion` requirements of that shot;
- `cross_shot`: requirements that compare two or more shots.

Every shot boundary is a cut. Wording with more than one reasonable reading yields no requirement. The fields
`origin`, `cleanup`, `merged_from`, `split_from`, `source_labels` and `source_claim_ids` record how an entry was
built and are not used by the evaluator.

The requirement packages are checked against the contract by SHA-256 when an episode is prepared; after editing a
contract, run `python scripts/compile_episode_requirements.py --update`.
