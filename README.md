<div align="center">

# UEC-Bench: Benchmarking Unspecified Entity Consistency in Multi-Shot Video Generation

Jinyuan Hu<sup>1</sup>, Yifan Shen<sup>1</sup>, Yichang Jian<sup>2</sup>, Peiyuan Zhu<sup>1</sup>, Yuxin Wang<sup>3</sup>, Guangyi Chen<sup>1,2</sup>, Kun Zhang<sup>2,1</sup>

<sup>1</sup>MBZUAI &nbsp; <sup>2</sup>Carnegie Mellon University &nbsp; <sup>3</sup>Wuhan University

[![arXiv](https://img.shields.io/badge/arXiv-2611.39393-b31b1b.svg)](https://arxiv.org/abs/2611.39393)
[![Project page](https://img.shields.io/badge/Project-page-1f6feb.svg)](https://hu-jy-0406.github.io/UEC-Bench/)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Data license: CC BY-NC 4.0](https://img.shields.io/badge/data-CC%20BY--NC%204.0-lightgrey.svg)](data/LICENSE)

</div>

A multi-shot video has to follow its prompts, and everything it shows has to stay consistent across the whole
sequence, including the people, objects and places the prompts never mention. UEC-Bench measures both. For every
generated episode it finds the entities in the video, specified by the prompt or not, detects video-prompt alignment
issues and intra-video (within-shot and cross-shot) consistency issues, has a verifier check each candidate issue,
and turns the confirmed ones into three scores and their average, the UEC score.

This repository contains the benchmark data (200 multi-shot episodes with prompts and contracts) and the complete
evaluator. Point it at a folder of generated videos and an API key, and it returns per-episode and per-model scores.
The evaluator runs with the paper's GPT-6 Luna or Gemini configurations, or with any model behind an OpenAI-compatible
API.

## Contents

| Path | What it holds |
|---|---|
| `data/` | the 200 episodes: prompts, contracts, compiled requirement lists ([data/README.md](data/README.md)) |
| `evaluate.py` | one command: worklist, evaluation of every episode, summary |
| `scripts/` | the evaluator: keyframes, entity frontend, detection, verification, scoring |
| `prompts/`, `schemas/`, `configs/`, `skills/` | model prompts, output schemas and the checklist configuration, as used in the paper |
| `detector/` | WeDetect runner; `scripts/setup_models.sh` fetches the WeDetect code and weights |

## Installation

Python 3.12 on Linux. The paper's evaluation ran on NVIDIA H200 (CUDA 12.6) and AMD MI210 (ROCm) GPUs.

```bash
git clone https://github.com/hu-jy-0406/UEC-Bench.git
cd UEC-Bench
conda create -n uec python=3.12 -y && conda activate uec
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
# Grounding DINO builds a CUDA op: nvcc (CUDA toolkit) must be available
pip install --no-build-isolation git+https://github.com/IDEA-Research/GroundingDINO.git
# ffmpeg and ffprobe for keyframe extraction (or: conda install -c conda-forge ffmpeg)
sudo apt-get install -y ffmpeg
bash scripts/setup_models.sh     # WeDetect code + weights, Grounding DINO, BERT text encoder, DINOv2 (all pinned)
```

## API and evaluator model

By default every vision-language call uses **GPT-6 Luna at low reasoning effort through the OpenAI API**, the
configuration of the paper's results. Other APIs and models can be chosen per run; the configuration is recorded in
`runs/<name>/evaluator_config.json`, and one runs folder keeps one configuration.

| `--provider` | API | Key (environment variable, or one line in the file) |
|---|---|---|
| `openai` (default) | OpenAI Responses API | `OPENAI_API_KEY`, `~/.config/uec-bench/openai.key` |
| `openrouter` | OpenRouter, routed only to OpenAI | `OPENROUTER_API_KEY`, `~/.config/uec-bench/openrouter.key` |
| `google` | Google's OpenAI-compatible endpoint for Gemini, as in the paper's Gemini run | `GEMINI_API_KEY`, `~/.config/uec-bench/gemini.key` |
| `compatible` | any OpenAI-compatible Chat Completions API (hosted services, vLLM, SGLang, ...) | `UEC_API_KEY` or the variable named by `--api-key-env`, `~/.config/uec-bench/api.key` |

The evaluator has two groups of model calls: the **frontend** (entity discovery: shot clustering, prompt binding,
background objects, cross-shot matching) and the **evaluation stages** (video-prompt and intra-video detection, the
unspecified-object check, verification, severity scoring). Each group can use its own API and model.

### Paper configurations

| `--preset` | Frontend | Evaluation stages | Reported in the paper |
|---|---|---|---|
| `paper` (default) | GPT-6 Luna, low | GPT-6 Luna, low | all results; human agreement ρ 0.75 |
| `paper-luna-medium` | GPT-6 Luna, low | GPT-6 Luna, medium | human agreement ρ 0.76 (Table 5; supp. D) |
| `paper-gemini` | GPT-6 Luna, low | Gemini 3.8 Flash, medium (`google`) | human agreement ρ 0.75 (Table 5; supp. D) |

GPT-6 Luna runs through `--provider openai` or `--provider openrouter`. In the paper, the two variants reused the
entity ledgers of the Luna-low run and reran only the evaluation stages. `--frontend-from` does the same (no GPU
needed):

```bash
# 1. paper configuration
python evaluate.py --videos videos --model-name "My Model" --runs runs/my_model --gpu 0
# 2. Gemini evaluation stages on the same entity ledgers (needs GEMINI_API_KEY)
python evaluate.py --frontend-from runs/my_model --model-name "My Model" --runs runs/my_model_gemini --preset paper-gemini
```

Model outputs vary from run to run, so a rerun reproduces the paper's numbers up to that variation (supp. D reports
it). Scores also depend on the evaluator model: on the paper's 120-video rerun set, mean UEC is 82.6 with Luna low,
77.0 with Luna medium and 70.2 with Gemini, which is stricter; Gemini orders the five models exactly as Luna low
does, and Luna medium swaps two of them. Compare generation models only under one evaluator configuration.

### Other APIs and models

```bash
# every stage on Gemini
python evaluate.py ... --provider google --model gemini-3.8-flash --reasoning medium
# a model behind an OpenAI-compatible API, here a local vLLM server (it accepts any key)
export UEC_API_KEY=EMPTY
python evaluate.py ... --provider compatible --base-url http://localhost:8000/v1 --model <served model name>
# different models for the two groups
python evaluate.py ... --provider compatible --base-url https://api.example.com/v1 --model my-vlm \
    --frontend-provider openai --frontend-model gpt-6-luna --frontend-reasoning low
```

`--reasoning` sets the effort (`none` sends no `reasoning_effort`, for models without it); `--max-output-tokens`
sets `max_tokens`. Any setting other than a preset is labelled custom in the outputs: its scores are not comparable
with the paper's tables. Cost is estimated from list prices of GPT-6 Luna and Gemini 3.8 Flash
(`scripts/model_config.py`); for another model set `EECBENCH_PRICE_USD_PER_M="uncached,cached,output"` (USD per
million tokens), otherwise only tokens are reported.

A model needs image input with many images per request: a call can carry every keyframe of an episode (six per shot,
up to 48) with shot/frame labels; for a four-shot episode such a call has about 60,000 input tokens (Gemini's
count).

### Structured output compatibility

Every stage asks for JSON that follows a strict JSON schema, and checks the reply against it. Errors go back to the
model for up to eight repair rounds; if the reply is still invalid, the stage and that episode fail (rerunning
resumes). APIs differ in how much of JSON schema they enforce, so `--structured-output` chooses how the schema is sent
with `--provider compatible`:

| `--structured-output` | Request | Use when |
|---|---|---|
| `json_schema` (default) | strict schema in `response_format` | the API supports OpenAI structured outputs |
| `json_schema_array` | as above, with the keyed answer and verdict maps sent as arrays of rows | the API rejects schemas with many properties or `$ref` (as Google's does) |
| `json_object` | JSON mode; the schema is appended to the request as text | the API has JSON mode but no schema support |
| `prompt_only` | no `response_format`; the schema is appended as text and the JSON is taken from the reply | the API has neither |

The paper's results used strict schemas (GPT-6 Luna) and the array form (Gemini). With `json_object` or
`prompt_only` nothing forces the format while the model writes, so expect more repair rounds, and more failed stages
with weaker models; the appended schema text is also a change to the request the paper's models received. Some APIs
also reject a parameter (for example `reasoning_effort` or image `detail`); the error message from the API is in the
stage log under `runs/<name>/<task>/logs/` and `results/logs/`.

## Generate videos

The prompts are in `data/prompts.jsonl`, one line per episode with a global prompt and one text per shot:

```json
{"episode_id": "74Od5-Fmf60_s00006_n4_clean_v2", "global_prompt": "Four five-second shots follow ...",
 "shots": [{"shot_id": "Shot1", "text": "Over five seconds, gray paneled double doors open ..."}, ...]}
```

`data/episodes.json` lists the episodes in benchmark order (120 with 4 shots, 60 with 6, 20 with 8). Save the videos
in one folder per episode ID, in either layout:

```
videos/<episode_id>/shots/01.mp4 02.mp4 ...     one file per shot (file-name order = Shot1, Shot2, ...)
videos/<episode_id>/episode.mp4 + metadata.json  one video for the whole episode
```

For one episode video, `metadata.json` records where each shot starts and ends, as frame ranges from generation:

```json
{"fps": 16, "shot_frame_ranges": [[0, 81], [81, 161], [161, 241], [241, 321]]}
```

## Evaluate

```bash
# smoke test on the first episode
python evaluate.py --videos videos --model-name "My Model" --runs runs/my_model --gpu 0 --limit 1
# all 200 episodes, three videos at a time per GPU, two GPUs
python evaluate.py --videos videos --model-name "My Model" --runs runs/my_model --gpu 0 --gpu 1 --slots-per-gpu 3
# without a GPU (WeDetect and Grounding DINO on CPU, slower; the DINOv2 statistics are skipped, scores do not use them)
python evaluate.py --videos videos --model-name "My Model" --runs runs/my_model --cpu-frontend 2
```

Rerunning the same command resumes; an interrupted stage starts again. The GPUs used must be idle (the evaluator
checks before each GPU stage). Results:

- `runs/<name>/summary_scores.json`: mean scores, API calls, tokens and cost per model;
- `runs/<name>/scores.jsonl`: the scores of every episode;
- `runs/<name>/<task>/results/`: every stage of one episode, including the confirmed issues with their evidence
  (`vl_review/`, `vv_review/`) and the scores (`episode_scoring/result.json`).

With the paper's configuration one episode costs about USD 0.12 at GPT-6 Luna list prices and takes about 15
minutes of wall time with three episodes per GPU. The paper's Gemini evaluation stages cost about USD 1.5 per episode
at Google's list price. With Gemini 3.8 Flash (medium) on every stage, a four-shot test episode took 80 calls, about
USD 2.8 at list price and 27 minutes alone on one GPU. `summary_scores.json` reports the billed amount when the provider returns it (OpenRouter
does), otherwise a list-price estimate, marked as such.

## Scores

| Score | Key in `result.json` | Issues counted |
|---|---|---|
| Video-prompt alignment | `scores.v_l` | the video contradicts a requirement of the episode's contract |
| Intra-shot consistency | `scores.v_v.within_shot` | an entity, place or action changes within one shot without a cause |
| Inter-shot consistency | `scores.v_v.cross_shot` | a recurring entity or place changes between shots without a cause |
| **UEC** | `scores.uec` | mean of the three scores above |

Each confirmed issue deducts D = w(severity) × c(verifier confidence), with w = 10 / 25 / 50 / 80 for minor /
moderate / major / critical and c = 1 / 0.75 / 0.5 for high / medium / low confidence; an issue the verifier leaves
uncertain deducts w × 0.25. A dimension scores 100 · exp(−ΣD / (100 N)) for an episode with N shots.
`consistency_issue_statistics` counts the confirmed consistency issues whose subject includes an unspecified entity.

## Results in the paper

Mean scores over the 200 episodes (GPT-6 Luna, low effort):

| Model | Video-prompt | Intra-shot | Inter-shot | UEC |
|---|---:|---:|---:|---:|
| Wan2.1-T2V-1.3B | 64.2 | 96.3 | 71.4 | 77.3 |
| Wan2.2-T2V-A14B | 82.6 | 98.0 | 75.7 | 85.4 |
| LongLive-1.3B | 37.3 | 87.1 | 88.6 | 71.0 |
| CineTrans-DiT-1.3B | 21.7 | 95.0 | 85.5 | 67.4 |
| MultiShotMaster-1.3B | 55.1 | 97.4 | 90.4 | 81.0 |
| HoloCine-A14B | 65.7 | 96.8 | **96.4** | 86.3 |
| ShotStream-1.3B | 44.7 | **98.7** | 90.6 | 78.0 |
| StoryMem-A14B | **84.0** | 97.1 | 92.4 | **91.2** |

Generated videos of six of these models are on Hugging Face:
[Wan2.1](https://huggingface.co/datasets/BlueSourceJY/ERCBench-Wan2.1-T2V-1.3B-400),
[Wan2.2](https://huggingface.co/datasets/BlueSourceJY/ERCBench-Wan2.2-T2V-A14B-400),
[CineTrans-DiT](https://huggingface.co/datasets/BlueSourceJY/ERCBench-CineTrans-400),
[ShotStream](https://huggingface.co/datasets/BlueSourceJY/ERCBench-ShotStream-400),
[MultiShotMaster](https://huggingface.co/datasets/BlueSourceJY/ERCBench-MultiShotMaster-400),
[LongLive](https://huggingface.co/datasets/BlueSourceJY/ERCBench-LongLive-400)
(ERCBench is an earlier working name; their contract files predate the cleaned contracts in `data/`, which are the
ones the evaluator uses).

## Notes

- The benchmark was called EEC-Bench during development. Internal names keep that spelling: environment variables
  (`EECBENCH_*`), and the branch names V-L (video-prompt) and V-V (intra-video) in code and outputs.
- Shots of one episode video are cut at the recorded frame ranges, never on a fixed time grid; keyframes skip the
  first frames after a cut, where a model may still show the previous shot.
- Evaluator scores are model judgments. The paper reports their agreement with human ratings and their stability
  across repeated runs; individual issues can still be wrong.

## Citation

```bibtex
@misc{hu2026uecbenchbenchmarkingunspecifiedentity,
      title={UEC-Bench: Benchmarking Unspecified Entity Consistency in Multi-Shot Video Generation},
      author={Jinyuan Hu and Yifan Shen and Yichang Jian and Peiyuan Zhu and Yuxin Wang and Guangyi Chen and Kun Zhang},
      year={2026},
      eprint={2611.39393},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.39393},
}
```

## License

Code: [MIT](LICENSE). Benchmark data in `data/`: [CC BY-NC 4.0](data/LICENSE). Third-party models fetched by
`scripts/setup_models.sh` (WeDetect, Grounding DINO, BERT, DINOv2) keep their own licenses.
