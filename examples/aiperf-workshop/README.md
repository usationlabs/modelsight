# AIPerf workshop experiments

Five experiments that each show one thing AIPerf can do. They run against a single vLLM server, with no router and no multi-GPU setup, and finish in minutes. They are a smaller version of the `kv-transfer` experiments: those used AIPerf to put load on one engine while probing another, and here the load generator is the subject.

| # | Question | AIPerf capability | Flags |
| --- | --- | --- | --- |
| [01](01_concurrency.yaml) | How does latency grow with the number of users? | Closed loop: N requests always in flight | `--concurrency`, `--warmup-request-count`, `--request-count` |
| [02](02_poisson_rate.yaml) | What request rate can the server take while users stay happy? | Open loop at a set rate, and a service level | `--request-rate`, `--arrival-pattern poisson`, `--goodput` |
| [03](03_arrival_patterns.yaml) | Does the same average load hurt more when it arrives in bursts? | The shape of the arrivals | `--arrival-pattern constant\|poisson\|gamma`, `--arrival-smoothness` |
| [04](04_sessions.yaml) | What does prefix caching save in a multi-turn chat? | Sessions: whole conversations, history included | `--conversation-num`, `--conversation-turn-mean` |
| [05](05_shared_prefix.yaml) | What happens when many prompts share a long prefix? | A pool of shared prefixes | `--num-prefix-prompts`, `--prefix-prompt-length` |

01 to 03 are meant to be run in that order: 01 shows what capacity is, and 02 and 03 measure it first, then load the server relative to it, so they work on any GPU. 04 and 05 are about the KV cache, the subject of the router experiments: where a prefix is already cached, and what it costs to miss it.

## Run one

You need [uv](https://docs.astral.sh/uv/), a [Modal](https://modal.com) account and an `HF_TOKEN`. From the repository root:

```bash
uv sync
uv run ms build -f examples/aiperf-workshop/01_concurrency.yaml   # image and weights, no GPU billed
uv run ms run -f examples/aiperf-workshop/01_concurrency.yaml
```

Each experiment is one Modal run on one A100-80GB, with Qwen3-8B and vLLM 0.32.0. `ms build` is shared: all five use the same image, so the first build covers the rest. Add `--dry-run` to print what would run without launching anything.

## What you get

Each run folder, `results/<experiment>-<timestamp>/`, holds what `ms` always saves (see the main README) and:

- `summary.md`: one row per AIPerf run, with requests/s, output tokens/s, TTFT and ITL percentiles, p99 request latency, and the share of requests that met the service level (02 and 03) or the prefix cache hit rate (05).
- `turns.md` (04 only): TTFT by turn, for each server.
- `artifacts/<run>/`: AIPerf's own output for every run. `profile_export_aiperf.json` has all the statistics; `profile_export.jsonl` has one record per request.

## The settings every experiment shares

- **A fixed shape.** 1,024 tokens in and 128 out, with no spread (`--isl`, `--osl`, both with stddev 0), and `ignore_eos` so the server never stops early. Every request costs the same, so a difference between two rows comes from the load and not from the prompts. 05 changes the prompt on purpose.
- **A fixed seed.** `--random-seed 42` makes AIPerf generate the same prompts every time, so a rerun is comparable.
- **Streaming with the server's token count.** `--streaming` is what gives AIPerf a time to first token and a time between tokens. `--use-server-token-count` takes token counts from vLLM, not from AIPerf's own tokenizer.
- **A warm-up.** `--warmup-request-count 8` sends requests that are not measured, so connection setup and first-request effects stay out of the numbers.
- **`--max-num-seqs 32`** on the server. vLLM decodes at most 32 requests at once, so the server saturates at a modest load and the effect of queueing is easy to see.

## What to look for

These are what the experiments are built to show, not measured results. Check them against your own run, and replace this section with the numbers once you have them.

- **01.** Up to 32 users, TTFT stays low and requests/s grows. Past 32, requests/s flattens, because the server has no more seats, and TTFT rises with the number of users.
- **02.** Below capacity nearly every request meets the service level. Past it a queue builds and the good fraction drops, so "the server can do X requests/s" and "X requests/s that stay within the target" are different numbers.
- **03.** The average load is the same in all four rows. If TTFT p99 differs, that is the cost of burstiness alone, which a constant-rate benchmark would never show.
- **04.** TTFT by turn stays low with prefix caching and climbs with the turn number without it, since the prompt grows with the history.
- **05.** The cache hit rate falls and TTFT rises as the pool of prefixes outgrows the KV cache.

## Adjusting them

- **The service level in 02 and 03** (`time_to_first_token:500 inter_token_latency:30`, in milliseconds) is a starting point. Change it to your own target, and rerun.
- **The model.** Replace `Qwen/Qwen3-8B` everywhere in an experiment file, including `cache.prefetch`, and check that `--max-model-len` still fits.
- **A smaller GPU.** 04 puts two servers on one GPU, and 05's pool sizes assume about 300,000 tokens of KV cache. On a GPU with less memory, shrink `--prefix-prompt-length` or the pool sizes.
- **AIPerf's version.** `ms` installs the latest AIPerf into the image. The flags used here exist in 0.15.0.

## Files

- `Dockerfile`: CUDA, vLLM 0.32.0, and `summarize.py`. `ms` adds AIPerf on top.
- `summarize.py`: turns AIPerf's output into the tables above. Standard library only; `summarize.py --help` lists its commands.
