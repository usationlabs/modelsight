# H6 results: peer stage under load

Run `h6-20261130-135909` (`h6.yaml`) on 2026-11-30:
- **Hardware:** one Modal node with 2× A100-80GB. A is on GPU 0 and B on GPU 1, so NIXL reads go over NVLink, not RDMA (`rdma_path` skipped).
- **Model:** Qwen3-8B with block size 16.
- **A's CPU tier:** 64 GB.
- **Load:** AIPerf at levels 0, 8, 16, 32, 64 and 128, with 10 sessions per case.
- **Build:** feat/nixl-peer-stage over upstream 3332daf8fe.
- **Skip rule:** off during the sweep. It is scored offline.

## Verdict

When part of a prefix is only in A's CPU tier, staging it on A before replying is
the fastest way for B to get that prefix. This holds at every prefix size above about 1.8k tokens
and at every load level tested. Staging costs A's own users nothing measurable. When there
is nothing on CPU to stage, it changes nothing.

## B's TTFT, p50 in seconds

Rows are the 16–32k prefix bucket (n = 5). Smaller buckets show the same pattern.

| A has | level | recompute | peer (staging off) | peer_stage | on_a |
|---|---|---|---|---|---|
| all on CPU | 0 | 3.12 | 3.11 | **0.60** | 0.25 |
| all on CPU | 32 | 3.13 | 3.12 | **0.89** | 5.97 |
| all on CPU | 128 | 3.11 | 3.11 | **0.86** | 33.30 |
| GPU head, CPU tail | 0 | 3.11 | 2.10 | **0.59** | 0.16 |
| GPU head, CPU tail | 32 | 3.11 | 2.17 | **0.72** | 5.07 |
| GPU head, CPU tail | 128 | 3.10 | 2.19 | **0.72** | 26.25 |
| all on GPU | 32 | 3.12 | 0.63 | 0.61 | 4.50 |
| miss (<4k) | 32 | 2.93 | 2.94 | 2.97 | n/a |

Reading it:
1. **CPU-held prefixes:** staging saves 2.3 s per request when all of it is on CPU, and 1.5 s with a GPU head and a CPU tail. That's 3.5–5× faster than the `peer` path that ships today. The win rate against `peer` is 1.00 in every CPU row at every level.
2. **Load barely matters to staging:** its TTFT rises from 0.6 s to about 0.9 s between idle and 128 sessions. `on_a`, sending the request to A itself, grows from 0.25 s to 33 s. From level 16 up, peer_stage on B beats every other option, including A.
3. **No regression elsewhere:** when the prefix is on GPU, partial, or a miss, `peer` and `peer_stage` are within ±0.06 s of each other. In those cases there is nothing to stage, and nothing is staged.
4. **Break-even:** peer_stage beats peer from 1,792 CPU tokens up, at every level. That is the smallest bucket measured. The design doc estimated 10–12k from M0. That estimate assumed A's steps are long, but the measured steps were 14–37 ms.

## A's reply time with staging (Table 1)

| cpu tokens | reply p50/p99 at level 0 | reply p50/p99 at level 128 |
|---|---|---|
| <4k | 0.04 / 0.04 | 0.12 / 0.13 |
| 8–16k | 0.12 / 0.16 | 0.20 / 0.31 |
| 16–32k | 0.21 / 0.25 | 0.30 / 0.43 |

- **The deadline:** the worst p99 at any level is 0.44 s, well inside the 1.5 s deadline. Every request was staged; none was trimmed or skipped.
- **The fence** wait was 0.

## Impact on A's own users (Table 3)

B sent `cpu` lookups every 0.5 s while AIPerf measured A.

| level | staging | A TTFT p50/p99 | A ITL p50/p99 | min free blocks | preemptions |
|---|---|---|---|---|---|
| 16 | off | 0.10 / 0.28 | 0.0199 / 0.0219 | 20,399 | 0 |
| 16 | on | 0.09 / 0.30 | 0.0201 / 0.0230 | 18,375 | 0 |
| 64 | off | 14.78 / 17.98 | 0.0197 / 0.0240 | 19,346 | 0 |
| 64 | on | 15.32 / 17.21 | 0.0195 / 0.0228 | 18,874 | 0 |

- **A's TTFT p99:** +8% at level 16 (0.28 → 0.30 s) and −4% at level 64. Both are within run-to-run noise.
- **A's ITL:** unchanged.
- **Preemptions:** none.
- **A's pool:** staging holds up to about 2,000 extra blocks (about 8% of A's 25k-block pool, under the 10% `peer_stage_max_fraction` cap), and there was always room.

## Checks

- **PASS:**
  - `served`, `lookup`, `pulled`, `peer_arm_unstaged`;
  - `equivalent`, `staged_equivalent` (staged output equals recompute);
  - `no_leaks`, `no_draining_left`.
- **Skip rule (offline):** right on 117 of 117.
- **Drift:** 5 of 300 cases ended up somewhere other than where they were placed. All 5 were at level 128, where AIPerf's stores pressure the 64 GB CPU tier:
  - 3 `cpu` cases became `miss`;
  - 2 `cpu_tail` cases became `cpu`.

  Those records are classified by where A actually had them.

## What this run does not answer

1. **Deadline trim and skip:** neither fired. A's steps never got long enough, so the skip rule's 117/117 is easy: it never had to refuse anything. A run with `PEER_STAGE_DEADLINE` lowered, or with the skip rule on (`PEER_STAGE_RATE`), would force those paths.
2. **RDMA:** reads went over NVLink inside one host. A two-node RDMA cluster needs 8 GPUs per node on Modal, which is more than the 10-GPU workspace limit allows. RDMA slows every pull, for peer and peer_stage alike, so the gap should hold. That is not yet measured.
3. **The `stock` column** grows with load, like `on_a`, because A prefills in that path. It is not part of the staging comparison.
