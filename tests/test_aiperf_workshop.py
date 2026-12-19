import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

from modelsight.config import load_experiment

WORKSHOP = Path(__file__).resolve().parents[1] / "examples" / "aiperf-workshop"
YAMLS = sorted(WORKSHOP.glob("0*.yaml"))

spec = importlib.util.spec_from_file_location("summarize", WORKSHOP / "summarize.py")
summarize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summarize)


def inner_script(text: str) -> str:
    """The script a `bash <<'EOF'` wrapper runs."""
    match = re.search(r"bash <<'EOF'\n(.*)\nEOF\s*$", text, re.S)
    assert match, "expected the script to be wrapped in bash <<'EOF'"
    return match.group(1)


def test_every_experiment_is_found() -> None:
    assert [p.name for p in YAMLS] == [
        "01_concurrency.yaml",
        "02_poisson_rate.yaml",
        "03_arrival_patterns.yaml",
        "04_sessions.yaml",
        "05_shared_prefix.yaml",
    ]


@pytest.mark.parametrize("path", YAMLS, ids=lambda p: p.stem)
def test_experiment_loads_as_a_single_gpu_modal_run(path: Path) -> None:
    experiment, _ = load_experiment(path)
    assert experiment.target == "modal"
    assert experiment.gpu == "A100-80GB"
    assert Path(experiment.dockerfile) == WORKSHOP / "Dockerfile"
    assert "vllm serve Qwen/Qwen3-8B" in experiment.server
    assert experiment.cache and "Qwen/Qwen3-8B" in experiment.cache.prefetch
    assert experiment.ready_url == "http://localhost:8000/health"


@pytest.mark.parametrize("path", YAMLS, ids=lambda p: p.stem)
def test_scripts_are_valid_bash(path: Path) -> None:
    experiment, _ = load_experiment(path)
    for text in (experiment.server, experiment.bench):
        script = inner_script(text) if "bash <<'EOF'" in text else text
        result = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("path", YAMLS, ids=lambda p: p.stem)
def test_bench_drives_aiperf_and_ends_with_a_table(path: Path) -> None:
    experiment, _ = load_experiment(path)
    assert "aiperf profile" in experiment.bench
    assert "/opt/workshop/summarize.py table" in experiment.bench
    # The run fails when any AIPerf run failed.
    assert "exit $status" in experiment.bench


@pytest.mark.parametrize("path", YAMLS, ids=lambda p: p.stem)
def test_extra_inputs_are_valid_json(path: Path) -> None:
    experiment, _ = load_experiment(path)
    values = re.findall(r"--extra-inputs '([^']*)'", experiment.bench)
    assert values, "every experiment fixes the output length with --extra-inputs"
    for value in values:
        assert json.loads(value) == {"ignore_eos": True, "min_tokens": 128}


def test_each_experiment_uses_the_capability_it_teaches() -> None:
    flags = {
        "01_concurrency": ["--concurrency", "--warmup-request-count"],
        "02_poisson_rate": ["--request-rate", "--arrival-pattern poisson", "--goodput"],
        "03_arrival_patterns": ["--arrival-pattern gamma", "--arrival-smoothness"],
        "04_sessions": ["--conversation-num", "--conversation-turn-mean"],
        "05_shared_prefix": ["--num-prefix-prompts", "--prefix-prompt-length"],
    }
    for stem, wanted in flags.items():
        experiment, _ = load_experiment(WORKSHOP / f"{stem}.yaml")
        for flag in wanted:
            assert flag in experiment.bench, f"{stem} should use {flag}"


def test_sessions_experiment_compares_prefix_caching_on_and_off() -> None:
    experiment, _ = load_experiment(WORKSHOP / "04_sessions.yaml")
    assert "--enable-prefix-caching" in experiment.server
    assert "--no-enable-prefix-caching" in experiment.server
    assert "localhost:8001" in experiment.bench


def test_dockerfile_installs_vllm_and_copies_the_helper() -> None:
    text = (WORKSHOP / "Dockerfile").read_text()
    assert re.search(r"vllm==\d+\.\d+\.\d+", text)
    assert "COPY summarize.py /opt/workshop/summarize.py" in text
    assert (WORKSHOP / "summarize.py").is_file()


# summarize.py


def write_run(
    directory: Path,
    *,
    ttft_p50: float = 40.0,
    throughput: float = 5.0,
    good: float | None = None,
    records: list[tuple[int, float, float]] | None = None,
) -> Path:
    directory.mkdir(parents=True)
    summary = {
        "request_count": {"unit": "requests", "avg": 20.0},
        "request_throughput": {"unit": "requests/sec", "avg": throughput},
        "output_token_throughput": {"unit": "tokens/sec", "avg": throughput * 128},
        "time_to_first_token": {"unit": "ms", "avg": ttft_p50, "p50": ttft_p50, "p99": ttft_p50 * 2},
        "inter_token_latency": {"unit": "ms", "avg": 9.0, "p50": 9.0, "p99": 12.5},
        "request_latency": {"unit": "ms", "avg": 1300.0, "p99": 1500.0},
    }
    if good is not None:
        summary["good_request_fraction"] = {"unit": "ratio", "avg": good}
    (directory / "profile_export_aiperf.json").write_text(json.dumps(summary))
    if records is not None:
        lines = [
            json.dumps(
                {
                    "metadata": {"turn_index": turn, "benchmark_phase": "profiling"},
                    "metrics": {
                        "input_sequence_length": {"value": prompt, "unit": "tokens"},
                        "time_to_first_token": {"value": first, "unit": "ms"},
                    },
                    "error": None,
                }
            )
            for turn, prompt, first in records
        ]
        (directory / "profile_export.jsonl").write_text("\n".join(lines) + "\n")
    return directory


def test_percentile_interpolates() -> None:
    assert summarize.percentile([1, 2, 3, 4], 50) == 2.5
    assert summarize.percentile([7], 99) == 7
    assert summarize.percentile([1, 2, 3, 4, 5], 100) == 5


def test_parse_runs_splits_at_the_last_equals_sign(tmp_path: Path) -> None:
    runs = summarize.parse_runs(["0.5x capacity (2.5/s)=artifacts/rate-0.5", "a=b=dir"])
    assert runs == [("0.5x capacity (2.5/s)", Path("artifacts/rate-0.5")), ("a=b", Path("dir"))]
    with pytest.raises(SystemExit):
        summarize.parse_runs(["no-separator"])


def test_table_has_a_row_per_run_and_drops_empty_columns(tmp_path: Path, capsys) -> None:
    one = write_run(tmp_path / "one", ttft_p50=40.0, throughput=2.0)
    two = write_run(tmp_path / "two", ttft_p50=900.0, throughput=5.5)
    out = tmp_path / "summary.md"
    summarize.main(["table", "--out", str(out), f"1 user={one}", f"64 users={two}"])
    text = out.read_text()
    assert capsys.readouterr().out.strip() == text.strip()
    lines = text.strip().splitlines()
    assert len(lines) == 4  # header, rule, two rows
    assert "TTFT p50 ms" in lines[0] and "req/s" in lines[0]
    assert "good %" not in lines[0] and "prefix hit %" not in lines[0]
    assert lines[2].startswith("| 1 user ") and "40" in lines[2]
    assert "900" in lines[3]


def test_table_shows_goodput_and_cache_hits_when_present(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", good=0.93)
    (run / "cache_hit_rate.txt").write_text("87.5\n")
    text = summarize.render([summarize.summary_row("pool", run)])
    assert "good %" in text and "93" in text
    assert "prefix hit %" in text and "87.5" in text


def test_an_empty_cache_hit_file_is_ignored(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run")
    (run / "cache_hit_rate.txt").write_text("\n")
    assert summarize.cache_hit_percent(run) is None


def test_capacity_prints_the_request_rate(tmp_path: Path, capsys) -> None:
    run = write_run(tmp_path / "run", throughput=7.12345)
    summarize.main(["capacity", str(run)])
    assert capsys.readouterr().out.strip() == "7.123"


def test_a_missing_summary_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="did the run fail"):
        summarize.main(["table", f"x={tmp_path}"])


def test_turns_table_shows_ttft_by_turn_for_each_run(tmp_path: Path, capsys) -> None:
    cached = write_run(
        tmp_path / "on",
        records=[(0, 1100, 50), (0, 1100, 70), (1, 2300, 40), (1, 2300, 44), (2, 3500, 45)],
    )
    plain = write_run(
        tmp_path / "off",
        records=[(0, 1100, 55), (1, 2300, 120), (2, 3500, 210)],
    )
    summarize.main(["turns", f"cache on={cached}", f"cache off={plain}"])
    rows = capsys.readouterr().out.strip().splitlines()
    assert len(rows) == 5  # header, rule, three turns
    assert "cache on TTFT p50 ms" in rows[0] and "cache off prompt tok" in rows[0]
    assert rows[2].startswith("| 1 ") and "60" in rows[2]  # median of 50 and 70
    assert "210" in rows[4]


def test_turn_stats_skip_failed_and_warmup_records(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    good = {
        "metadata": {"turn_index": 0, "benchmark_phase": "profiling"},
        "metrics": {
            "input_sequence_length": {"value": 100},
            "time_to_first_token": {"value": 10.0},
        },
        "error": None,
    }
    failed = {**good, "error": {"code": 500}}
    warmup = {**good, "metadata": {"turn_index": 0, "benchmark_phase": "warmup"}}
    (run / "profile_export.jsonl").write_text("\n".join(json.dumps(r) for r in (good, failed, warmup)) + "\n\n")
    assert summarize.turn_stats(run) == {0: (100.0, 10.0, 1)}
