"""Running again with the output folder of an earlier run."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import find_project, project_env
from omegaconf import OmegaConf

from lightningtools import resuming
from lightningtools.cli import keep_metrics
from lightningtools.resuming import CHOSEN, AskToResume, find_last_checkpoint


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    monkeypatch.setenv(CHOSEN, "")  # so that it is restored afterwards
    monkeypatch.delenv(CHOSEN)
    monkeypatch.delenv("LOCAL_RANK", raising=False)


def save(path, step=5, age=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"global_step": step}, path)
    os.utime(path, (1e9 - age, 1e9 - age))
    return path


def choose(folder, **settings):
    cfg = OmegaConf.create({"hydra": {"run": {"dir": str(folder)}}} | settings)
    OmegaConf.set_struct(cfg, True)
    OmegaConf.set_readonly(cfg.hydra, True)  # both as hydra does
    AskToResume().on_run_start(cfg)
    return cfg


@pytest.fixture
def answer(monkeypatch):
    questions = []

    def _answer(*answers):
        remaining = list(answers)

        def reply(question):
            questions.append(question)
            return remaining.pop(0)

        monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
        monkeypatch.setattr("builtins.input", reply)
        return questions

    return _answer


def test_yes_continues_the_run(tmp_path, answer):
    checkpoint = save(tmp_path / "run" / "last.ckpt")
    questions = answer("what", "Y")

    cfg = choose(tmp_path / "run")

    assert (cfg.last_ckpt, cfg.resume) == (str(checkpoint), True)
    assert cfg.hydra.run.dir == str(tmp_path / "run")
    assert len(questions) == 2  # again after an answer that is neither
    assert "a checkpoint of step 5, saved 2001-09-0" in questions[0]


def test_no_starts_a_new_run_next_to_it(tmp_path, answer):
    save(tmp_path / "run" / "last.ckpt")
    (tmp_path / "run-v1").mkdir()
    answer("n")

    cfg = choose(tmp_path / "run")

    assert cfg.hydra.run.dir == str(tmp_path / "run-v2")
    assert "last_ckpt" not in cfg


@pytest.mark.parametrize("settings", [{}, {"resume": True}, {"last_ckpt": "a.ckpt"}])
def test_nothing_changes_without_a_checkpoint(tmp_path, settings):
    cfg = choose(tmp_path / "run", **settings)

    assert {k: v for k, v in cfg.items() if k != "hydra"} == settings
    assert cfg.hydra.run.dir == str(tmp_path / "run")


def test_setting_answers_the_question(tmp_path):
    checkpoint = save(tmp_path / "run" / "last.ckpt")

    assert choose(tmp_path / "run", resume=True).last_ckpt == str(checkpoint)
    assert choose(tmp_path / "run", resume=False).hydra.run.dir.endswith("run-v1")
    # a checkpoint of another run, chosen by the user
    cfg = choose(tmp_path / "run", resume=True, last_ckpt="other.ckpt")
    assert cfg.last_ckpt == "other.ckpt"


def test_interrupted_fine_tuning_can_be_resumed(tmp_path, answer):
    checkpoint = save(tmp_path / "run" / "last.ckpt")
    answer("y")
    cfg = choose(tmp_path / "run", last_ckpt="pretrained.ckpt")
    assert (cfg.last_ckpt, cfg.resume) == (str(checkpoint), True)


def test_auto_resumes_only_if_there_is_a_checkpoint(tmp_path):
    started = choose(tmp_path / "run", resume="auto", last_ckpt="pretrained.ckpt")
    assert (started.last_ckpt, started.resume) == ("pretrained.ckpt", False)

    checkpoint = save(tmp_path / "run" / "last.ckpt")
    restarted = choose(tmp_path / "run", resume="auto", last_ckpt="pretrained.ckpt")
    assert (restarted.last_ckpt, restarted.resume) == (str(checkpoint), True)


def test_other_values_are_rejected(tmp_path, capsys):
    with pytest.raises(SystemExit):
        choose(tmp_path, resume="no")
    assert "true, false or auto, not `no`" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("settings", "error"),
    [({}, "no terminal"), ({"resume": False}, "Set hydra.run.dir")],
)
def test_processes_of_torchrun_do_not_decide(
    tmp_path, monkeypatch, answer, settings, error
):
    """Each would ask, or pick a folder of its own."""
    answer("y")
    save(tmp_path / "run" / "last.ckpt")
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(SystemExit, match=error):
        choose(tmp_path / "run", **settings)
    monkeypatch.delenv(CHOSEN, raising=False)
    assert choose(tmp_path / "run", resume="auto").resume


def test_does_not_wait_without_a_terminal(tmp_path, monkeypatch):
    save(tmp_path / "run" / "last.ckpt")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit, match="resume=true .* or resume=false"):
        choose(tmp_path / "run")


def test_errors_stop_the_run(tmp_path, monkeypatch):
    """Hydra only warns about them, and would then train in the folder of the old run."""

    def fail(cfg):
        raise OSError

    monkeypatch.setattr(resuming, "choose_run", fail)
    with pytest.raises(SystemExit):
        choose(tmp_path)


def test_unreadable_checkpoint_is_mentioned(tmp_path, answer):
    (tmp_path / "last.ckpt").write_text("broken")
    questions = answer("n")
    choose(tmp_path)
    assert "last.ckpt" in questions[0] and "cannot be read" in questions[0]


def test_processes_of_other_gpus_do_the_same(tmp_path, monkeypatch, answer):
    checkpoint = save(tmp_path / "run" / "last.ckpt")
    answer("y")
    choose(tmp_path / "run")

    monkeypatch.setenv("LOCAL_RANK", "1")  # there is no answer left if it asks again
    assert choose(tmp_path / "run").last_ckpt == str(checkpoint)
    monkeypatch.setenv(CHOSEN, "")
    assert "last_ckpt" not in choose(tmp_path / "run")


def test_find_last_checkpoint(tmp_path):
    assert find_last_checkpoint(tmp_path / "missing") is None
    save(tmp_path / "last.ckpt", age=10)
    save(tmp_path / "checkpoints" / "step=9.ckpt")
    newest = save(tmp_path / "checkpoints" / "last.ckpt")
    assert find_last_checkpoint(tmp_path) == newest


def test_checkpoints_of_runs_inside_the_folder_are_left_out(tmp_path):
    save(tmp_path / "ablation" / "checkpoints" / "last.ckpt")
    (tmp_path / "ablation" / ".hydra").mkdir()
    (tmp_path / ".hydra").mkdir()
    assert find_last_checkpoint(tmp_path) is None
    own = save(tmp_path / "checkpoints" / "last.ckpt", age=10)
    assert find_last_checkpoint(tmp_path) == own


def test_metrics_from_before_resuming_are_kept(tmp_path):
    keep_metrics(tmp_path)
    for text in ("a", "b"):
        (tmp_path / "metrics.csv").write_text(text)
        keep_metrics(tmp_path)
    kept = {path.name: path.read_text() for path in tmp_path.iterdir()}
    assert kept == {"metrics-v1.csv": "a", "metrics-v2.csv": "b"}


def run(path, *overrides, stdin: Any = subprocess.DEVNULL):
    script = Path(sys.executable).parent / "lightning_trainer"
    result = subprocess.run(
        [script, "--config-name", "classifier", f"hydra.run.dir={path}", *overrides],
        check=False,
        cwd=find_project("classifier"),
        env=project_env(),
        timeout=120,
        capture_output=True,
        text=True,
        stdin=stdin,
    )
    return result.returncode, result.stdout + result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="has no pseudo-terminals")
def test_on_the_command_line(tmp_path):
    path = tmp_path / "run"
    assert run(path)[0] == 0
    config = (path / ".hydra" / "config.yaml").read_text()

    code, log = run(path, "trainer.max_epochs=2")
    assert code == 1 and "a checkpoint of step 8" in log
    # nothing of the old run is replaced before the answer
    assert (path / ".hydra" / "config.yaml").read_text() == config

    keyboard, terminal = os.openpty()
    os.write(keyboard, b"y\n")
    code, log = run(path, "trainer.max_epochs=2", stdin=terminal)
    os.close(terminal)
    os.close(keyboard)
    assert code == 0, log[-3000:]
    assert torch.load(path / "last.ckpt")["global_step"] == 16
    assert {"metrics.csv", "metrics-v1.csv"} <= {x.name for x in path.iterdir()}

    code, log = run(path, "resume=auto", "trainer.max_epochs=3")
    assert code == 0, log[-3000:]
    assert torch.load(path / "last.ckpt")["global_step"] == 24

    code, log = run(path, "resume=false")
    assert code == 0, log[-3000:]
    assert torch.load(tmp_path / "run-v1" / "last.ckpt")["global_step"] == 8
