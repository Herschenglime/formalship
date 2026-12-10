"""The `formalship` command and its subcommand dispatch."""
import re

import pytest

from formalship import cli


@pytest.mark.parametrize("argv", [[], ["--help"], ["-h"]], ids=["no args", "--help", "-h"])
def test_help_lists_every_subcommand(argv, capsys):
    cli.main(argv)
    out = capsys.readouterr().out
    assert all(name in out for name in cli.COMMANDS)


def test_unknown_subcommand_exits_with_usage(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["nonsense"])
    assert exc.value.code == 2
    assert "unknown command 'nonsense'" in capsys.readouterr().err


@pytest.mark.parametrize("name", sorted(cli.COMMANDS))
def test_subcommand_help_names_the_full_command(name, capsys):
    with pytest.raises(SystemExit):
        cli.main([name, "--help"])
    assert f"{cli.PROG} {name}" in capsys.readouterr().out


def test_sprite_subcommand_runs(capsys):
    cli.main(["sprite", "keys"])
    assert "transparent" in capsys.readouterr().out


def _solve_map(argv, tmp_path, capsys):
    from formalship.mdp import run_mdp
    run_mdp.main(argv + ["--episodes", "20", "--plot", str(tmp_path / "m.png")])
    out = capsys.readouterr().out
    return {re.sub(r"\(\d+\.\d+s\)", "", ln) for ln in out.splitlines()
            if ln.startswith(("Start state in Attr(F)?", "Min-fuel over A_safe"))}, out


@pytest.mark.parametrize("extra", [[], ["--patrol"], ["--max-fuel", "15"]],
                         ids=["stationary", "patrol", "fuel15"])
def test_factored_gives_the_same_solution(extra, tmp_path, capsys):
    explicit, _ = _solve_map(extra, tmp_path, capsys)
    factored, out = _solve_map(extra + ["--factored"], tmp_path, capsys)
    assert factored == explicit and "grid states" in out


@pytest.mark.parametrize("command", [
    ["mdp", "--episodes", "5", "--plot", "{dir}/plot.png"],
    ["pomcp", "--episodes", "1", "--simulations", "10", "--particles", "10", "--max-steps", "5"],
    ["belief", "--episodes", "2", "--resolution", "2"],
], ids=["mdp", "pomcp", "belief"])
def test_recorded_mission_can_be_watched(tmp_path, command):
    """The two planners' --record option, through the command line, into `watch`."""
    replay, gif = tmp_path / "mission.json", tmp_path / "mission.gif"
    cli.main([a.format(dir=tmp_path) for a in command] + ["--record", str(replay)])
    cli.main(["watch", str(replay), "--gif", str(gif)])
    assert gif.stat().st_size > 0
