"""The `formalship` command: one entry point, one subcommand per tool.

    uv run formalship mdp [--patrol ...]             solve a map and compare policies
    uv run formalship belief                         solve the problem with one hidden patrol
    uv run formalship pomcp [--episodes N ...]       plan with hidden threats and a faulty radar
    uv run formalship watch RECORDING                play back a recorded mission
    uv run formalship render MAP --out PNG           draw a map as pixel art
    uv run formalship mapgen --seed 7 [--count N]    generate maps
    uv run formalship sweep --seeds 5 --enemies 1 2  evaluate policies over generated maps
    uv run formalship experiments [NAME ...]         rerun the missions behind the results
    uv run formalship figures [NAME ...]             draw the figures from the saved results
    uv run formalship sprite dump|write|keys|sheet   edit sprites as ASCII art

Each subcommand is a module with `main(argv, prog)`. To rename the command, change PROG here and
the script name in pyproject.toml.
"""
from __future__ import annotations

import sys

PROG = "formalship"

# name -> (module, one-line help). Modules are imported only when their command runs.
COMMANDS = {
    "mdp": ("mdp.run_mdp", "solve a fully observable map and compare policies"),
    "belief": ("belief_mdp.run_belief", "solve the belief MDP for one hidden patrol"),
    "pomcp": ("pomcp.run_pomcp", "plan with hidden threats and a faulty radar"),
    "render": ("common.render", "draw a map file as pixel art"),
    "sprite": ("common.spritetool", "convert sprites to and from ASCII art"),
    "mapgen": ("mdp.mapgen", "generate maps whose mission the solver confirms"),
    "sweep": ("mdp.sweep", "evaluate planner and baselines over generated maps"),
    "experiments": ("evaluation.experiments", "rerun the missions behind the results"),
    "figures": ("evaluation.figures", "draw the figures from the saved results"),
    "watch": ("common.viewer", "play back a recorded mission"),
}


def usage() -> str:
    width = max(map(len, COMMANDS))
    lines = [f"usage: {PROG} <command> [args...]", "", "commands:"]
    lines += [f"  {name:<{width}}  {help_}" for name, (_, help_) in COMMANDS.items()]
    lines += ["", f"Run `{PROG} <command> --help` for a command's options."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        sys.stdout.write(usage())
        return
    name, rest = argv[0], argv[1:]
    if name not in COMMANDS:
        sys.stderr.write(f"{PROG}: unknown command '{name}'\n\n{usage()}")
        raise SystemExit(2)
    from importlib import import_module
    module = COMMANDS[name][0]
    import_module(f".{module}", __package__).main(rest, prog=f"{PROG} {name}")


if __name__ == "__main__":
    main()
