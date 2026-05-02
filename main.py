"""
Entry point dispatcher. Each subcommand delegates to the matching module's main().

Usage:
    python main.py extract          # Stage 1: rollouts -> pooled activations
    python main.py analyze          # Stage 2: diff vectors + AUROC + candidate layers
    python main.py test-gating      # Smoke test: phase gating + control token detection
    python main.py tune             # Interactive alpha tuner
    python main.py evaluate         # Held-out evaluation (requires --chosen)

Or use the installed console scripts directly (after `pip install -e .`):
    steer-extract
    steer-analyze
    steer-test-gating
    steer-tune
    steer-evaluate
"""
import sys


def main():
    commands = {
        "extract":      "src.steer_analysis.extract",
        "analyze":      "src.steer_analysis.analyze",
        "test-gating":  "src.steer_eval.test_gating",
        "tune":         "src.steer_eval.tune_alpha",
        "evaluate":     "src.steer_eval.evaluate",
    }

    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd not in commands:
        print(f"Unknown command {cmd!r}. Known: {list(commands)}", file=sys.stderr)
        sys.exit(1)

    import importlib
    # Shift argv so the subcommand's argparse sees clean args.
    sys.argv = [f"main.py {cmd}"] + sys.argv[2:]
    mod = importlib.import_module(commands[cmd])
    mod.main()


if __name__ == "__main__":
    main()
