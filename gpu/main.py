"""GPU backend entry point (gpu/console.py drives it, or call it directly).

Subcommands:
  train [opts...]     -> train.main()
  generate [opts...]  -> peripheral.generate()
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peripheral  # noqa: E402
import train  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: gpu/main.py {train|generate} [options]")
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "train":
        train.main(rest)
    elif cmd == "generate":
        peripheral.generate(rest)
    else:
        print(f"unknown GPU subcommand: {cmd}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
