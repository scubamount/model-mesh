"""Show the installed version without opening the server's database."""

import sys


def main() -> None:
    if sys.argv[1:] == ["--version"]:
        from importlib.metadata import version

        print("model-mesh", version("model-mesh"))
        return

    from .app import main as serve

    serve()


if __name__ == "__main__":
    main()
