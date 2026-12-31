"""Show the installed version or the address without opening the server's database."""

import sys


def main() -> None:
    if sys.argv[1:] == ["--version"]:
        from importlib.metadata import version

        print("model-mesh", version("model-mesh"))
        return
    if sys.argv[1:] == ["--address"]:
        from .config import load_config

        listen = load_config()["listen"]
        print(f"{listen['host']}:{listen['port']}")
        return

    from .app import main as serve

    serve()


if __name__ == "__main__":
    main()
