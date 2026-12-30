# SPDX-License-Identifier: Apache-2.0
"""Build the request engine for this interpreter, without installing it."""

import shlex
import subprocess
import sysconfig
from pathlib import Path

root = Path(__file__).resolve().parent
build = root / "build"
build.mkdir(exist_ok=True)
subprocess.run(
    [
        "blood",
        "build",
        ".",
        "--release",
        "--emit",
        "staticlib",
        "--emit-header",
        build / "mesh.h",
        "-o",
        build / "libmesh.a",
    ],
    check=True,
    cwd=root / "hybrid",
)
subprocess.run(
    [
        *shlex.split(sysconfig.get_config_var("LDSHARED")),
        "-O3",
        "-fPIC",
        "-I" + sysconfig.get_path("include"),
        "-Ibuild",
        "bridge.c",
        "build/libmesh.a",
        "-o",
        "build/_mesh" + sysconfig.get_config_var("EXT_SUFFIX"),
    ],
    check=True,
    cwd=root,
)
