"""The tests get a state folder of their own.

`model_mesh.app` opens the database in $MESH_HOME when it is imported. pytest reads this
file before any test, so no test touches the folder of a real install.
"""

import atexit
import os
import shutil
import tempfile

_TEST_HOME = tempfile.mkdtemp(prefix="model-mesh-test-home-")
os.environ["MESH_HOME"] = _TEST_HOME
atexit.register(shutil.rmtree, _TEST_HOME, True)
