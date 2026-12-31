# Run it all the time

## macOS

```sh
mkdir -p ~/.model-mesh
echo 'NVIDIA_API_KEY=your-key' >> ~/.model-mesh/.env
chmod 600 ~/.model-mesh/.env
sh scripts/install-launchd.sh
curl -s --retry 5 --retry-connrefused http://127.0.0.1:8002/health
```

The script makes two launchd agents for your user. One starts the server when you log in and again if it stops. The other runs a discovery pass at login and every six hours. A service does not see the variables of your shell, so the key has to be in the file. Keep the cloned folder: the service runs from it.

You can run the script again after an update. It keeps your settings and the server you chose, and it finds the agents and the folder that it made before. These variables change what it does the first time:

| variable | default | sets |
|---|---|---|
| `MESH_HOME` | `~/.model-mesh` | the folder for settings and results |
| `MESH_LABEL_PREFIX` | `local` | the start of the agents' names |
| `MESH_ENGINE` | `python` | the server: `python`, or `native` for [the Blood server](../RESULTS.md). `native` needs the `blood` compiler, but no Python |
| `MESH_HOST`, `MESH_PORT` | `127.0.0.1`, `8002` | the address, written to a new `config.yaml` |
| `MESH_PYTHON` | the first Python 3.12 or newer | the Python for the virtual environment |
| `MESH_DISCOVER_INTERVAL_S` | `21600` | seconds between two discovery passes |

To stop and remove it:

```sh
launchctl unload ~/Library/LaunchAgents/local.model-mesh.plist ~/Library/LaunchAgents/local.model-mesh-discover.plist
rm ~/Library/LaunchAgents/local.model-mesh.plist ~/Library/LaunchAgents/local.model-mesh-discover.plist
```

## Linux

Start `.venv/bin/model-mesh` with the tool that runs your services. For the discovery pass, let a timer send this every six hours:

```sh
curl -X POST http://127.0.0.1:8002/mesh/probe
```

Evidence is good for 24 hours. A pass refreshes what is older than 19 hours, so a pass that runs once a day comes too late.

## Keep a copy of the results

`mesh.db` holds what the server learned. Nothing can make it again except time. To copy it while the server runs:

```sh
sqlite3 ~/.model-mesh/mesh.db ".backup 'mesh-copy.db'"
```

## When something is wrong

**Every request ends with 401 or 403 in `models_tried`.** The server has no key or a wrong one. Put the right one into `~/.model-mesh/.env`. The next request uses it.

**`/health` says `degraded`.** Either no model is allowed at the moment but one answered in the last 30 minutes, or the alias had no request in that time. The text says which one.

**A model is missing from `ranking_all`.** Look it up in `excluded` of `/mesh/status`, then in [the table of rules](routing.md#who-is-left-out).

**Answers are slow.** Look at the header `x-mesh-attempts`. If it is more than 1, other models failed first. `x-mesh-routed-model` says who answered.
