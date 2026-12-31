# Model Mesh request path, 30 December 2026

**The standalone Blood server was faster than Python in all 28 measured pairs.** A warm request took 1.370 ms instead of 2.066 ms. A batch of 128 took 35.881 ms instead of 120.707 ms. Only the batches of 16 and 128 met the 2× target. The hybrid extension did not reach 2× in any case. The installed `model-mesh` command still runs Python.

## Build and try the standalone server

From the checkout root, use Blood 0.0.28, a C compiler, and the system SQLite and libcurl libraries and headers. The standalone executable does not use Python. These commands use a temporary settings directory and a spare port. Choose another unused port if needed.

```sh
mkdir -p native/build
(cd native && blood build mesh.main -o build/model-mesh)
trial=$(mktemp -d)
printf 'listen:\n  port: 18082\nprovider:\n  api_key_env: MESH_TRIAL_KEY\n' > "$trial/config.yaml"
MESH_HOME="$trial" native/build/model-mesh
```

In another terminal, run `curl --noproxy '*' -fsS http://localhost:18082/v1/models`. This lists aliases without contacting a provider. Stop the foreground process with Ctrl-C. The trial has no provider key. For actual routing, set the provider in `config.yaml` and supply the configured key through the environment or a private `.env` in `MESH_HOME`, never as a command argument. The standalone server uses the Python settings, SQLite schema and audit directory. Run only one server on a given port. Building it does not change launchd. To run it as the login service on macOS, use `MESH_ENGINE=native sh scripts/install-launchd.sh`. `MESH_ENGINE=python` changes back.

## Measurements

One run of `python native/compare.py --times` on an Apple M4 Pro, macOS 27.3.1 arm64, CPython 3.12.14, Blood 0.0.28. Each row is the median of seven paired runs after one warm-up. The client measured wall time from opening connections until it read **all** replies. Each pair reversed the previous order. Load is the one-minute system load average sampled before each pair.

| Requests | Direct ms | Python ms | Hybrid ms | Standalone ms | Standalone wins vs Python | Load |
|---|---:|---:|---:|---:|---:|---:|
| First chat, including catalog | 1.053 | 5.303 | 5.025 | 2.774 | 7/7 | 3.38 to 3.50 |
| 1 warm | 0.408 | 2.066 | 2.245 | 1.370 | 7/7 | 3.38 |
| 16 at once | 1.974 | 17.291 | 16.638 | 5.334 | 7/7 | 3.59 |
| 128 at once | 13.400 | 120.707 | 117.974 | 35.881 | 7/7 | 3.59 |

Added time is the median of each pair's routed time minus its direct time. Memory is the server's median resident size just after each batch, not its peak. Columns list Python, hybrid and standalone in that order.

| Requests | Added ms | Resident MiB |
|---|---:|---:|
| First chat | 4.556 / 3.972 / 1.831 | 53.14 / 53.64 / 7.66 |
| 1 warm | 1.622 / 1.848 / 0.882 | 53.02 / 53.92 / 7.84 |
| 16 at once | 15.281 / 14.779 / 3.616 | 54.78 / 56.44 / 11.00 |
| 128 at once | 108.050 / 104.068 / 23.172 | 58.50 / 60.66 / 32.39 |

The provider listed two models and immediately returned a fixed answer on loopback. The first chat used a new empty database with the server already listening. The direct request specified the selected model and skipped the catalog. Each warm request made one upstream call. The hybrid runs Blood routing inside Python. The standalone server handles HTTP and routing itself, with system libcurl for upstream requests and SQLite for storage.

These numbers do not measure startup, live inference, remote networks, TLS, time to first token, sustained traffic, tail latency or other machines. They do not establish how much a real provider request would speed up. The earlier hybrid run used a different Python, compiler and system load, so compare engines within this run only.

## Reproduce the comparison

After building the standalone server, use Python 3.12 or newer with the project and development dependencies installed, plus CPython headers for the hybrid extension:

```sh
python native/build_engine.py
python -m pytest
python -m native.contracts
python native/compare.py
python native/compare.py --times
```

The three engines matched across 274 requests and 424 provider calls each. The comparison records the request from `examples/failover.py` locally and replays it alongside malformed inputs, 80 seeded bodies, 16 seeded model pools, retries, cooldown recovery, budget exhaustion, key rotation, tool streams, cut connections, a slow reader and 128 concurrent requests. It also checks that the standalone listener survives 60 idle connections with a 24-descriptor limit. No private traffic was used.

The comparison checks status, application headers, body, upstream requests, database rows, breaker state, audit records and router messages. It checks lengths and dates, folds header names, groups generated request IDs, and normalizes clocks and measured durations. It excludes server and client software identifiers. The socket contract runner passed 85 cases; seven cases requiring Python internals or a public bind were deselected. The full Python suite passed 660 tests.
