# Model Mesh request path, 28 December 2026

**Keep Python.** A single warm request took 2.925 ms in Python and 3.023 ms with the Blood extension. At 16 concurrent requests the extension was slower in five of seven pairs. No case met the 2× target. The installed command is unchanged.

Blood chooses the models, grants time to retries and probes, forwards the request, checks health and builds the stream events. Like the reference, it waits for a complete answer before sending the first event. Python still runs the HTTP server and client, JSON codec, answer checks, SQLite store, shared cooldowns and audit writer. Those calls still cross the interpreter, including repeated lookups for each candidate. Compiling the routing decisions did not remove that work. The timings do not isolate the cost of each call.

## Measurements

Medians of seven paired runs after one warm-up. Each row measures wall time from the client opening the connections until it has read **all** replies. Added time is the median of each pair's routed time minus its direct time, not a subtraction of the two medians. Memory is the server's resident size just after each batch, not peak memory.

| Requests | Direct ms | Python ms | Blood ms | Added ms, Python / Blood | MiB, Python / Blood | Blood faster | One-minute load |
|---|---:|---:|---:|---:|---:|---:|---:|
| First chat, including catalog | 2.704 | 13.981 | 9.985 | 13.275 / 8.277 | 55.23 / 55.55 | 5/7 | 110–135 |
| 1 warm | 0.664 | 2.925 | 3.023 | 2.340 / 2.491 | 55.17 / 55.72 | 3/7 | 138 |
| 16 at once | 3.711 | 26.897 | 39.116 | 22.947 / 33.574 | 56.84 / 57.92 | 2/7 | 138 |
| 128 at once | 22.192 | 321.530 | 319.335 | 299.392 / 299.534 | 61.62 / 62.78 | 4/7 | 145–147 |

Apple M4 Pro, macOS 27.3, CPython 3.13.18, Blood 0.0.23. Load was very high. Small differences are inconclusive. Each pair reversed the previous order. Two local models were listed. The provider returned a fixed answer immediately. The first chat used a new empty database with the server already listening. The direct request specified the selected model and skipped the catalog. Each warm chat made exactly one upstream call. No live inference, remote network or other platform was measured.

## Reproduce

From this checkout with the project dependencies, CPython headers, a C compiler and Blood on the path:

```sh
python native/build_engine.py
python native/compare.py
python native/compare.py --times
```

The comparison ran 136 requests and 277 provider calls per engine. It recorded the request made by `examples/failover.py` on loopback and replayed it, then covered malformed bodies, 80 seeded requests, 16 seeded model pools, refusals, cooldowns, retries, health, streaming with tools, cut connections and a slow reader. No private traffic was used.

Both paths matched on response status, headers and body, upstream requests, sample grouping, breaker state, exclusion records and router messages. The comparison checks the date and body length before normalizing dates and variable latency fields. It compares groups rather than random request IDs and omits timestamps and measured durations from the log and database comparison. The existing chat and HTTP contract tests also passed with the Blood handlers installed (82 tests).
