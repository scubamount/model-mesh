# Settings

Everything has a default, so the server starts without a file. To change something, write only that part to `~/.model-mesh/config.yaml` and start the server again.

```yaml
listen:
  host: 127.0.0.1
  port: 8002
provider:
  name: nim
  base_url: https://integrate.api.nvidia.com/v1
  api_key_env: NVIDIA_API_KEY
```

These are the defaults. When you change `base_url`, change `name` too: the server keeps the models of each name apart.

## The key

`api_key_env` is the name of an environment variable. If it is empty, the server looks for a line `NVIDIA_API_KEY=...` in `~/.model-mesh/.env`. It reads the key for each request, so you can change the file while it runs. Keep the file to yourself: `chmod 600 ~/.model-mesh/.env`.

## The folder

`~/.model-mesh` holds the settings, the key file, the results (`mesh.db`) and counts for each request and pass (`audit/`). Set `MESH_HOME` to use another folder. Each folder is its own install.

## Aliases

An alias is a model name that stands for many models.

| alias | for | answer |
|---|---|---|
| `auto/chat` | any chat | text |
| `auto/retain`, `auto/consolidation` | the agent memory [Hindsight](https://github.com/hindsightai/hindsight), when it saves and merges facts | its JSON |
| `auto/reflect` | Hindsight, when it answers from memory | text |
| `auto/evolve` | long instructions, for example from [DSPy](https://github.com/stanfordnlp/dspy) | text |

A memory holds personal data, and NVIDIA's trial terms forbid that. Use another provider for Hindsight.

To name the models yourself, add an alias. A pattern is a full name, a part of a name, or a name with `*`. Capital letters make no difference. This alias takes one model and all models of one vendor, without the embedding ones:

```yaml
aliases:
  auto/mine:
    include: ["vendor/large-120b", "other-vendor/*"]
    exclude: ["embed"]
```

An alias can have an `op_class`. That is the kind of work: aliases with the same `op_class` share their evidence and time limits. Without one it is `chat`.

To switch an alias off, set it to `null`: `auto/retain: null`.

## Time limits

A model that hangs costs its whole limit before the next one is asked. If you want short answers, set a shorter one:

```yaml
router:
  request_timeout_s: 30
```

An answer that takes longer to write is then cut off too, and the next model starts from the beginning. The aliases for Hindsight have a longer limit of their own, 135 seconds, in `request_timeout_s_by_op_class`.

Two rules for these numbers: twice `request_timeout_s` must be less than `total_budget_s`, so that a second model gets its turn. And `total_budget_s` must be less than the time that your own program waits.

## All settings of the router

| key | default | meaning |
|---|---|---|
| `router.request_timeout_s` | `90` | seconds for one model |
| `router.request_timeout_s_by_op_class` | `{consolidation: 135, reflect: 135, retain: 135}` | the same, for one kind of work |
| `router.total_budget_s` | `280` | seconds for one request |
| `router.max_attempts` | `8` | models asked in the first round |
| `router.reprobe_top_n` | `4` | models tested in the quick look |
| `router.probe_timeout_s` | `45` | seconds for one test question |
| `router.probe_timeout_s_by_op_class` | `{consolidation: 100, reflect: 100, retain: 100}` | the same, for one kind of work |
| `router.sweep_on_total_miss` | `true` | ask the rest in a third round |
| `router.sweep_max_models` | `12` | models asked in the third round |
| `router.min_useful_dial_s` | `12` | no try starts with fewer seconds left |
| `router.overload_p95_ms` | `20000` | slower answers than this make a model "overloaded", slower failures a "hang" |
| `router.tier_overrides` | `{}` | the size level of a model, 1 to 5: `{vendor/model: 5}` |
| `router.breaker_threshold` | `3` | quick failures in a row until a model rests |
| `router.breaker_cooldown_s` | `30` | the first rest in seconds, then doubling |
| `router.breaker_cooldown_max_s` | `300` | the longest rest |
| `router.auth_cooldown_s` | `300` | the rest after 401 or 403 |
| `router.provider_pause_default_s` | `5` | wait after a 429 without `Retry-After` |
| `router.provider_pause_max_s` | `60` | the longest wait after a 429 |
| `router.quota_backoff_base_s` | `1` | first cooldown of the model that answered 429, then doubling |
| `router.quota_backoff_max_s` | `1800` | the longest of these cooldowns |
| `router.quota_cooldown_floor_s` | `10` | the shortest one when there is a `Retry-After` |
| `router.min_success_rate` | `0.5` | a model with fewer good tries is left out |
| `router.min_samples_for_floor` | `4` | tries before that rule applies |
| `router.min_failures_for_thin_floor` | `2` | with fewer tries than that: failures until a model is left out |
| `router.max_p95_ms_for_eligibility` | `75000` | a model with slower answers is left out. More for a longer time limit |
| `router.fidelity_cooldown_base_s` | `60` | first rest after two answers that did not pass the check |
| `router.fidelity_cooldown_max_s` | `900` | the longest one |

## Discovery and scoring

| key | default | meaning |
|---|---|---|
| `discovery.probe_top_n` | `6` | models tested for each alias in a discovery pass. `null` tests all |
| `discovery.max_probes_per_pass` | `25` | models tested in one pass |
| `scoring.enabled` | `false` | test the largest models on a timer, without waiting for requests |
| `scoring.interval_s` | `1800` | seconds between two of these rounds |
| `scoring.probe_top_n` | `6` | models tested for each alias in one round |

Every test is a real request with your key. A pass skips models that it has evidence for, and models that never answered in the last seven days.
