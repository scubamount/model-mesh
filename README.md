<a href="https://scubalabs.pages.dev/"><img src="docs/header.png" width="1280" alt="Model Mesh: One address. Many models. Three glass nodes form a triangle."></a>
# Model Mesh

Point your OpenAI client at one local address for hosted models. Use an alias such as `auto/chat` to let Model Mesh try another model if the first fails. A full model name selects only that model.

[Run the failover example](#quick-start) without a key. Three simulated models fail before `demo/dune-8b` answers. Watch which model gets the second request first. If every attempt fails, the server can return `503`.

## What you get

- **One name for many models.** `auto/chat` stands for all text models that your provider lists.
- **A second attempt.** With an alias, an error, an empty answer or 90 seconds without one can send the request to another model.
- **A memory of what works.** The next request starts with a model that answered. A model that hangs, or fails three times in a row, is left out for 30 seconds, then longer, up to 5 minutes.
- **The reason for each choice.** `GET /mesh/status` shows the order of the models and why one is left out.

## Quick start

You need Python 3.12 or newer on macOS or Linux. You do not need a key for this part.

```sh
git clone https://github.com/scubamount/model-mesh
cd model-mesh
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/python examples/failover.py
```

[The example](examples/failover.py) starts a fake provider with four models, three of which fail. Then it asks `auto/chat` twice and prints what the provider sees:

```text
First request to auto/chat
  demo/atlas-120b  503 overloaded
  demo/birch-70b   404 retired
  demo/cedar-31b   no answer within 1 second
  demo/dune-8b     200 answers
  Answer: Hello from demo/dune-8b.
Second request to auto/chat
  demo/dune-8b     200 answers
  Answer: Hello from demo/dune-8b.
```

## Use it with a provider

Without a settings file, the server uses NVIDIA's hosted models. Get a key at [build.nvidia.com](https://build.nvidia.com) and start the server:

```sh
export NVIDIA_API_KEY=your-key
.venv/bin/model-mesh
```

Ask it from a second terminal:

```sh
curl http://127.0.0.1:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "auto/chat", "messages": [{"role": "user", "content": "Say hello."}]}'
```

In a program that speaks to OpenAI, set the base URL to `http://127.0.0.1:8002/v1` and the model to `auto/chat`. If it wants a key, type anything: the server uses its own.

NVIDIA offers these hosted models for trying out, not for production. [Its trial terms](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf) also forbid personal and confidential data.

For another provider, write this to `~/.model-mesh/config.yaml`. The provider must have `/models` and `/chat/completions` in the OpenAI form.

```yaml
provider:
  name: my-provider
  base_url: https://api.example.com/v1
  api_key_env: MY_PROVIDER_KEY
```

## How it works

1. The first request reads the provider's model list. Models whose names say speech, embedding or another job than chat are left out.
2. Models that answered in their last 20 tries come first: the larger before the smaller, and with the same size the faster one. The size comes from the name, such as `120b`.
3. The server asks them in this order until one answers, 24 have failed or 280 seconds are over. An answer counts when it is not empty. If the request has a JSON schema, the answer must fit its top level.
4. When the provider says "slow down" (429), the server waits as long as it asks, up to 60 seconds. All models share your key, so it does not ask another one in that time.
5. The results go into a SQLite file in `~/.model-mesh`: model names, times and status codes. Your texts are not in it.

`audit/exclusions.jsonl` records each routed request without its text. Use `request_id` to find its rows in the SQLite `samples` table. Leave out `source = 'probe'` when checking whether the client got an answer: a test question can succeed even when the request fails.

`elapsed_ms` measures the whole route. `dial_count` includes recovery probes (`probe_dial_count`). `status_counts` counts calls by outcome and `skip_counts` counts local skips by reason. `terminal_category` reports success, an exhausted budget, failed calls, only local skips or no attempts. Older records lack these fields.

## Limits

- A model that hangs costs about 90 seconds before the next one is asked. Three of them use up the time of a request, and it ends with an error. If you want short answers, [set a shorter limit](docs/settings.md#time-limits).
- The server checks that an answer is there, not that it is right. The size in a name is only a guess at quality. You can [name the models yourself](docs/settings.md#aliases).
- An answer comes in one piece, also when a program asks for a stream.
- When an alias retries, another model receives your text. All models belong to the one provider in your settings.
- The server has no login. Keep it on `127.0.0.1`. [SECURITY.md](SECURITY.md) says what it stores and sends.

## What changed in 0.1.1

If a connection breaks before the full answer arrives, an alias can try another model. The log hides your provider key even if it appears in the text. Run `model-mesh --version` to check your installation.

## More

- [How it picks a model](docs/routing.md)
- [Settings](docs/settings.md)
- [HTTP interface](docs/api.md)
- [Run it all the time](docs/service.md)

To run the tests: `.venv/bin/pip install -e ".[dev]"`, then `.venv/bin/python -m pytest`. They need no network and no key.

## Licence

[Apache-2.0](LICENSE). It uses FastAPI (MIT), Uvicorn (BSD-3-Clause) and PyYAML (MIT). [NOTICE](NOTICE) names the projects that its waiting times come from. Not affiliated with NVIDIA or OpenAI.

Part of [Scuba Labs](https://scubalabs.pages.dev/).

The code is open under the Apache License 2.0. The Scuba Labs name, signs, pictures, films and design are not part of that license.
