# HTTP interface

The server listens on `http://127.0.0.1:8002`. It has no login.

## For your programs

### `POST /v1/chat/completions`

The OpenAI form. `model` is an alias such as `auto/chat`, or the full name of one model. A full name goes to that model only.

All other fields go to the provider as you send them, except `stream` and `stream_options`. A client that asks for a stream gets the finished answer in one event.

A request can take about 280 seconds when models fail. Give your program a longer time limit.

An answer from an alias has two extra headers: `x-mesh-routed-model` names the model, `x-mesh-attempts` is the number of tries.

| status | when |
|---|---|
| 200 | a model answered |
| 400 | the request is not a JSON object with a list of messages, or every model refused it. The message has the reason |
| 403 | the request comes from a web page of another site |
| 502 | the one model that you named failed. `attempt` says why |
| 503 | every model failed, or the key is wrong. `models_tried` has the name, status and time of each try. Or the provider's list can not be read |

The statuses of a try are `ok`, `http-` and the provider's code, or one of these:

| status | meaning |
|---|---|
| `http-598` | no answer: the time limit ran out or the connection broke |
| `http-599` | the answer was not JSON, or this computer has no network |
| `fidelity-fail` | the answer [did not pass the check](routing.md#what-counts-as-an-answer) |
| `skipped-...` | not asked, for lack of time or because of a 429 |

### `GET /v1/models`

The aliases, then the models that the server knows. The models appear after the first request.

## To see what it does

| address | shows |
|---|---|
| `GET /health` | `healthy` or `degraded` with status 200, `unhealthy` with 503. Unhealthy means that the provider's list can not be read, that the provider refused the key in the last request, or that an alias had only failures in the last 30 minutes and has no model left |
| `GET /mesh/status` | for each alias: the order (`ranking_all`), the evidence (`scores`, `rank_inputs`), who is left out and why (`excluded`), and the time limits |
| `GET /mesh/models` | the models that are not gone, and who rests |
| `GET /mesh/exclusions?hours=168` | how often each rule left a model out, for all requests and for the ones that failed |
| `GET /mesh/discovery` | the last discovery passes |

## To make it look

| address | does |
|---|---|
| `POST /mesh/probe` | one discovery pass: reads the provider's list again and tests the largest models for each alias. It can take minutes, and each test is a request with your key |
| `POST /mesh/score` | tests the largest models for each alias, also those with evidence. Needs `scoring.enabled` |

Both answer 429 while they are still at work.
