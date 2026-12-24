# How it picks a model

`GET /mesh/status` shows all of this for each alias: the order, the evidence, and the reason why a model is left out.

## Which models an alias stands for

The first request reads the provider's `/models` list. An alias stands for every model in that list, except the names that its `exclude` patterns match. The patterns that ship leave out models for speech, images, video, embedding, ranking and safety checks, and a few models for one narrow job. They only see the name. Where that is not enough, make [an alias of your own](settings.md#aliases).

A listed model is not always one that works. Providers keep retired models in the list. When a model answers with 404 or 410, it is marked as gone and not asked again.

The list is read again by a discovery pass: `POST /mesh/probe`. [Run it all the time](service.md) shows how to do that every six hours. A pass adds the models that are new, marks those that left the list, and gives a gone model one more try after seven days.

## In which order

The server sorts by these four, in this order:

1. **State**, from the last 20 tries within 24 hours:

   | state | meaning |
   |---|---|
   | healthy | it answered, and quickly |
   | overloaded | it answered, but slowly: 20 seconds or more at the 95th percentile |
   | unknown | not tried in the last 24 hours |
   | failing | tried, and it never answered |

2. **Size**, as a guess at quality. The number in the name decides: 100b and more is level 5, 45b level 4, 18b level 3, 7b level 2, less is level 1. Without a number, a word such as `large` or `mini` decides. Without both, it is level 3. Set `router.tier_overrides` where the guess is wrong.
3. **Speed**: the time within which 95 % of its answers came.
4. **Name**, so that the order is always the same for the same evidence.

A new install knows nothing yet, so its first request starts with the largest model.

Each kind of work keeps its own evidence. A model that fails at one alias can be first at another. Only a rest after a failure and "gone" hold for all aliases.

## Who is left out

These rules take a model out of the order for a while. The names are the ones in `excluded` of `/mesh/status`.

| name | when | for how long |
|---|---|---|
| `gone` | it answered 404 or 410, or left the provider's list | until a discovery pass brings it back |
| `quota_cooldown` | it answered 429 | as long as `Retry-After` says, at least 10 seconds. Without that header 1 second, doubling up to 30 minutes |
| `breaker_cooldown` | it hung once, or failed three times in a row | 30 seconds, doubling up to 5 minutes. After 401 or 403: 5 minutes, or until there is another key |
| `reject` | it refused the test question or a request of the memory tool: 400, 413 or 422 | 7 days, or until it answers one |
| `fidelity_cooldown` | two answers in a row did not pass the check below | 60 seconds, doubling up to 15 minutes, or until one passes |
| `success_floor` | fewer than half of its tries worked, from 4 tries on | until newer tries change that, at most 24 hours |
| `thin_evidence_floor` | it had only 3 tries, and 2 of them failed | the same |
| `latency_floor` | its slow answers take longer than 75 seconds, from 4 tries on. With a longer time limit, this is longer too | the same |
| `budget_floor` | an average try leaves no time for a second full one. With the default numbers this can not happen | the same |

A model "hangs" when a failed try took 20 seconds or its whole time limit. One is enough, because each further one would cost another caller the same wait.

When a cooldown is over, the model gets one try. If that works, it is back.

A chat that a model refuses with 400, 413 or 422 changes nothing for that model, because the next chat looks different. A 401 or 403 is about your key, so it does not count as a failure.

## One request

A request has 280 seconds. Each model gets up to 90 of them. When its first bytes come late, it can take longer.

1. **In order.** The server asks up to 8 models, one after the other. If all of them refuse a chat with 400, 413 or 422, the request itself is wrong. It ends here with a 400. If all of them answer 401 and no model has ever answered, the key is wrong. It ends here with a 503.
2. **A quick look.** If all of them failed, the evidence may be old. The server sends a test question to up to 4 models, first to those that it has not asked, also when they rest after a failure. Then it asks the ones that pass. The test questions get a quarter of the time that is left, at least 15 seconds.
3. **The rest.** Then it asks up to 12 of the models that it has not asked yet, also those that a rule leaves out. It skips models that are gone or rest after a failure.

After that, the answer is a 503 with every failed try in `models_tried`. The server does not start a try with less than 12 seconds left: it could not finish, and would count against the model.

## What counts as an answer

- **For a chat**, a text that is not empty, or a tool call, in the OpenAI form. The same is true for a request that names one model.
- **With a JSON schema** in `response_format`, the text must be JSON that fits the top level of the schema: its type, the required keys, and the type and allowed values of each key. Deeper levels are not checked.
- **`auto/retain` and `auto/consolidation`** expect the JSON of the memory tool that they are made for, also without a schema.

An answer that does not pass counts as a failure, and you never see it.

## When the provider says "slow down"

A 429 is about your key, so it holds for all models. The server waits as long as `Retry-After` says, 5 seconds without that header, and never more than 60. During that time it sends nothing. A wait does not count against a model.
