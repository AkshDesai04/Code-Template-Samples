# `assets/`

Static data files loaded at runtime. Not code, not generated output.

## Contents

- **`model_pricing.csv`** — per-model token pricing, the lookup table behind all cost
  reporting.

## `model_pricing.csv`

Read once at process start by the `CostTracker` singleton
(`core/llm_models/cost_tracker.py`) and turned into an in-memory dict. Costs are reported when
`core/llm_models/usage.py` records a call; cache reads use the cached-token rate, and cache
writes are billed as input. The path is resolved from `__file__`, so it works regardless of the current working directory.

### Schema

```
sr,model_id,model_provider,model_type,api_type,release_date,deprication_date,
input_cost_per_million,output_cost_per_million,
input_cost_per_million_above_200k,output_cost_per_million_above_200k,
context_caching_cost_per_million
```

| Column | Used by the loader | Meaning |
|---|---|---|
| `sr` | yes | Row number. **A row is skipped unless this is a digit.** |
| `model_id` | yes | Lookup key. Must be non-empty. |
| `model_provider` | no | Documentation only. |
| `model_type` | no | Documentation only (`llm`, `embedding`, ...). |
| `api_type` | yes | `chat_completions`, `responses` or `N/A`. Read by `CostTracker.get_model_api_type()`; the OpenAI provider uses it to choose which API serves a model (unless `provider_options["api"]` forces one, or native tools require Responses). |
| `release_date` | no | Documentation only. |
| `deprication_date` | no | Documentation only. The misspelling is in the header. |
| `input_cost_per_million` | yes | USD per 1M input tokens. |
| `output_cost_per_million` | yes | USD per 1M output tokens. |
| `input_cost_per_million_above_200k` | yes | Tiered rate past 200k input tokens. |
| `output_cost_per_million_above_200k` | yes | Tiered rate past 200k output tokens. |
| `context_caching_cost_per_million` | yes | USD per 1M cached-read tokens. |

All prices are **USD per million tokens**. Empty cells and the literal `N/A` are parsed
as `0.0`, which for the two `above_200k` columns is what disables tiered pricing for
that row.

### Keys are bare model ids

`model_id` holds the bare name — `gemini-2.5-flash`, not `gemini/gemini-2.5-flash`.
The `provider/` prefix used in module configs is stripped by the provider before the
cost is recorded, and `calculate_cost` and `get_model_api_type` strip it again defensively.

### How lookup works

1. Exact match on `model_id` (after stripping any `provider/` prefix).
2. No match: a warning, and the call is reported at `$0.00`.

There is no prefix or substring matching. A dated snapshot such as `gpt-4o-2024-08-06` is only
priced if it has its own row (or the same id as an existing one).

**A missing row never blocks a call.** The request runs normally; only its reported cost
is zero. This is what lets a newly released model be used before anyone updates this
file.

### Tiered pricing

When an `above_200k` rate is non-zero and the token count exceeds **200,000**, the first
200k bills at the base rate and the remainder at the tiered rate. Input and output are
evaluated independently. Cached tokens have no tier.

## Editing

- Append rows; keep `sr` sequential and numeric, or the row is silently skipped.
- Use the bare model id, with no provider prefix.
- Use `N/A` for rates that do not apply.
- Prices change and introductory rates expire. Treat this file as a snapshot and
  re-check against provider pricing pages before trusting a cost report.
- Use `api_type` only for OpenAI models: leave it `N/A` elsewhere.

## Verifying a change

`tests/test_cost_tracker.py` covers the cost arithmetic. To sanity-check a row:

```python
from core.llm_models.cost_tracker import cost_tracker
print(cost_tracker.calculate_cost("your-model-id", 1_000_000, 1_000_000))
```

Use a token count **below 200,000** if you want to see base rates rather than tiered
ones.
