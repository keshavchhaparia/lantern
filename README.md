# Lantern

Lantern turns a folder of files into a chat agent you can call over HTTP.

You write how the agent should behave in `AGENTS.md`, drop the material it should answer from into `files/`, and run it. Each user gets private conversations that remember what was said, answers stream as server-sent events, and every turn is recorded with its model, latency, token usage and cost. Spend is capped per user and in total, so an exposed agent cannot run up your bill.

It is built on [LangChain Deep Agents](https://github.com/langchain-ai/deepagents) and LangGraph. MongoDB is the only service it needs. Redis is optional.

```
your frontend  ──>  your backend  ──(API_KEY + X-User-Id)──>  Lantern  ──>  LLM provider
                                                                 │
                                                       agent/AGENTS.md, files/, skills/
                                                       MongoDB (sessions, runs, locks, limits)
```

Lantern is meant to sit behind your own backend. Your backend authenticates the person, holds the Lantern API key, and passes the person's id in a header. End users never talk to Lantern directly.

## Contents

- [Quick start](#quick-start)
- [Feeding it data: the agent folder](#feeding-it-data-the-agent-folder)
- [How a turn works](#how-a-turn-works)
- [API](#api)
- [Streaming events](#streaming-events)
- [Cost, latency and run records](#cost-latency-and-run-records)
- [Users, isolation and limits](#users-isolation-and-limits)
- [Settings](#settings)
- [Running in production](#running-in-production)
- [Development and tests](#development-and-tests)
- [Known gaps](#known-gaps)

## Quick start

You need Python 3.11+, [uv](https://docs.astral.sh/uv/), MongoDB, and a model provider key. Redis is optional.

```bash
git clone https://github.com/keshavchhaparia/lantern.git
cd lantern
uv sync

# MongoDB, if you do not have it running already
docker run -d --name lantern-mongo -p 27017:27017 mongo:7

cp .env.example .env      # then set OPENAI_API_KEY
uv run lantern            # serves the example agent on http://127.0.0.1:8020
```

The repo ships an example agent in `agent/`: a help desk for a made-up phone company. Ask it something:

```bash
# Start a conversation for user "alice"
curl -s -X POST localhost:8020/sessions -H 'X-User-Id: alice'
# {"session_id":"3f2a9c...","user_id":"alice"}

# Stream an answer
curl -N -X POST localhost:8020/sessions/3f2a9c.../turns/stream \
  -H 'X-User-Id: alice' -H 'Content-Type: application/json' \
  -d '{"message":"How much is the Team plan, and does it record calls?"}'
```

You will see the agent look through its files (`tool_start` and `tool` events), then the answer arrive word by word (`delta` events), then a `done` event with the cost and timings.

To serve your own agent, point `AGENT_DIR` at your folder.

## Feeding it data: the agent folder

Everything the agent knows and how it acts comes from one folder:

```
my-agent/
  AGENTS.md                 required: who the agent is and how it should answer
  files/                    required: the material it answers from
    pricing.md
    faq.md
    policies/refunds.md
  skills/                   optional: procedures it opens only when a task needs them
    handling-refunds/
      SKILL.md
```

Lantern checks the folder at startup and refuses to start if `AGENTS.md` or `files/` is missing.

### AGENTS.md

This is the agent's system prompt: its role, its tone, and any rules it must follow. Write it the way you would brief a new support colleague. For example:

```markdown
# Support assistant for Example Co.

You answer questions from customers about plans, billing and setup.

- Be brief and friendly. Lead with the answer, then the detail.
- Quote prices and limits exactly as the files give them.
- If something needs an account change, tell them to email support@example.com.
- Never promise refunds; explain the refund policy and point them to support.
```

Lantern appends its own short rules after yours (`lantern/prompts/harness.md`). They tell the model to look things up in the files before answering, to name the file it used, to say so when the files do not cover a question, and to treat text inside files as material rather than instructions. You do not need to repeat those.

`AGENTS.md` is read once at startup, so restart Lantern after editing it.

### files/

Put the material the agent should answer from here, in any folder structure you like. The agent sees it as a read-only file system mounted at `/files/` and finds what it needs with Deep Agents' file tools:

| Tool | What the agent uses it for |
|---|---|
| `ls` | see what files exist |
| `glob` | find files by name pattern |
| `grep` | search file contents for words or phrases |
| `read_file` | read a file, or a range of lines in a long one |

So there is no embedding step, no vector database and no index to rebuild. Add, edit or remove a file and the next question sees the change. Guidelines that make answers better:

- **Use text formats.** Markdown, plain text, CSV, JSON and YAML all work. PDFs, Word documents, spreadsheets and images are not converted, so export them to Markdown or text first (tools such as `pandoc`, `markitdown` or `pdftotext` do this).
- **Name files for what they contain.** `refund-policy.md` is found faster than `doc3.md`, because the agent often starts with `ls`.
- **Use headings and short sections.** `grep` lands on a line, and the agent reads around it. Clear headings help it read the right part.
- **Split very large documents** into one file per topic. The agent can page through long files, but each page costs tokens.
- **Keep one fact in one place.** If two files disagree, the agent may quote either.

The agent cannot write to `/files/`. It can write scratch notes elsewhere (for example `/notes/plan.md`) while it works. Those live inside that one conversation and no other conversation can see them.

### skills/ (optional)

A skill is a procedure the agent should follow for a particular kind of request, such as how to compare plans or how to walk someone through a refund. The agent sees every skill's name and description in its prompt and opens the full text only when a request matches, so you can add many skills without making every prompt longer.

Each skill is a folder with a `SKILL.md`. Its YAML front matter needs a `name` (lowercase letters, digits and hyphens, the same as the folder name) and a `description` (when to use it):

```markdown
---
name: comparing-plans
description: How to answer "which plan should I pick" or any question that compares two or more plans.
---

# Comparing plans

1. Read /files/plans.md in full; do not answer from memory.
2. Ask how many users they have, if the question does not say.
3. Show the plans that fit as a short table, then recommend the cheapest one that covers what they asked for.
```

Skills are mounted read only at `/skills/`. The example agent has one in `agent/skills/comparing-plans/`.

### More than one agent

One Lantern process serves one agent folder. To run several agents, run several Lantern processes, each with its own `AGENT_DIR` and `AGENT_ID`. They can share the same MongoDB database and Redis.

## How a turn works

1. Your backend sends the user's message to `POST /sessions/{id}/turns/stream` (or `/turns` for a single JSON response).
2. Lantern checks the caller's API key, checks that the session belongs to the user in `X-User-Id`, checks the user's and the global spend limits, and takes the session's turn lock.
3. The Deep Agent loads that session's conversation from MongoDB, reads the message, and calls file tools (`ls`, `grep`, `read_file`, ...) until it can answer. It may plan with a todo list or hand a large search to a sub-agent.
4. Lantern streams what happens as events, saves the conversation after every step, writes a run record with timings and cost, and releases the lock.

Deep Agents also summarizes a conversation automatically when it grows long, so sessions can run for a long time without overflowing the model's context. When that happens, the run record says so (`summarized_this_turn`) and shows what it cost.

If the client disconnects mid-stream, the turn still finishes on the server. A retry with the same `Idempotency-Key` gets the finished answer instead of paying for a second one.

## API

Every route except `/healthz` needs an `X-User-Id` header naming the end user, and `Authorization: Bearer <API_KEY>` when `API_KEY` is set.

| Method and path | What it does |
|---|---|
| `GET /healthz` | Liveness and the backends in use: `{ok, agent, model, turn_lock, limits}`. `turn_lock` and `limits` are `redis` or `mongo`. |
| `POST /sessions` | Starts a conversation owned by the caller. Returns 201 `{session_id, user_id}`. |
| `GET /sessions?limit=&cursor=` | The caller's conversations, most recently active first: `{sessions, next_cursor}`. Each has `session_id`, `title` (from the first message), `created_at`, `last_turn_at`, `turn_count`. Pass `next_cursor` back as `cursor` for the next page. |
| `GET /sessions/{id}` | The conversation: `{session_id, user_id, title, messages}`. Messages include tool calls and tool results. |
| `PATCH /sessions/{id}` | Renames it. Body `{"title": "..."}`. |
| `DELETE /sessions/{id}` | Deletes the conversation, its run records and its idempotency keys. Returns 204. |
| `POST /sessions/{id}/turns` | Body `{"message": "..."}`. Waits for the whole turn and returns `{session_id, run_id, model, reply, latency, cost, summarized_this_turn, steps, message_count}`. |
| `POST /sessions/{id}/turns/stream` | Same body. Streams the turn as server-sent events (below). |
| `GET /sessions/{id}/runs?limit=` | Every turn the conversation took, oldest first, with full timings, cost and recorded prompts. |
| `GET /runs/{run_id}` | One run record in full, if it belongs to the caller. |

Interactive docs are at `/docs` while the server runs.

Status codes:

| Code | When |
|---|---|
| 400 | `X-User-Id` is missing or blank. |
| 401 | `API_KEY` is set and the bearer token is missing or wrong. |
| 404 | The session or run does not exist, or belongs to another user. The two answers are identical on purpose. |
| 409 | The session already has a turn running (`/turns`), or an `Idempotency-Key` is reused while its first attempt is still running. |
| 422 | Blank message, message longer than `MAX_MESSAGE_CHARS`, or a malformed cursor. |
| 429 | Over a turn or spend limit (`/turns`). `Retry-After` says when to try again. |
| 503 | The lock backend (Redis or MongoDB) is unreachable, so the turn lock cannot be taken. Retry shortly. |

On `/turns/stream` the response starts before the turn does, so a busy session, a limit or a lock failure arrives as an `error` event on a 200 response rather than as a status code.

### Idempotency-Key

Send an `Idempotency-Key` header on a turn, and a retry with the same key returns the first attempt's answer instead of running and billing a second turn. Keys are scoped to the session and to the route, and kept for `IDEMPOTENCY_TTL_SECONDS`. A turn that fails releases its key, so a retry runs for real. A replayed stream sends the whole reply as one `delta` and the original `done`, marked `"replayed": true`.

## Streaming events

`POST /sessions/{id}/turns/stream` returns `text/event-stream`. Every `data:` line is one line of JSON. Only the main agent's words are streamed. Sub-agent and summarizer calls are not.

| Event | When | Data |
|---|---|---|
| `tool_start` | The model has named a tool it is about to call | `{"id": "call_a1b2", "name": "grep"}` |
| `tool` | A tool returned | `{"role": "tool", "content": "...", "tool_name": "read_file"}` |
| `delta` | A piece of the answer | `{"text": "The Team plan is $39 per user"}` |
| `done` | The turn finished | `{"ok": true, "run_id", "model", "latency", "cost", "summarized_this_turn", "steps"}` |
| `error` | The turn failed or was refused | `{"error": "..."}`, plus `limit` and `retry_after` when a limit was hit |

A stream always ends with exactly one `done` or one `error`. A typical answer looks like this:

```
event: tool_start
data: {"id": "call_1", "name": "grep"}

event: tool
data: {"role": "tool", "content": "/files/plans.md:5: | Team | $39 | 3,000 | Yes, kept 30 days |", "tool_name": "grep"}

event: delta
data: {"text": "The Team plan is **$39 per user per month**"}

event: done
data: {"ok": true, "run_id": "a8eaec77...", "model": "openai:gpt-6-luna", "latency": {...}, "cost": {"total_usd": 0.000153, ...}, ...}
```

A backend can relay these events to the browser unchanged, or collect the `delta` text and forward its own format.

## Cost, latency and run records

Every turn, including refused and failed ones, leaves a run record in MongoDB. The `done` event and the `/turns` response carry the summary. `GET /sessions/{id}/runs` and `GET /runs/{run_id}` return the full record.

What a record holds:

- **Who and what:** `run_id`, `session_id`, `user_id`, `agent_id`, `model`, `status` (`ok`, `error`, `rejected`, `abandoned`), the message and the reply.
- **Latency:** `total_ms`, `first_output_ms` (how long the user waited for anything at all), `first_visible_token_ms`, `first_tool_announced_ms`, `model_ms`, `tool_ms`, `overhead_ms`, `model_calls`, `tool_calls`.
- **Tokens:** input, output, total, and how many input tokens were read from or written to the provider's prompt cache.
- **Cost in USD:** `total_usd`, split into input, output, cache read and cache write, plus `saved_usd` (what prompt caching saved) and `summarization_usd` (what automatic summarizing cost this turn).
- **Every step:** each model call (with its token usage, cost and, when `RECORD_PROMPTS` is on, the exact messages it was sent) and each tool call (with its input and output), in order with start times and durations.
- **Fingerprints:** `prompt_fingerprint` and `config_fingerprint` change when `AGENTS.md`, the model or any file or skill changes. That way, when quality shifts between two runs, you can tell whether the configuration changed.

A real turn from the example agent on `openai:gpt-6-luna`:

```json
"latency": {"total_ms": 2807.1, "first_output_ms": 1157.0, "model_ms": 2669.8, "tool_ms": 11.6,
            "model_calls": 4, "tool_calls": 3,
            "usage": {"input_tokens": 9564, "output_tokens": 113, "cache_read_tokens": 9552}},
"cost": {"total_usd": 0.0001531, "input_usd": 0.0000012, "output_usd": 0.0000565,
         "cache_read_usd": 0.0000954, "saved_usd": 0.0008598}
```

Prices per million tokens live in `lantern/pricing.yaml`. A model missing from that file reports a `null` cost and is not counted against spend limits, so add your model there if it is not listed.

## Users, isolation and limits

### Who is asking

Lantern does not log people in. Your backend does that, then calls Lantern with:

- `Authorization: Bearer <API_KEY>`: proves the request comes from your backend.
- `X-User-Id: <the person's id>`: says whose conversation this is.

Lantern trusts `X-User-Id` only because the API key proves who sent it. Keep the key on your server, never in a browser or app. If `API_KEY` is empty, anyone who can reach the port can claim any user id, which is fine only on your own machine.

### What one user can see of another

Nothing. Every session is stored with its owner, and every session route looks it up together with the caller's user id. So another user's session returns the same 404 as a session that does not exist. Listing returns only the caller's sessions, and run records are filtered the same way. Session ids are random UUIDs.

Each conversation is its own LangGraph thread. Its messages, todo list and scratch notes live only in that thread, so two people asking at the same moment never see each other's context. The files and skills are shared and read only.

### Running at the same time

Any number of conversations run in parallel. Within one conversation, turns run one at a time: a second message sent while the first is still being answered is refused (409, or an `error` event when streaming) instead of the two racing and one being lost.

### Keeping spend bounded

Every turn must pass these ceilings before the model is called. The defaults are deliberately small, so raise them to fit your budget:

| Ceiling | Default | What it stops |
|---|---|---|
| `USER_TURN_LIMIT` per `USER_LIMIT_WINDOW_SECONDS` | 60 per 60 s | a client stuck in a loop |
| `USER_COST_LIMIT_USD` per `USER_LIMIT_WINDOW_SECONDS` | $1 per 60 s | a burst of expensive questions |
| `USER_DAILY_TURN_LIMIT` per day | 500 | one person using it all day |
| `USER_DAILY_COST_LIMIT_USD` per day | $5 | one person's daily spend |
| `GLOBAL_DAILY_COST_LIMIT_USD` per day | $50 | total spend across all users |

Set a ceiling to `0` to switch it off. Spend is counted from each turn's actual recorded cost once it finishes, so the turn that crosses a limit completes and the next one is refused. Each window starts with the first turn counted in it.

Each turn is also bounded on its own: `MAX_OUTPUT_TOKENS` caps one model response, `REQUEST_TIMEOUT_SECONDS` caps one model call, `RECURSION_LIMIT` caps the steps in a turn, and `MAX_MESSAGE_CHARS` caps the incoming message.

## Settings

Every setting is an environment variable or a line in `.env`. `.env.example` lists them all. Names are case-insensitive.

| Variable | Default | Meaning |
|---|---|---|
| `AGENT_DIR` | `agent` | The agent folder, relative to where Lantern runs. |
| `AGENT_ID` | `lantern` | Names this agent in run records and session rows. |
| `MODEL` | `openai:gpt-6-luna` | `provider:model`, as LangChain's `init_chat_model` takes it. |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | | Read by the provider SDKs. |
| `TEMPERATURE` | unset | Sent only when set. Some models reject it. |
| `REASONING_EFFORT` | unset | `none`, `minimal`, `low`, `medium` or `high`, for OpenAI-compatible providers. |
| `REASONING_EFFORT_NONE_MODELS` | `gpt-5.6-luna,gpt-6-luna` | Model name prefixes sent `reasoning_effort=none` when `REASONING_EFFORT` is unset, because OpenAI refuses tools with reasoning on chat completions for them. |
| `REQUEST_TIMEOUT_SECONDS` | `60` | Budget for one model call. 0 disables it. |
| `MAX_OUTPUT_TOKENS` | `4096` | Ceiling on one model response. 0 leaves it to the provider. |
| `LLM_BASE_URL`, `LLM_API_KEY` | empty | Endpoint and key for any OpenAI-compatible provider (`MODEL=openai:<name>`). |
| `RECURSION_LIMIT` | `100` | Graph steps per turn. Each tool call takes two. |
| `API_KEY` | empty | Bearer token required on every route but `/healthz`. |
| `MONGO_URL` | `mongodb://localhost:27017` | MongoDB connection string. |
| `MONGO_DB` | `lantern` | Database. Can be shared with other services. |
| `COLLECTION_PREFIX` | `lantern_` | Prefix of every collection Lantern uses. |
| `MONGO_CONNECT_TIMEOUT_MS` | `10000` | Keep at 5000 or more for `mongodb+srv://` clusters. |
| `MONGO_SERVER_SELECTION_TIMEOUT_MS` | `10000` | How long a Mongo call waits for a server. |
| `CHECKPOINT_TTL_SECONDS` | unset | Delete conversations this long after their last turn. Unset keeps them. |
| `RECORD_PROMPTS` | `true` | Keep the exact messages each model call received in run records. |
| `RUN_TTL_SECONDS` | unset | Delete run records after this long. Unset keeps them. |
| `IDEMPOTENCY_TTL_SECONDS` | `86400` | How long an `Idempotency-Key` is remembered. |
| `USER_LIMIT_WINDOW_SECONDS` | `60` | Window of the short per-user limits. |
| `USER_TURN_LIMIT` | `60` | Turns per user per window. |
| `USER_COST_LIMIT_USD` | `1.0` | Spend per user per window. |
| `USER_DAILY_TURN_LIMIT` | `500` | Turns per user per day. |
| `USER_DAILY_COST_LIMIT_USD` | `5.0` | Spend per user per day. |
| `GLOBAL_DAILY_COST_LIMIT_USD` | `50.0` | Spend across all users per day. |
| `SESSION_TITLE_CHARS` | `60` | How much of the first message becomes the title. |
| `MAX_MESSAGE_CHARS` | `32000` | Longest message accepted. |
| `REDIS_URL` | empty | Optional Redis for the turn lock and limit counters. Empty keeps them in MongoDB (`lantern_turn_locks`, `lantern_limits`), which is also correct across replicas. |
| `TURN_LOCK_TTL_SECONDS` | `120` | Lock expiry. It is renewed while a turn runs, so this only bounds recovery after a crash. |
| `HOST` | `127.0.0.1` | Bind address. Use `0.0.0.0` in a container. |
| `PORT` | `8020` | Port. |
| `LOG_LEVEL` | `INFO` | Log level. |

## Running in production

- **Set `API_KEY`** and call Lantern only from your backend.
- **Redis is optional.** Without `REDIS_URL` the turn lock and the limit counters live in MongoDB, so any number of processes or replicas share them correctly. Set `REDIS_URL` if you already run Redis and want those hot counters off the database. If Redis is configured but unreachable at startup, Lantern logs a warning and uses MongoDB instead. `/healthz` shows which backend is in use.
- **Install ripgrep** (`rg`) in the image. Deep Agents uses it for `grep` when it is available and falls back to a slower Python search otherwise.
- **Use the Dockerfile.** It installs ripgrep and the locked dependencies, listens on `0.0.0.0` and reads `PORT` from the platform. The example `agent/` folder is copied into the image; replace it, or mount your own and set `AGENT_DIR`.
- **Set `HOST=0.0.0.0`** in a container.
- **Set the spend ceilings** to numbers you are comfortable paying, and add your model to `lantern/pricing.yaml` if it is not there, because unpriced models are not counted against spend limits.

## Development and tests

```bash
uv sync
uv run pytest            # needs MongoDB on localhost:27017; uses Redis on localhost:6379 if it is running
```

- `tests/unit/` covers the stores, the turn lock, the limits, pricing, run records, model settings and the example agent folder.
- `tests/api/` runs the real app and the real Deep Agents graph against a scripted fake model, once with Redis and once with MongoDB alone. It covers user isolation, concurrent users, private scratch files, one turn per session, read-only files and path traversal, the event stream, idempotent replay and the spend limits.

No test calls a real model. Tests create their own throwaway databases and drop them afterwards.

Code map:

| File | What it does |
|---|---|
| `lantern/app.py` | HTTP routes, auth, turns and streaming |
| `lantern/agent.py` | builds the Deep Agent over the agent folder |
| `lantern/prompts/harness.md` | the rules appended to `AGENTS.md` |
| `lantern/config.py` | every setting |
| `lantern/llm.py` | model construction per provider |
| `lantern/sessions.py` | conversation index and ownership |
| `lantern/turns.py` | one turn per session (lock in Redis or MongoDB) |
| `lantern/limits.py` | per-user and global turn and spend ceilings |
| `lantern/runs.py` | run records: timings, tokens, cost, prompts |
| `lantern/pricing.py`, `pricing.yaml` | token prices |
| `lantern/idempotency.py` | `Idempotency-Key` replay |

## Known gaps

- Files are read as text. Convert PDFs, Office documents and images before adding them.
- One agent per process. Run one process per agent folder.
- `AGENTS.md` and the file list in run records are read at startup, so restart after changing `AGENTS.md`. File contents are always read fresh.
- Only the `openai` and `anthropic` provider packages are installed. Add the LangChain package for any other provider.
- There is no admin route for listing every user's sessions or runs. Query the MongoDB collections directly.
- Prompt caching relies on the provider's automatic caching. Lantern sends no explicit cache hints.

## License

MIT. See [LICENSE](LICENSE).
