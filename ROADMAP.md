# modelpass roadmap

Work proposed for modelpass, with the evidence behind it. An entry is a
proposal until it is built; measured facts and assumptions are kept apart.

## Throughput of many small calls on a subscription route (proposed 2026-10-19)

**Why.** RAGauge graded a Test Set's complete answer key through modelpass:
about 2,900 single-passage grading calls with Claude Sonnet 5.5 (the TEST 2
rules grader, a ~700-token prompt and a short structured form back). The calls
went over two subscription connections (`claude-sub`, `anthropic-work`), one
half each. This is a workload of many small, independent, stateless calls, and
on the subscription route it ran far slower than the model needs.

**Measured (2026-10-19, rag-eval `src/pipeline/complete_grading.py`):**

- **Pace:** about 8 grades a minute per connection.
- **More workers did not raise it.** Raising the caller's parallel workers
  from 4 to 8 left the pace at about 8.4 a minute. The calls did run at the
  same time (dozens of `claude` processes alive), so each call took about
  twice as long.
- **The caller was not the bottleneck.** The machine was at 35% load on 16
  cores, each grading process used under half a core, and RAGauge's
  Answer Map write took 0.16 s per grade.
- **Other work shared the cap.** Other agent sessions on the same
  subscription were running at the time, so part of the cap was theirs.
- **A bare call carries a large harness context.** One direct
  `claude -p "Reply with the single word ok." --model claude-sonnet-5-5 --output-format json`
  call (Claude Code 2.1.280; this was NOT through modelpass) reported
  25,441 cache-creation and 34,961 cache-read input tokens for a 4-token
  answer, `total_cost_usd` 0.21.
- **The CLI warns about the model id but serves it.** Claude Code 2.1.280
  prints `[claude-code:unrecognized_model] {"model":"claude-sonnet-5-5"}` on
  every call. `modelUsage` still names `claude-sonnet-5-5`
  (`canonicalModel` the same, `costBasis: "unknown"`), so the model served is
  the one asked for. The warning is the CLI's own model table lagging, not a
  substitution.

**Measured since (2026-10-20):** a modelpass subscription call is lean. One
structured relevance-filter call through `claude-sub` / `claude-haiku-5-5`,
with a 935-character prompt (~235 tokens), reported usage
`input_tokens 2, cache_write_tokens 1245, output_tokens 110`. So modelpass
adds about 1,000 tokens (the form and a minimal setup), not the ~60K a bare
`claude -p` carries. The per-call overhead is not what caps throughput here.

**Measured since (2026-11-21, rag-ingest-poc ingest on `anthropic-work`):**
the cap is process start-up, not tokens.

- **Same symptom.** Document ingest (Sonnet and Haiku, effort high) finished
  7.1 calls a minute with 4 workers and 5.8 with 8. With 8, 7.5 calls were
  in flight on average, but each took ~77 s instead of ~28 s.
- **A one-word call takes 10-15 s; the model takes ~1.4 s of it.** Timed
  through `bridge.ask` (Haiku 5.5): 17.7, 13.6, 14.3 s. The bundled
  `claude.exe --version` alone takes ~2 s (a 200 MB binary; the machine runs
  Norton).
- **Claude Code's `--debug` log of one call (2.1.318), first log line to API
  dispatch ~6.9 s:** LSP manager start-up 1.8 s with no LSP servers; then,
  right after it walks `<config dir>/plugins/cache` ("Keeping
  .../pyright-lsp"), `[event-loop-stall] blocked for 3792ms` (3720 and
  4569 ms on two other calls). A start-up fetch times out (`[Bootstrap]
  timeout of 5000ms`) because of the stall. In one call: "Lock acquisition
  took longer than expected - another Claude instance may be running".
- **The config directory is shared and large.** `anthropic-work` uses
  `~/.claude-work`, which interactive sessions also use: 3,454 files, with
  `projects/` (interactive transcripts) at 876 files and 424 MB,
  `file-history/` at 1,393 files, the plugin cache at 829 files, and 54 leaked
  `policy-limits.json.stamp.json.tmp.*` files. Every start rewrites the 165 KB
  `.claude.json` (mostly cached feature flags) under a file lock.
- **Inference, not yet shown:** the stall is start-up housekeeping over the
  config directory (plugin cache, old transcripts), so it grows with
  interactive use; and concurrent starts queue on the `.claude.json` lock as
  well as on modelpass's `_ENV_LOCK` (held across `client.connect()` in
  `adapters/anthropic.py`). Test: the same call on a connection with a fresh,
  dedicated `config_dir`.
- **What modelpass does not add:** no transcripts
  (`CLAUDE_CODE_SKIP_PROMPT_HISTORY` works; no `modelpass-run` project folders
  in the config directory).

**Proposal, added 2026-11-21** (numbered after the list below):

6. **A dedicated config directory per workload.** Document (and in `connect`)
   that bulk stateless work should use its own connection with its own
   `config_dir`, never the one interactive sessions use. The directory needs
   its own login.
7. **Spawn without the process-wide lock.** `_scrubbed_process_env` removes
   keys from `os.environ` across `connect()`, so starts are serialized. Passing
   a scrubbed environment to the child directly (if the SDK transport allows
   it) would let starts overlap. Keep the guarantee test.
8. **Say when start-up dominates.** The receipt could carry start-up time
   (spawn to first API dispatch) beside model time, so a caller sees
   "13 s start-up, 1.4 s model" instead of a slow call.

**Not yet known (measure first):**

- Whether the same ~1,000-token overhead holds on other runtimes and on
  unstructured calls, and how it splits between the form and the setup.
- Whether the cap is requests, tokens per minute, or concurrent sessions per
  account, and how it is shared with interactive Claude Code sessions on the
  same account.

**Proposal:**

1. **Measure it, before anything else.** Have `modelpass verify` (or a bench
   probe) report, per call, the input tokens sent (fresh, cache-write,
   cache-read), output tokens, wall time and the model served (from
   `modelUsage`), for a minimal stateless call on each subscription runtime.
   Record it in the receipt so callers can see the overhead they pay.
2. **A minimal-context mode for stateless calls**, if step 1 shows overhead.
   For calls that need no tools, no files and no session (graders, judges,
   classifiers), run the CLI with the least context it allows: no tools, no
   project instructions, no MCP servers, no memory, and the smallest system
   prompt the subscription terms allow. It is opt-in per request and recorded
   in the receipt, so a caller's certification can bind to it.
   - **Guard:** the payload the model sees must not change silently. A
     minimal-context call is a different route configuration, and callers that
     certify a grader on one route must be able to tell. RAGauge treats the
     access route as outside a grader's identity, so this change must be
     surfaced, never applied quietly to existing calls.
3. **Report throttling, never hide it.** When calls slow under concurrency,
   say so: queue time against model time per call, and a back-off signal the
   caller can act on (reduce workers), rather than letting latency double
   without saying why.
4. **Optional: a batch path for API-key connections.** Where the connection is
   an API key, the Message Batches API (half price, asynchronous) suits
   thousands of independent calls. A caller-visible option, not a silent
   switch.
5. **Keep the model-table warning legible.** When the CLI does not recognise a
   model id, modelpass should report "unrecognized by the CLI, served as
   requested" (from `modelUsage`) once per run. Today it is a raw line on
   every call, which reads like a failure.

**Done when:**

- A receipt shows a stateless call's real token overhead and wall time, and
  the served model.
- The minimal-context option exists, tested, with the payload difference
  stated.
- A RAGauge complete-grading run on a subscription connection reaches a pace
  set by the account's cap, with the overhead per call known rather than
  guessed.

## Keep the vendor SDKs and API libraries current (proposed 2026-11-05)

**Why.** Modelpass depends on packages it does not control, and nothing tells
anyone when they move. The desktop apps update themselves, but none of these
packages do. All three API libraries are now a major version behind, so their
caps in `pyproject.toml` block an upgrade until someone evaluates it.

**Measured (2026-11-05):**

| Package | Runtime | Declared | Installed | Latest |
| --- | --- | --- | --- | --- |
| `claude-agent-sdk` | `anthropic-sdk` | `>=0.2.159` | 0.2.178, with CLI 2.1.318 | 0.2.178 |
| `@openai/codex` (npm, on `PATH`) | `openai-sdk` | not declared | 0.151.0 | 0.166.0 |
| `openai-codex` (pip) | `openai-sdk` | no version | 0.154.0 | 0.163.0 |
| `anthropic` | `anthropic-api` | `>=0.40,<1` | 0.97.0 | 2.5.0 |
| `openai` | `openai-api`, `openai-compatible` | `>=2,<3` | 2.32.0 | 3.46.0 |
| `google-genai` | `google-api` | `>=1,<2` | 1.73.1 | 2.34.0 |

**Re-measured (2026-11-10):** `claude-agent-sdk` was upgraded to 0.2.180, whose
bundled CLI (2.1.321) carries `claude-fable-5-2`; the 0.2.178 bundle (CLI 2.1.318)
did not. Nothing else was upgraded. Two things moved since the table above:
`google-genai` is now at **3.0.0**, so its `<2` cap is two majors behind, and
`langchain-core` (declared `>=1,<2`, installed 1.3.2) was not in the table at all and
is at 1.7.7. A new Claude model reached the bundled CLI two releases after the
global Claude Code had it, which is what this entry exists to catch.

| Package | Declared | Installed | Latest (2026-11-10) |
| --- | --- | --- | --- |
| `claude-agent-sdk` | `>=0.2.159` | 0.2.180 | 0.2.180 |
| `@openai/codex` (npm) | not declared | 0.151.0 | 0.167.0 |
| `openai-codex` (pip) | no version | 0.154.0 | 0.167.0 |
| `anthropic` | `>=0.40,<1` | 0.97.0 | 2.7.0 |
| `openai` | `>=2,<3` | 2.32.0 | 3.49.0 |
| `google-genai` | `>=1,<2` | 1.73.1 | 3.0.0 |

**Declared changed (2026-11-13):** the two agent-runtime packages now carry caps, so
both "Declared" cells above are out of date. `claude-agent-sdk` is `>=0.2.159,<0.3`,
verified against 0.2.180. `openai-codex` (pip) is `>=0.154,<1`, and only 0.154.0 is
verified: the package numbers every Codex release as a 0.x minor, so that cap admits
releases nobody here has read. Nothing was upgraded and "Latest" was not re-measured.
| `langchain-core` | `>=1,<2` | 1.3.2 | 1.7.7 |

**What is known about `anthropic`, from reading the packages and Anthropic's
upgrade guide:**

- 1.x no longer accepts `temperature`, `top_p` or `top_k` as arguments, and moves
  the HTTP layer from `httpx` to `httpx2`.
- 2.x sends API version `2026-10-21`, where a request carrying any of those three
  fields returns a 400 on every model. `Sampling` on `anthropic-api` would have to
  drop them and say so, which is a change callers can see.
- Per-message effort is typed only in 2.x. 0.125.0 and 1.0.0 have neither the beta
  name nor the message type, and 1.17.0 has the beta name only.

**Not yet read:** the `openai` 3.x and `google-genai` 2.x and 3.x changes. Nothing here
says those upgrades are safe or unsafe.

**Proposed work:**

1. **Evaluate the subscription SDKs on each release that matters.** Move
   `claude-agent-sdk` and the Codex CLI forward, and confirm the receipt still names
   the binary and its version. Check for new controls, such as a `set_effort` on
   `ClaudeSDKClient`.
2. **Update the Anthropic API library first, then check the others.** `anthropic`
   2.7.0 is the one that matters most: it types per-message effort, which would make
   the Fable 5.2 and Mythos 5.2 `supported` rows `reachable`. Then work through
   `openai`, `google-genai`, `langchain-core` and the Codex packages in turn.
   Evaluate each API library across its major version. One library at a time:
   read its migration guide, list what breaks, and decide whether to raise the cap.
   Each is its own change, because each can alter what callers see.
3. **Re-read what Modelpass recorded from the old versions.** Every
   `SDK_VERSION_READ` and every dated capability note was read off a specific
   version, so each one moves with that package or is marked as older than it.
4. **Make the check repeatable.** One command or script that prints declared,
   installed and latest for every package above, so this table does not have to be
   rebuilt by hand.

**Done when:**

- Each package above has a recorded decision: upgraded, or held with the reason.
- The `pyproject.toml` caps match those decisions, and the suite passes on them.
- Live tests have been run by the owner on anything upgraded.
- Installed and latest versions can be listed with one command.

## Sessions for the API runtimes (proposed 2026-11-05)

**Why.** `new_chat`, `resume_chat` and `session.send` work on the subscription
runtimes, but an API connection such as `anthropic-api` refuses them, because the
vendor API holds no conversation between calls. Each caller then has to keep and
resend the history itself. One consumer hit this when moving its sessions
from a subscription to API credits: it works through chats, so its own
`anthropic-api` connection could not be used without a replay layer of its own.

A default session on the API runtimes would give every project that layer once.
It would also make prototyping AI chat apps quicker: the same chat code would run on
a subscription or an API key, and changing between them would mean naming a
different connection.

**Proposed work:**

1. **A default session mechanism for the API runtimes.** `new_chat` and `send` keep
   the history and replay it on each call, with the same events and terminal usage
   as a subscription session.
2. **Resume.** `resume_chat` reopens a saved session by its id, so the history has
   to be stored somewhere the caller can reach, or supplied by the caller.
3. **Prompt caching by default.** Place the breakpoints so a replayed history reads
   from the cache, with the lifetime set per connection or per block (for example a
   1-hour system prefix and a 5-minute conversation tail).
4. **Schemas.** `new_chat(schema=)` works as it does on a subscription session.
5. **History limits.** Decide what happens as a conversation nears the model's
   context limit, and leave the caller a way to choose.

**Done when:**

- A chat written for a subscription connection runs unchanged on an `anthropic-api`
  connection, including resume and a reply schema.
- A replayed conversation reads its earlier turns from the cache, and the usage
  shows it.
- Live tests have been run by the owner.

## Housekeeping: config directories, scratch folders and the run log (proposed 2026-11-21)

**Why.** Things modelpass creates, or relies on, grow without bound, and one
of them slows every subscription call (see "Throughput of many small calls",
measured 2026-11-21).

**Measured (2026-11-21, one Windows machine):**

- `~/.modelpass/runs.jsonl`: 82 MB, 89,954 lines since 2026-08-18. Metadata
  only (connection, model, tokens, status); no prompts or answers.
- About 100 empty `modelpass-run-*` scratch folders in `%TEMP%`, one per call,
  never removed.
- In the `anthropic-work` config directory (shared with interactive Claude
  Code sessions): 54 leaked `policy-limits.json.stamp.json.tmp.*` files
  (2026-11-08 to 2026-11-20), and 424 MB of interactive transcripts in
  `projects/`.
- modelpass keeps **no copy** of Claude Code transcripts. `ConversationStore`
  is an opt-in store for apps that use it; interactive sessions do not go
  through modelpass. Deleting a transcript loses it.

**Proposal:** `modelpass clean [<connection>] [--dry-run]`, printing what it
would remove and how much before removing anything.

1. **By default (safe, modelpass's own leftovers):** empty `modelpass-run-*`
   scratch folders not in use; leaked `*.tmp.*` files in the connection's
   config directory older than a day; rotate `runs.jsonl` (keep 90 days,
   archive the rest to a dated, compressed file beside it).
2. **Only when asked, dry run first:** transcripts and file history older
   than N days in a config directory (`--transcripts-older-than 60d`), archived
   to a zip unless `--delete` is given. Never on a config directory a live
   Claude Code process is using.
3. **Check Claude Code's own `cleanupPeriodDays`** before building item 2: if
   setting it in the config directory's `settings.json` does the job, document
   that instead.
4. **Remove a call's scratch folder when the call ends**, so item 1 stops
   finding any.

**Done when:** `modelpass clean --dry-run` reports the above on this machine,
a real run removes only what it reported, and the throughput measurement is
repeated after it.

## Context window: size and current use, from one call (proposed 2026-12-21)

**Why.** Two apps built on modelpass need to know how full a model's context
window is, and neither can ask. GoTo Agents keeps its own history, sends it with
`history=`, and estimates tokens as characters divided by 4. SoundBench uses
managed conversations and limits by message count. SoundBench's roadmap
("One Modelpass contract, provider-specific execution", 2 November 2026) asks
modelpass for capacity discovery and current context usage before it builds
compaction. The "History limits" item under "Sessions for the API runtimes"
above needs the same number.

The runtimes answer this question in different places and shapes, which is the
kind of difference modelpass exists to report.

**Read, not run (2026-12-21).** Nothing below was driven live.

| Runtime | Where the vendor says it | State in modelpass |
| --- | --- | --- |
| `openai-sdk` (app-server) | `modelContextWindow` on every `thread/tokenUsage/updated`, beside `last` and the thread `total` | Stored on the turn in `adapters/codex_appserver.py` and passed on inside a `vendor_event`. No typed field. |
| `anthropic-sdk` | `ClaudeSDKClient.get_context_usage()` returns `categories`, `totalTokens`, `maxTokens` (may be reduced by the autocompact buffer), `rawMaxTokens`, `percentage` and `model`. Read off `claude-agent-sdk` 0.2.190 in another project's environment. | Not called. |
| `anthropic-api` | `max_input_tokens` on the model record, read off `anthropic` 2.17.0 in another project's environment. The API also has a token-counting endpoint. | Not read. modelpass allows `anthropic` 2.x as of 0.4.0, so the field is within reach. |
| `openai-api`, `google-api`, `openai-compatible` | Not checked. | Nothing. |
| Any | `maxInputTokens` on the connection, stated by the user | Stored and listed. Nothing reads it. |

**Not yet known (measure first):**

- What `get_context_usage()` costs in time on a live session, and whether it
  can be called between turns without disturbing the session.
- Whether `claude-agent-sdk` 0.2.159, the oldest version modelpass allows, has
  the method. If not, the floor moves or the answer is `unknown` there.
- Whether `modelContextWindow` is the raw window or the usable one, and whether
  it changes within a thread.
- Whether `last` on a Codex usage update is a fair reading of what the context
  holds after that response.
- What the OpenAI and Gemini model records say about window size.

**Proposal:**

1. **One typed answer.** `bridge.context(connection)` and `session.context()`
   return a frozen `ContextReport`: the window size, the tokens in use, the
   model, and for each number its source and the time it was observed. Sources
   are `vendor` (the runtime or the model record said it), `connection`
   (`maxInputTokens`) and `unknown`. A category breakdown is included where a
   vendor gives one, in the vendor's own category names.
2. **Unknown stays unknown.** No table of model names to sizes, for the reason
   `maxInputTokens` already gives. A number a vendor did not report is `None`,
   never 0 and never a guess. Where the vendor and the connection disagree, the
   report carries both and says which is which.
3. **Occupancy is not usage.** The tokens in use are what the context holds
   now. They are never derived from a run's cumulative `TokenUsage`: a cached
   prefix read six times is six usage entries and one copy in the window. The
   two are separate types.
4. **Free where the runtime already says.** On `openai-sdk` the report is filled
   from the usage updates a turn already receives, so reading it costs nothing.
   On `anthropic-sdk` it is a separate request to the runtime, made only when
   the caller asks, and the report says so.
5. **Stateless calls report size only.** A `chat(history=...)` call has no
   retained context to measure. The report gives the window size where known
   and leaves use as `unknown`. Counting a payload before sending it (the
   Anthropic token-counting endpoint) is a possible later step, with its own
   entry.
6. **Capability cells.** `context_window_size` and `context_usage` per runtime,
   moved only with a test and a dated note, as every other cell.

**Not in this entry:** compaction (automatic or on request), trimming or
summarizing history, and any budget across the parts of a prompt. Compaction is
the next entry once this one reports real numbers. Budgets and what to keep are
the app's decision and stay in the apps.

**Done when:**

- `session.context()` on `openai-sdk` and `anthropic-sdk` returns a window size
  and tokens in use, each with its source, and the owner has run the live tests.
- `bridge.context()` on an `anthropic-api` connection returns the window size
  from the model record, or `unknown` with the reason.
- A connection with `maxInputTokens` and no vendor figure reports that number
  with source `connection`.
- The cost of the `anthropic-sdk` request is measured and written here.
- GoTo Agents or SoundBench shows the figure from this call in place of an
  estimate.
