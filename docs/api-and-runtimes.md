# The API by contract, and the runtimes behind it

> Written 2026-08-31 against the source in this repository. Every capability claim
> below traces to the capability registry (`src/modelpass/capabilities.py`), a
> docstring, or a dated live finding — and where nobody has checked something, it
> says so. `unverified` means *nobody checked*. It is not a soft yes, and
> `supports()` treats it as unusable.
>
> The runtime facts here are dated because they go stale. Vendors ship; the
> measured numbers came off codex 0.151.0-alpha.7.1 and claude-agent-sdk 0.2.139
> on one Windows machine. Re-verify before you build on them.

Audience: a developer adopting modelpass. For what modelpass *is* and how to install
it, read [../README.md](../README.md) first. This document is the contract: what
each entry point promises, what it refuses, and what the two implemented runtimes
actually do with what you hand them.

---

## 1. The API by contract

Everything starts at a `Bridge`, which owns a connection store, a capability
registry and the adapters:

```python
import modelpass

bridge = modelpass.Bridge()          # reads ~/.modelpass/connections.toml
```

A connection binds a runtime, an auth mode and a credential together, and is
named. There is no per-call "use an API key this time": switching billing means
naming a different connection (D3).

### Authentication does not select a transport (2026-11-01)

A subscription OAuth login token is not an API key. `anthropic-sdk` uses the
Claude Agent SDK/Claude Code binary and its existing login/refresh; `openai-sdk`
uses the selected Codex process transport and its login. Modelpass keeps the
connection's identity/credential pointer and verifies billing, not a portable copy
of a subscription token for direct API calls. API runtimes resolve their configured
credential and call vendor HTTP clients directly. There is no silent substitution
between these routes. Background runtime startup is separate from interactive login.

Noninteractive Claude/Codex children and identity probes use `CREATE_NO_WINDOW` on
Windows. Claude's AnyIO child creation goes through a modelpass-owned asyncio loop
that applies the flag locally; no global subprocess or event-loop policy is patched.
Interactive login remains explicitly interactive. API clients need no such CLI child.
Retain the Bridge to keep successful version/account probes cached. Stream deltas to
the application's UI as received; returning one final JSON response is buffering,
even if the library exposes a stream. See the managed modes below for the difference
between replaying a transcript and retaining a vendor conversation.

### 1.1 The stream contract, stated once

Both doors — `Bridge.chat()` and `Session.send()` — return an
`Iterator[AgentEvent]` under the same contract:

* **Exactly one `ReceiptEvent` first**, per connection that runs. The rule is
  that a receipt always precedes any event produced by the connection it
  describes.
* **Exactly one `TerminalEvent` last** on a stream that completes, stamped by the
  bridge with the connection name and the auth mode that actually paid (D3).
  Adapters cannot forge that stamp.
* **A guard stop, a spent quota and a vendor failure are terminal *statuses*, not
  exceptions.** A rejected model, an API error, a runtime that would not start:
  the stream ends with one terminal carrying `status=error`, a reason, and the
  usage spent up to that point. The exception is `raise_on_stop=True`, which
  turns guard stops and quota exhaustion back into raises.
* **Configuration and preflight problems raise before any event exists.** A
  caller holding an iterator has already passed the auth check, and the receipt
  event is that guarantee's evidence.
* **Closing the iterator cancels the run**, best-effort, with a floor of
  terminating the runtime process (D10). **That run, and no other**: a run that
  ends on its own terminal is not cancelled at all, and a cancel never goes
  through the adapter, which every concurrent call on the runtime shares (see
  §1.5b, "Cancellation is per run").
* `schema=` adds exactly one `StructuredOutputEvent` immediately before the
  terminal. `tools=` / `mcp_servers=` add `ToolCallEvent` / `ToolResultEvent`,
  which are **observations** — the runtime executed them; you never answer one.
* Every run reaching a terminal appends one line to `~/.modelpass/runs.jsonl`
  (best-effort, opt-out via `[settings] runLog`). **So does a run the caller
  abandons** (2026-11-13): closing the iterator, `aclose()`, or cancelling the
  task that drives it writes one `cancelled` line with the usage seen so far.
  A terminal already decided and not yet read is written as itself, and a bound
  that had fired as `timed_out`. Nothing is written for a call closed at its
  receipt, since no run started, or for a call that ended by raising. A session
  turn follows the same rule. Until that date an abandoned run left no line.
* A connection with an `onQuotaExhausted.failover` may finish on a *second*
  connection. That is the only case where one `chat()` call touches two, it
  happens only because somebody wrote the second one down, and it is announced by
  a `failover` event followed by the second connection's own receipt.

The full statement lives in `src/modelpass/bridge.py`'s module docstring and the
adapter-side rules in `src/modelpass/adapters/base.py`.

### 1.2 `chat()` — the stateless door

```python
def chat(
    *,
    connection: Connection | str,
    message: str,
    system_prompt: str | None = None,
    history: Iterable[Message | Mapping[str, Any]] | None = None,
    model: str | None = None,
    expect_auth_mode: AuthMode | str | None = None,
    guards: Guards | None = None,
    stop_at_tokens: int | None = None,
    warn_at_tokens: int | None = None,
    allow_failover: bool | None = None,
    raise_on_stop: bool = False,
    options: Mapping[str, Any] | None = None,
    sampling: Sampling | Mapping[str, Any] | None = None,
    tools: Iterable[ToolDef | Mapping[str, Any]] | None = None,
    mcp_servers: Mapping[str, Mapping[str, Any]] | None = None,
    schema: Mapping[str, Any] | None = None,
    schema_name: str | None = None,
) -> Iterator[AgentEvent]
```

**You pass everything in.** The call keeps nothing between invocations. The three
content arguments are assembled in exactly one order — instructions, what was
already said, then the turn being taken now:

```python
turns = []
if system_prompt is not None:
    turns.append({"role": "system", "content": system_prompt})
turns.extend(history or ())
turns.append({"role": "user", "content": message})
```

That assembly is done in the bridge rather than asked of the caller, which is
what makes the shape honest: `history` is visibly yours to hold, and it is
re-sent against your allowance on every call.

What each argument promises:

| Argument | Contract |
| --- | --- |
| `message` | The new user turn. Required. A string, or a sequence of content blocks: `TextBlock`, and on `anthropic-api`, `openai-api` and `google-api` `DocumentBlock` (a file; §2.0a, §2.0b, §2.0d, §2.2), which on `anthropic-sdk` may be an image, a PDF or plain text and on `openai-sdk` an image only (§2.2). A document on any other runtime is refused with `CapabilityNotSupported` before preflight, never flattened or dropped. On `openai-sdk` (default app-server transport) also `AudioBlock` (an audio file, §2.2, 2026-12-14); audio anywhere else is refused the same way. |
| `history` | `Message` objects or `{"role": ..., "content": ...}` dicts, in the order given, ahead of `message`. Omitting it is the single-shot case. A document may appear in a user turn only; in an assistant turn it is a `ValueError`. |
| `system_prompt` | The front of the cached prefix. **Keep it here rather than concatenating it into `message`** — that is the difference between every call after the first reading from cache and every call paying full price. Absent means the runtime's *minimal* prompt, which is a decision (D22): modelpass writes no prompt of its own. |
| `model` | The model to ask for. The receipt names what was resolved. |
| `expect_auth_mode` | An **assertion, not an override**. Refuses to run if the connection is not what the caller thought. |
| `guards` | Overrides the connection's thresholds for this call only; never written back to config. A failover target named here is validated *before* anything runs. |
| `stop_at_tokens` / `warn_at_tokens` | Shorthand for "the connection's guards, but a tighter ceiling here". They start from the connection's own guards, so lowering a ceiling never quietly disarms a configured failover. `0` means no guard. **Refused alongside `guards=`** — two ways of saying the same thing, one of which would have to silently lose. **Omitting them is not the same as having none**: a call that mentions no guard is bounded by whatever the *connection* configures, and each guard is its own switch, so `stop_at_tokens=0` leaves a configured warning armed. Pass both zeros to run one call unguarded. modelpass ships no default thresholds at all, so a connection that configures none has none — see [guards.md](guards.md) for the full table. |
| `allow_failover=False` | Declines a configured quota failover for this call only. Same refusal rule against `guards=`. `True` states the default out loud; it does not *enable* a failover nobody configured. |
| `raise_on_stop` | Turns guard stop / quota exhaustion back into raises. |
| `options` | Per-call launch levers, e.g. `{"transport": "app-server"}`, `{"max_turns": N}`. Unknown keys are noted on the receipt rather than silently dropped. Which vendor program runs is not one of them: `{"codex_bin": ...}` and `{"cli_path": ...}` are refused (2026-11-30); see §3 "Which program runs". |
| `tools` / `mcp_servers` | Hand the runtime a tool loop inside this one call (D12). The call stays stateless — one ephemeral runtime session — but the runtime may take several internal turns, observed as `tool_call` / `tool_result`. |
| `schema` / `schema_name` | Binds the final answer to a JSON Schema using each runtime's **native** mechanism (D13). `schema_name` defaults to the schema's `title` and matters on `anthropic-sdk`, where the mechanism is a tool call a caller's prompt may refer to by name. |

**What it refuses**, all of it before the preflight and therefore before any
spend — asking a runtime for something it cannot do must not cost a token to find
out:

* A disabled connection → `ConnectionDisabled`. (`preflight()` deliberately does
  *not* check this: what is switched off is spending, not looking.)
* A capability the registry does not report as `supported` → `CapabilityNotSupported`,
  including for an `unverified` cell.
* `schema=` together with `tools=` or `mcp_servers=` → `InvalidSchema`. Deliberate
  (D13): the mechanics conflict on `openai-sdk` (`--output-schema` reported
  silently ignored while MCP servers are active, openai/codex#15451) and the
  interaction is unverified on `anthropic-sdk`. A combination that silently
  worked on one runtime and silently did not on the other is worse than one that
  refuses on both.
* `schema_name=` without `schema=` → `InvalidSchema`. On its own it does nothing.
* `expect_auth_mode` not matching → `AuthModeMismatch`.

```python
for event in bridge.chat(
    connection="claude-sub",
    system_prompt=RUBRIC,                     # stable across the loop
    message=f"Score this: {item}",
):
    if isinstance(event, modelpass.TextDeltaEvent):
        print(event.text, end="")
    elif isinstance(event, modelpass.TerminalEvent):
        print(event.status, event.usage.total_tokens)
```

### 1.3 The three session constructors

The other door is stateful, and the distinction is *who is holding the
conversation* (D21). With a session the **runtime** owns the history and the
prefix cache is native.

Construction runs the preflight and every capability assertion and hands back a
local object with a receipt already available. **Nothing is spent and no session
exists yet**: neither runtime has a create-session call, so the session comes
into existence when the first `send()` *completes* — which is also when
`Session.id` stops being `None`.

`codex app-server` is the one place that timing is a *choice* rather than a
constraint: `thread/start` answers with a thread id before the first turn runs.
The id is still withheld until a turn completes, because the rule is about
handing out an id a resume would reject and nobody has yet driven a
`thread/resume` of a thread whose first turn never finished. One experiment
settles it; until then the conservative timing holds on both transports.

`ChatSession` and `WorkerSession` share one implementation and differ in three
class attributes. The difference is **policy**, not behaviour:

| | `new_chat()` → `ChatSession` | `new_worker()` → `WorkerSession` |
| --- | --- | --- |
| The runtime's own agent persona | **replaced** by your `system_prompt` | **kept**; your `system_prompt` is appended to it |
| The runtime's native toolbelt | **off** | **on** |
| `project_folder` | optional — defaults to a fresh modelpass-owned scratch directory | **required** |
| Gated on `system_prompt_replace` | yes, when a `system_prompt` is passed — and on `openai-sdk` that gate depends on the transport: it opens by default and is refused on `options={"transport": "exec"}` (§3.5) | no — append is the semantics you wanted |
| What it is for | a scorer, a classifier, a rewriter, an assistant: work where the runtime's built-in identity is something to remove | work where the runtime's own agent, pointed at a real folder, is the point |

The scratch-directory default is not tidiness. With `persist=True` as the
default, inheriting the caller's cwd would write agent transcripts into the
consumer's own `~/.claude/projects/<their-cwd>/`, where their `claude --continue`
would find them (D15). It matters on `openai-sdk` too, where every `AGENTS.md` on
the cwd's ancestor chain joins the prompt — a scratch directory has no ancestors
carrying somebody's repo instructions.

`persist=False` is not merely a storage flag. On `anthropic-sdk` a live client
still carries the conversation across turns, so multi-turn survives; on
`openai-sdk` continuation needs the rollout file on disk and there would be no
multi-turn at all. Hence the `ephemeral_multi_turn` gate: `new_chat(persist=False)`
**raises at construction** on Codex rather than degrading into a series of
one-shots wearing a session's name.

Guards on a session are the **session's** envelope, not the turn's: `stop_at_tokens`
bounds everything this session will ever spend (D18). One tracker for the whole
session — a per-turn tracker on a fifty-turn worker never fires while the
allowance drains. Each turn's reported total is added to the turns before it.
(Until 2026-11-13 the tracker kept the largest turn instead, so three turns of
1,000 tokens never reached `stop_at_tokens=1500`.)

```python
with bridge.new_chat(
    connection="claude-sub",
    system_prompt=RUBRIC,
    stop_at_tokens=200_000,        # the whole session's ceiling
) as session:
    for item in items:
        for event in session.send(f"Score this: {item}"):
            ...
    print(session.id, session.usage.total_tokens)
```

#### `resume_chat()`

Picks a persisted session back up by id. `SessionNotFound` is an **ordinary
outcome, not a broken caller**: Claude Code's `cleanupPeriodDays` sweep deletes
old transcripts, and a Codex thread whose first turn never completed leaves an id
that resume rejects. A stored id is a hint.

* **There is deliberately no `tools=`.** Tools were fixed at creation, they are
  the very front of a prefix that has been warm ever since, and modelpass cannot
  check a re-declared value against what the session actually holds — so
  accepting one would mean either silently ignoring it or silently changing the
  prefix.
* **`system_prompt` splits by runtime**, gated on `resume_carries_system_prompt`,
  because the two store it in different places:
  * **`anthropic-sdk`: required.** The prompt is a *launch option*, not part of
    the transcript, so resuming without one launches under the minimal
    tool-calling prompt and sends a prefix the original never warmed — wrong
    answers and a cold cache, silently. `""` is how you say the session
    genuinely had none.
  * **`openai-sdk`: refused.** The prompt was serialized into the first turn and
    lives in the rollout, so resuming replays it. Passing one would inject a
    *second* persona mid-conversation rather than restore the first.
* `project_folder` matters on `anthropic-sdk`, where the folder **is** the
  storage key. Pass the one the session reported (`Session.project_folder`).
* `persist=False` alongside a `session_id` is refused out loud: an ephemeral
  session was never written down, so there is nothing to resume.

#### `list_sessions()`

```python
def list_sessions(*, connection, project_folder=None, options=None) -> list[SessionInfo]
```

Capability-gated on `sessions_list` and **token-free**. The gate asks the adapter
before the table, so on `openai-sdk` the answer depends on the transport this
call selects — and since the 2026-08-31 default flip the answer by default is
yes: `thread/list` on `codex app-server`. `options={"transport": "exec"}` opts
out into a transport with no scriptable listing at all, and is refused there
rather than answered empty. The refusal names the default it opted out of.

On `openai-sdk` the store is **flat**: the listing is account-wide, ignores
`project_folder`, and each row reports the working directory its own thread ran
in. `title` comes from the thread's own name and is `None` where it has none —
the first prompt is `preview`, and a listing whose titles were the opening words
of a message would be a different thing wearing the field's name, so it rides in
`vendor`. `message_count` is `None` because the listing does not count turns.

`project_folder` scopes the listing where the runtime scopes by it. On
`anthropic-sdk` that is not optional in practice — a session opened with
modelpass's default scratch folder will not appear in a listing of anywhere else.
Omitting it lists the **process working directory**, which is the only default
that is a fact rather than a guess. `persist=False` sessions never appear, on any
runtime.

`SessionInfo` is normalized to the **intersection** of what the runtimes agree
on: `id` is the only field guaranteed present, everything else
(`project_folder`, `created_at`, `updated_at`, `title`, `message_count`) is
`None` when the runtime did not say, and vendor-specific extras live in
`vendor`. `None` means *not reported*, never *empty*. Timestamps are ISO 8601
strings, not `datetime` (D11).

#### The session policy: which runtimes have sessions at all (ticket 1.8, R11)

A session rests on the **runtime** holding the conversation (D14). Where it holds
none, all four session doors are shut — `new_chat()`, `new_worker()`,
`resume_chat()`, `list_sessions()` — with one
`CapabilityNotSupported` that names the runtime and names the alternative:

```
runtime 'anthropic-api' capability 'sessions_resume' is unsupported:
bridge.new_chat() needs the runtime itself to hold the conversation (D14), and
'anthropic-api' holds none: every request carries its whole history. Use
bridge.chat(history=[...]), the stateless alternative, or bridge.ask(...) when
one blocking answer is what you want
```

Four facts about that refusal:

* **It is read off the table, not hard-coded per runtime.** The rule is *every*
  cell in `sessions_resume` / `sessions_fork` / `sessions_list` reading
  `unsupported`, which is what an HTTP request/response API looks like from
  here. A runtime that can resume, fork *or* list has somewhere to hold a
  session, and the per-argument gates take it from there. Today that catches the
  four API runtimes and nothing else.
* **It is raised at the bridge, before an adapter is loaded.** No vendor package
  is imported, no launch plan is built, no credential is resolved, nothing is
  spent. `anthropic-api`'s own three refusals are still there and still say the
  same thing, but nothing routed through the bridge reaches them.
* **It comes before the `enabled` check.** Re-enabling the connection would not
  change the answer, and pointing a reader at a flag that cannot help them is
  worse than saying nothing.
* **It is `CapabilityNotSupported`, not a new class.** That is the error whose
  whole job is *a fact about the runtime, not a mistake in the call*, and it
  already carries `.runtime`, `.capability` and `.support` for a caller that
  wants to branch rather than read English.

`new_worker()` carries a second refusal of the same class, on the `tools` cell,
and it is there because of a trap rather than a limitation.
`SessionRequest.native_tools` and `.appends_system_prompt` are both derived from
`kind is SessionKind.WORKER` and nothing else — neither asks whether the runtime
*has* a toolbelt or a persona. On a runtime with neither, `new_worker()` would
have constructed happily and handed back a chat wearing a worker's name, which is
the one outcome having two session classes exists to prevent. A `tools` cell that
is not `supported` refuses, and `unverified` refuses too: "nobody has checked
whether this runtime has a toolbelt" is not a basis for arming one.

### 1.4 `Session.send()`, and the absence that is the contract

```python
def send(self, message: str) -> Iterator[AgentEvent]
```

**There is no `tools=` and no `system_prompt=` here, and that absence is the
caching contract** (D17). Both are fixed at construction because they sit at the
front of the cached prefix — `tools` → `system` → `messages`, matched exactly —
so changing either between turns recomputes everything after it, on every
runtime, every time. On `openai-sdk` prefix stability is the *only* cache lever
there is. Making that unexpressible beats documenting it as discouraged.

Keeping `system_prompt` a construction argument, rather than letting callers
concatenate instructions into each message, is what makes the prefix stable
across a loop.

Per turn, the stream contract of §1.1 applies in full: one receipt first (repeated
every turn, because each `send` is its own stream), one terminal last carrying
**this turn's** usage. A terminal ends the *turn*, not the session — the next
`send` continues against the same warm prefix. Two things end the session: a
guard stop (the ceiling was for the whole session) and `close()`.

Refusals: a non-`str` message → `TypeError`; an empty one → `ValueError`; sending
on a closed session → `SessionClosed`; sending after a guard stop → `GuardStop`,
**raised rather than answered with a terminal**, because nothing ran and a
terminal for a turn that never happened would put a line in the ledger for work
nobody did.

Abandoning the returned iterator closes it (the transport-level cancel of D10).
The session stays open; whether the runtime's own history records a partial turn
is the runtime's business and modelpass does not pretend to know.

### 1.5 `get_history()`, `close()`, `help()`

**`get_history() -> list[Message]` is read-only introspection.** It cannot be fed
back as input on either runtime, which is the fact D14 is built on: history is
not something a caller passes to a session, it is something the runtime holds and
modelpass can *read*. A runtime with no way to read it **answers with an empty list
rather than a transcript modelpass reassembled from the events it happened to
see** — two histories that drift, only one of which is what the model is being
sent, is worse than one honest absence. Raises `SessionClosed` on a closed
session. See §3.4 for which runtime returns what.

**`close()`** releases modelpass's hold and is idempotent. It does **not** delete a
persisted session — that stays resumable by `id`. The one exception: a
`persist=False` session's scratch working directory is removed here, because
"nothing on disk" is the promise that flag makes.

**`help() -> str`** prints what this object can and cannot do **on this
connection**, in prose: the shape it was constructed with, the capability cells
its behaviour turns on with the registry's own dated notes, and the preflight
receipt. It is class-aware, and that is why it is a method rather than a module
function — a `ChatSession` on a runtime that cannot replace a system prompt leads
with exactly that, and a `WorkerSession` on the same connection does not mention
it at all, because there the runtime's persona is what you wanted.

Read-only properties worth knowing: `id`, `connection`, `runtime`, `receipt`
(available from construction), `project_folder`, `persists`, `system_prompt`,
`tools`, `usage` (the session's running total — the same number the guard is
comparing against), `closed`.

### 1.5a `ask()` — the collected door (R11)

```python
def ask(connection, message, *, system_prompt=None, history=None, model=None,
        expect_auth_mode=None, guards=None, stop_at_tokens=None, warn_at_tokens=None,
        allow_failover=None, options=None, sampling=None, tools=None,
        mcp_servers=None, schema=None, schema_name=None) -> Answer
```

`chat()`, drained. Same arguments, same gates, same receipt, same run-log line —
this *is* `chat()`, with the loop written once in the library instead of once at
every call site. Reach for `chat()` when you want to render an answer as it
arrives, show a tool call the moment it happens, or stop a run partway through;
reach for `ask()` when what you want is the answer.

`Answer` is frozen and carries `text`, `structured`, `usage`, `receipt`,
`status`, `reason`, `tool_calls`, `events`, `sampling_applied` and
`sampling_notes`:

| Field | What it is |
| --- | --- |
| `text` | every `text_delta` concatenated, in order — the same string `ChatSubpass.invoke` puts on its message, and a test runs both over one script so the two cannot drift |
| `structured` | the parsed schema-bound answer; `None` **only** when no `schema=` was given |
| `usage` | the final cumulative `TokenUsage`, never a sum of the deltas |
| `receipt` | the receipt of the connection that *finished* (a failover run touched two; both receipt events are in `events`) |
| `status` / `reason` | always `ok` by the time you hold one, because every other terminal raises |
| `tool_calls` | the `tool_call` / `tool_result` observations in stream order |
| `events` | everything, in order, for thinking, vendor passthrough and guard warnings |
| `sampling_applied` / `sampling_notes` | ticket 1.7's honesty report, lifted off the receipt |

**A terminal that is not `ok` raises**: `GuardStop`, `QuotaExhausted`,
`VendorRunFailed` — the same three a `chat(raise_on_stop=True)` caller already
handles. That is not a second error policy. A streaming caller who sees
`status=error` has already rendered the half answer above it and knows what they
have; a caller holding one returned object does not, and an `Answer` with the
first two sentences of a refusal in `text` would be indexed, scored and written
to a database as though the run had finished. There is consequently **no
`raise_on_stop=` keyword here** — it would be one whose `False` this method
cannot honour. The one status that cannot reach `ask()` is `cancelled`:
cancellation is what closing the iterator means (D10), and nothing closes this
one early.

With `schema=`, `structured` is never `None` on an `ok` run. A run that produced
nothing parseable ends `status=error` and has already raised by then; the
remaining case — an adapter that ended `ok` and emitted no `structured_output`
event — is a broken D13 contract and is raised as `AdapterFailed` rather than
handed over as an empty result that looks exactly like a real one. `schema=` with
`tools=` is still refused (D13), because that refusal lives in `chat()` and
`ask()` delegates rather than re-implementing.

`connection` and `message` may be positional here, where every `chat()` argument
is keyword-only. The asymmetry is the whole ergonomic: a one-shot call site reads
as one line, and those are the two arguments nobody mistakes for each other.

### 1.5b Timeouts, retryability, and the threading contract (R6, R7, ticket 1.12)

Three contracts that arrived together on 2026-09-13, because three of the four
consumer reviews asked for the same missing sentence in three different ways.

**The bound.** `chat()`, `ask()` and `Session.send()` take
`timeout=Timeout(total=..., first_token=...)`, or a bare number meaning `total`.

| field | bounds |
| --- | --- |
| `total` | the whole run's wall clock, failover legs included — one call, one clock. A second leg does not start once it has fired (`docs/guards.md`) |
| `first_token` | the wait for the first event that is **not** the receipt |

Mechanically it is a timer thread that cancels **the run** and nothing else --
through the stream's own `cancel()` where the adapter returns one, and the
adapter's `cancel()` only for an adapter that predates run-scoped cancellation. That shape is taken from the two consumers who had already built it
(a retrieval service and a desktop agent app, each with a threading watchdog
around a bounded call), including the part they learned the hard way: **the watchdog must not close the iterator**,
because a generator closed from one thread while another is executing it raises
`ValueError`. The watchdog cancels the run; the consuming thread, unblocked,
does the closing. A clock checked *between* events would never fire on the case
that matters, which is a runtime that came up and then said nothing — the hang
a batch scraping tool works around today with `multiprocessing` and
`join(timeout)`.

On expiry the stream ends with one terminal event, `status = timed_out`, carrying
the usage accumulated up to that point. `TIMED_OUT` is a new `TerminalStatus`
member rather than a `CANCELLED` with a reason, because a retry loop wants the
first and must never touch the second: a run the caller stopped is not a run to
try again. The addition was checked against every consumer that reads this
vocabulary first — none of them exhausts the enum, and the one app that keeps
status tuples at all keeps them as documentation, never as validation.

`ask()` and `chat(raise_on_stop=True)` raise `RunTimedOut`, which carries
`connection`, `which` (`"total"` or `"first_token"`), `seconds` and `usage`. The
LangChain leaf raises `SubpassTimeoutError`, a `SubpassRunError` subclass, so the
two consumers matching these classes **by name across the MRO** keep working.

A connection may carry `timeoutSeconds` as a default. A call that names its own
bound replaces that default rather than being clamped by it. `Session.send()`
and `asend()` take the same default (2026-11-13): a turn's own `timeout=`, else
the connection's `timeoutSeconds`, else none. Before that date a session turn
ignored the connection's value.

**The cancel has to reach a run that is blocked** (2026-11-13). A timer that
cancels a run bounds nothing if the cancel only sets a flag. Two places it did:

* **The four API runtimes** read the flag at the top of each tool round, so a
  request that never answered waited for the vendor SDK's own read timeout (600
  seconds on `anthropic` and `openai`). A sync run on a client the adapter built
  now shuts that client's sockets down and closes it. An async run waits on the
  vendor as a child task and cancels that task; the caller's own task is left
  alone. The flag is also read on every stream event and after each tool call is
  announced, so no handler starts after a cancel. A client from an injected
  `client_factory` may be shared and is never closed; such a run is cancelled at
  its next event. No timeout is passed to the SDK clients. Driven on Windows
  against the real clients and a silent loopback server
  (`tests/test_api_cancel_interrupts.py`). Not run on Linux or macOS with the
  real SDKs.
* **`openai-sdk`** killed the process it held, which on Windows is the
  `codex.cmd` shim. See §3.2, "Process lifetime".

**Cancellation is per run** (2026-09-24). A bridge keeps one adapter per runtime,
and one `Bridge` may be shared across threads, so one adapter carries every
concurrent call on its runtime. Every cancel the bridge makes -- a closed
iterator, `aclose()`, a guard stop, a vendor failure, an expired bound -- is
aimed at one run through the stream that run returned (`RunStream.cancel()`,
`AsyncRun.cancel()` in `modelpass.adapters.base`), and each built-in adapter
keeps that run's cancel flag, client and process on the run rather than on
itself. A run that ended on its own terminal is closed and not cancelled: there
is nothing left to stop. A session turn is cancelled through its own handle.
`Adapter.cancel()` remains for a caller holding the adapter, and on the built-in
adapters it cancels every run that adapter has in flight.

Until then, each adapter held one run's state and the bridge cancelled the
adapter after every run that ended, so under concurrency a finished run cancelled
whichever run had started last: `anthropic-sdk` interrupted that run's client,
`openai-sdk` flagged (and could kill) its process, and the four API runtimes set
a flag every other run read at its next tool-round boundary. A RAG evaluation
harness lost 95 of 200 subscription judge calls to `cancelled by caller` at
4-way concurrency. `tests/test_concurrent_runs.py` holds it, on every runtime,
with no network.

**The verdict.** Every terminal event and every error carries
`retryable: Retryable` (`YES` / `NO` / `UNKNOWN`) plus `retry_after` where the
vendor named a wait. **modelpass never retries** — there is no loop here, because
the library does not know what a second run costs against your allowance and you
do. Nor does the layer under it: the vendor SDK clients are built with
`max_retries=0` (one attempt, stated explicitly, on `google-api`), where until
2026-11-13 `anthropic` and `openai` kept their default of two silent retries.
The classification lives in `modelpass/retry.py`, one table with a family per
adapter kind and a dated note per row, and it reads **typed fields only**: HTTP
status codes, exception class names, terminal statuses, the connection's declared
policy. Never message text. The rule is a scar: `"500"` once matched inside
`"stopAtTokens threshold 500000 reached"` and retried a deterministic guard stop
four times against a live allowance.

Four rows are worth calling out because they depart from HTTP intuition:

* **A 429 is `YES` only when it names a wait.** Every built-in API adapter types
  a 429 as a `quota_exhausted` terminal. With a `retry-after` that terminal reads
  `YES` and carries the wait, and it does not trigger a configured failover
  (2026-11-13; `retry.rate_limit_named_a_wait`). With no wait it reads **`NO`**,
  the spent-allowance row, and a configured failover runs: a rate limit that
  named no wait may be a spent allowance wearing a rate limit's number. This
  paragraph used to say `UNKNOWN` for the no-wait case. That is the answer only
  where no such terminal exists: an exception carrying status 429 with no
  terminal attached, or a 429 on an `error` terminal, which no built-in adapter
  emits.
* **A bare `TimeoutError` is `UNKNOWN`, not `YES`** (2026-11-13). The builtin
  says a wait ran out and not which one or how far the run got;
  `asyncio.wait_for` around a whole call raises it. The timeouts that name
  themselves are still `YES`: the SDK's `APITimeoutError`, a 408 or 504, a
  `first_token` expiry on a stateless run.
* **A `CancelledError` is `NO`** (2026-11-13), like the `cancelled` terminal. It
  was missing from the table and read `UNKNOWN`.
* **A closed agent transport is `UNKNOWN`, not `YES`.** On a metered endpoint a
  connection reset is transient; on a subscription runtime the child process may
  already have spent allowance nobody can account for.

**The stance.** A connection may declare `retry = "never"`, which forces every
verdict on it to `NO` with a note saying the policy is why, and which the receipt
discloses before the run. A RAG evaluation harness asked for exactly this —
*"timeout 30s, 2
retries, and no retries on **this** connection"* — and the per-connection half was
the part it could not express anywhere.

**The threads.** One `Bridge` is safe to share across threads for `chat`, `ask`,
`preflight` and `validate`; each call owns its request, tracker and stream. The
store and the run log are guarded by their own locks. A `Session` takes one caller
at a time and raises `SessionBusy` on contention rather than interleaving or
deadlocking; the lock is taken on the first `next()` of a turn, so an iterator
that is built and never drained holds nothing. That same evaluation harness
carries a source comment asking for this paragraph, and it runs a client per
worker for want of it.

---

### 1.5c The async face: `achat`, `aask`, `asend` (R1, R2, ticket 1.13)

Added 2026-09-13. Three doors, and the sentence that matters about all of them is
that they are the *same* calls:

```python
async for event in bridge.achat(connection="claude-api", message="..."):
    ...

answer = await bridge.aask("claude-api", "Score this: ...", schema=SCHEMA)

async for event in session.asend("and then?"):
    ...
```

Every argument, gate, event, receipt, guard, run-log line and typed error is the
sync twin's, because there is one implementation of each underneath:

| shared | where it lives |
| --- | --- |
| the pre-run pipeline — resolve, gates, schema, guards, failover target, request, preflight | `Bridge._prepare()`, one frozen `_Prepared` |
| what a run's events *mean* — usage, cumulative, guard events, the D3 stamp, the retry verdict, the allowance, `VendorRunFailed`, the timeout arms, the ledger line, the failover decision | `modelpass/_fold.py` |

What is *not* shared is the pump: about forty lines each that know how to drive an
iterator and nothing else. That split is the decision, and it is written down as a
design amendment: async is a second face over one fold, not a second core.

**The sync face is untouched.** `chat`, `ask` and `send` are not wrappers over the
async ones. R1 rejects an async core with a sync wrapper by name — it breaks every
sync consumer calling from inside a running loop — and the same reasoning is applied
one layer down, at the adapter: the four API adapters' `run()` is not re-implemented
over their `arun()`.

**Where the two faces legitimately differ.**

* **Cancellation is `aclose()`**, where the sync contract is closing the iterator
  (D10). It cancels that run -- never the shared adapter -- and joins the worker
  thread where one was used, with a bounded wait — bounded because a runtime that ignores its cancel
  must not be able to hang the loop that asked. Abandoning an async iterator without
  closing it is best effort: the run is cancelled when the object is collected, at a
  moment nobody controls. `tests/test_async_cancel.py` is where all of that is
  pinned.
* **Refusals arrive in two places.** Everything a caller got wrong — a disabled
  connection, an ungated capability, `schema=` beside `tools=`, a failed auth-mode
  assertion, a misconfigured failover — is raised **by the `achat(...)` call
  itself**, before you iterate. What the *preflight* discovers is raised on the
  **first step**, because the preflight is the one step that is handed to a thread:
  it is a subprocess on the agent runtimes, and blocking the loop on it is the bug
  this face exists to end (a batch scraping tool's report, §6.A). On the four
  API runtimes it is a
  credential lookup and a URL check, so it runs inline.
* **A timed-out call still ends cleanly.** The 1.12 timer thread is unchanged and
  cancels the run from off-loop; the teardown then joins the worker without
  blocking the loop doing the joining.

**`Adapter.arun(request)`** is concrete on the base class. The default drives
`run()` on one worker thread through a bounded queue, so every adapter has an async
face whether or not it knows what a loop is — the two agent runtimes get theirs that
way. The four API adapters override it natively with the vendor's own async client
(`anthropic.AsyncAnthropic`, `openai.AsyncOpenAI` for both OpenAI-shaped runtimes,
`google.genai` `Client(...).aio`), reached through an `async_client_factory=` seam
that mirrors the existing `client_factory=`.

The thing that buys is the **in-adapter tool loop**: a coroutine handler is awaited
on the caller's own loop, so an application whose tools are coroutines over its own
session and pool stops marshalling them across a thread boundary. That marshalling
is not hypothetical — a downstream agent host carries about eighty lines of
`to_thread` and `run_coroutine_threadsafe` doing exactly this by hand.

**Sessions.** `asend` drives the runtime's handle on a worker thread, because both
agent runtimes' session handles are synchronous and the API runtimes have no
sessions at all (ticket 1.8). The one-caller rule holds **across** the faces: a sync
`send` and an async `asend` contend for one lock, and the loser gets `SessionBusy`.

**Threads, restated.** One `Bridge` is safe to share across threads, and one event
loop may run many `achat` calls concurrently.

**What stays synchronous, deliberately:** the store, the CLI, the bench, `validate`,
`preflight` and the connection manager. They are file I/O and a subprocess, and they
do not belong on a loop.

**The LangChain leaf overrides async now.** `ChatSubpass._agenerate` and `._astream`
run over `achat`; `_generate` and `_stream` are unchanged. The leaf used to decline
async on purpose, and its reason was good while modelpass was synchronous —
`BaseChatModel` runs the sync path in an executor. Now that would be a thread
wrapping a loop-native call.

---

### 1.5d `decide()` and `adecide()` -- the decision door (2026-12-15)

```python
def decide(connection, state, questions, *, model=None, expect_auth_mode=None,
           guards=None, stop_at_tokens=None, warn_at_tokens=None, options=None,
           timeout=None) -> Decision
```

A *decision model* takes a block of state and named, typed questions and returns
one typed answer per question with probabilities. It generates no text. That is
not a chat call, so it is not an argument to `chat()`: it has its own door, its
own capability cell (`decisions`) and its own result type.

```python
decision = bridge.decide(
    "typesafe-api",
    ticket_text,
    {
        "repeat": YesNo("Has the customer contacted us about this before?"),
        "team": Choice("Which team should handle this?", ["billing", "technical"]),
        "urgency": Score("How urgent is this?", ["Can wait", "This week", "Today"]),
    },
)
```

**The vocabulary** (`modelpass.decisions`), three question types that every
vendor read on 2026-12-15 has under some name:

| Question | Takes | Answer |
| --- | --- | --- |
| `YesNo(instructions, yes=None, no=None)` | optional descriptions of what counts as each | `YesNoAnswer.probability`: the probability of yes |
| `Choice(instructions, options)` | 2 to 255 options: a mapping of name to description (or `None`), or a sequence of names | `ChoiceAnswer.choice`, `.confidence`, `.probabilities` (per option, in the question's order) |
| `Score(instructions, levels)` | 2 to 10 level descriptions, lowest first; position is the score, from 0 | `ScoreAnswer.score` (the probability-weighted average, so it may be fractional), `.confidence`, `.probabilities` (a tuple, by level) |

`questions` maps names you choose to questions, or to plain mappings with a
`type` of `yes_no`, `choice` or `score`. `state` is a non-empty string, or a
JSON object or array with finite numbers; it is sent as written.

`Decision` is frozen: `answers` (under your names, in your order;
`decision["name"]` reads one), `model` (the id the vendor says answered),
`usage`, `receipt`, `status`, `reason`, `connection` and `events`.

**What it shares with `ask()`.** A decision is one run through the same
pipeline, so it gets exactly one receipt first and one stamped terminal last
(section 1.1), the token guards, `timeout=` and the connection's
`timeoutSeconds`, the retry verdict on the terminal and on the error raised in
its place, and one line in `runs.jsonl`. A terminal that is not `ok` raises:
`GuardStop`, `QuotaExhausted`, `VendorRunFailed`, `RunTimedOut`. The stream
carries `receipt`, `usage`, one `decision` event (`DecisionEvent`: `answers`,
`model`) and `terminal`.

**What it refuses**, before the preflight:

* A disabled connection: `ConnectionDisabled`.
* A runtime whose `decisions` cell is not `supported`:
  `CapabilityNotSupported`, carrying the cell's note. That is every runtime but
  `typesafe-api` and `openai-api` today.
* On `openai-api`, more than 400 questions in one call: `ValueError`.
* A malformed question or state: `ValueError`.
* `expect_auth_mode` not matching: `AuthModeMismatch`.

**A question may be refused.** Where the vendor can decline one question while
answering the rest, that question's answer is a `RefusedAnswer`, the run is
still `ok`, and the other answers are intact. `openai-api` can do this;
`typesafe-api`'s response has no such shape.

**Five decisions worth knowing:**

* **No threshold.** A `YesNoAnswer` has no boolean. modelpass returns the
  probability and the caller decides where yes starts, as it decides whether to
  retry.
* **No emulation.** Nothing runs a chat model with a schema and calls the
  result a decision. A schema-bound answer carries no distribution, and a
  confidence a model is asked to state is not one it computed.
* **All or nothing.** If any answer is missing or is not an answer to its
  question (the wrong type, a choice the question never offered, probabilities
  that are not the question's options or levels), the run ends `error` and no
  `decision` event is emitted. The usage is still reported: the call was billed.
* **No failover.** A configured `onQuotaExhausted.failover` is not followed.
  The target would have to be a decision runtime asked the same questions, and
  nothing has established that two decision models are interchangeable.
* **A guard reports, it does not interrupt.** One request, and its usage arrives
  with its answers. `interim_usage` is `unsupported` on `typesafe-api`.

There is no `tools=`, `schema=`, `sampling=`, `system_prompt=`, `history=` or
`web=`: a decision endpoint has none of them. There is no `raise_on_stop=`, for
the reason `ask()` has none.

`adecide()` takes the same arguments. The caller's mistakes are raised before
the first `await`; the request runs on a worker thread.

---

### 1.6 The entry points that spend nothing

| Method | What it answers |
| --- | --- |
| `find(runtime=, capability=, auth_mode=, group=, enabled=)` | "Give me connections whose runtime supports X" (D6). Returns a tuple of `Connection`. `enabled=` is not applied unless you ask: silently omitting a switched-off connection would make it look deleted. |
| `groups()` / `group(name)` | The groups and their membership, derived from the connections (ticket 1.15). |
| `select(group)` | Which member `connection="group:<name>"` would reach, **and every member it walked past, with why**. |
| `plan(connection)` | The vendor-independent launch plan: the scrubbed environment and the directives. |
| `preflight(connection, messages=, model=, schema=)` | The full preflight receipt without starting a run. Pass a system message to ask "would *this* prompt be cacheable" without running it (D20); pass a schema on `openai-sdk` to learn before the run whether it is in the strict subset. |
| `validate(connection)` | Everything checkable **offline** — no vendor package, no credential store, no subprocess. Returns a report rather than raising, because a config validator wants every problem at once. |
| `registry.support(runtime, capability)` | The tri-state cell. `registry.note(...)` gives the dated evidence behind it. |

`validate()` is **weaker than `preflight()`, deliberately and by name**. It
cannot tell you which auth mode a run would use, whether the login has expired,
or what the runtime's default model is — every one of those needs the vendor. A
green `validate()` means "this configuration is not obviously broken", not "this
will run".

Those are the read verbs. The **write** verbs live one attribute away, on
`bridge.manage` (`modelpass.manage.ConnectionManager`): `plan_connection(...)`
builds a connection and returns the pre-write receipt without writing anything,
`add_connection(plan)` writes the secret and then the connection,
`remove_connection(name)` applies the secret delete rules and says what it kept,
`rename_connection(old, new)` moves the entry with the name when it is
unambiguously that connection's, `set_enabled(name, bool)` switches runs off
without deleting anything, and `set_groups(name, groups)` replaces the groups a
connection is in. Every one returns a plain dataclass with a `to_dict()`
that is safe to print. See
[Managing connections from Python](../README.md#managing-connections-from-python).

### 1.7 Groups — addressing a set rather than a connection (ticket 1.15)

A connection may declare **groups**, and a group may then be named where a
connection name is expected:

```toml
[connections.local-ollama]
runtime = "openai-compatible"
authMode = "api_key"
baseUrl = "http://localhost:11434/v1"
credentialRef = "none"
groups = ["cheap", "offline"]
```

```python
answer = bridge.ask("group:cheap", "Classify this: ...")
```

**`default` is the name for the connections that declare no group**, and nothing
else. A connection with `groups = ["fast"]` is in `fast` and is *not* in
`default`; putting it in both is spelled by writing both. The alternative —
every connection always in `default` — would make the group carry no information
and make `group:default` mean "any connection at all", which is not a route
anybody chose.

**A group is derived, never stored.** There is no `[groups]` table and no group
object anywhere: a group exists while some connection claims it, and moving the
last member out is how it goes away. That is deliberate — a group with a
definition of its own would be a second place a connection could be taken out of
service, and there is already exactly one (`enabled = false`).

**Resolution is name order among the enabled members**, and modelpass does not
pretend that is a decision you made. `select(group)` returns the chosen
connection *and* every member it walked past with the reason, so
"`cheap` resolves to `local-ollama`; `a-gateway` was skipped because it is
disabled" is answerable before the run rather than inferred from the receipt
afterwards. `modelpass groups` prints exactly that, and so does the bench's
Groups page. A caller who needs a particular member names that member — a group
is a convenience for "any of these", not a router with a policy. **Preference
order within a group does not exist**; it is on the roadmap with throttling and
metrics, where it can be designed against the thing it will be used for.

Two refusals, and they are two on purpose:

| Situation | Error |
| --- | --- |
| Nothing claims that name | `NoSuchGroup`, naming the groups that do exist |
| It has members and every one is disabled | `GroupUnavailable`, naming them |

Both are raised before anything is planned or spent. The `group:` prefix is the
spelling rather than a bare name being tried as both, because a bare name that is
a connection *and* a group would route somewhere on a rule the caller never saw;
connection names cannot contain a colon, so the two can never collide.

**What a run is billed to is a connection.** A group is how the call was
*addressed*; the receipt, the terminal event and the run-log line all name the
connection that was actually reached.

**`onQuotaExhausted.failover` is the one field that refuses a group**, and the
refusal is at construction, where the file is written. Failover is the only path
in modelpass that moves a run onto metered billing, and under D4(d) naming the
target *is* the consent. A group names a set whose membership changes afterwards
— somebody adds a metered connection to `cheap` next month and a consent given
for one connection silently starts paying for another, which is the exact
surprise D4 exists to prevent. Name the connection you mean.

`groups` is an additive key under the store's 0.1 compatibility policy: a build
that has never heard of groups preserves it verbatim and reports it, and sees
every connection by name exactly as it did before.

### 1.8 `maxInputTokens` — a fact the connection carries, and nothing more (2026-09-21)

A connection may record the model's usable input window, in tokens:

```toml
[connections.claude-api]
runtime        = "anthropic-api"
authMode       = "api_key"
credentialRef  = "env:ANTHROPIC_API_KEY"
maxInputTokens = 200000    # optional; omit it and the window is unknown
```

It is read back as `Connection.max_input_tokens`, an `int | None`.

**Nothing in modelpass reads it.** It bounds no call, truncates no message,
refuses no run, and appears in no receipt or terminal event. It is a declaration
a *consumer* acts on, in the same way `retry = "never"` is a stance rather than a
retry loop. A retrieval evaluation harness asked for it so it can decide whether
a payload will fit before spending a call finding out; the part it could not
express anywhere was "how big is the window on **this** connection". If modelpass
ever enforces it, that is a separate contract with its own refusal, and this
paragraph is what it would have to change.

**It is supplied, never discovered.** There is no table of model names to window
sizes in this library and there is not going to be one. A vendor moves a window
without moving the model string, so a table is a stale number that reads as
authoritative — and a wrong window is worse than no window, because a consumer
that trusts it will split a payload that did not need splitting or send one that
does not fit.

| the file says | `max_input_tokens` | means |
| --- | --- | --- |
| nothing | `None` | **unknown** — nobody has told modelpass, and modelpass will not guess |
| `maxInputTokens = 200000` | `200000` | somebody stated this window |
| `maxInputTokens = 0` | — | refused at construction: `InvalidConnection` |

Unset and zero are different facts, which is why zero is refused rather than
stored. A consumer must read `is None`, not falsiness: a `None` collapsed to `0`
turns "unrecorded" into "the window is nothing", and every unconfigured
connection on the machine then looks too small for every payload. Anything that
is not a positive whole number — a negative, a float, a string, `true` — is an
`InvalidConnection` naming the connection.

`modelpass list --verbose` prints the window, and prints `unknown` when there is
none rather than leaving the row out; the bench's accounts page does the same.
An additive key under the store's 0.1 compatibility policy: a connection written
before it existed loads unchanged and is not given one when the file is
rewritten.

### 1.9 `promptCache` — asking for prompt caching, and being told what that bought (2026-09-21)

A connection may state that it wants prompt caching:

```toml
[connections.claude-api]
runtime       = "anthropic-api"
authMode      = "api_key"
credentialRef = "env:ANTHROPIC_API_KEY"
promptCache   = "default"   # optional; "default" | "custom" | "none" (§1.9a)
```

Read back as `Connection.prompt_cache`, a `str | None`.

**This is the standing half of prompt caching. The per-call half already
exists** and is not replaced: `CacheControl` on a `TextBlock` (the ticket 1.5 content-block vocabulary) is
how a
caller says *where* the cacheable prefix ends, which is inherently per call
because it is a statement about one payload's shape. `promptCache` is the other
question — *do I want caching on this connection at all, and for how long* —
which is a standing policy and sits beside `retry` and `timeoutSeconds`. Both
are needed: a breakpoint with no policy was all the library had before, and on
every runtime but one a caller **cannot place a breakpoint** and the cache
happens anyway.

#### The three outcomes

Asking for caching has three possible answers, and conflating any two of them is
the way to misread this feature.

| outcome | when | what a caller sees |
| --- | --- | --- |
| **explicit** | the runtime takes an instruction (`cache_breakpoints` is `supported`) | the request is honoured in the strong sense: put `cache_control` on your content and it reaches the vendor. `Receipt.prompt_cache_disposition == "explicit"` |
| **automatic** | the runtime caches unasked and cannot be stopped (`cache_automatic` is `supported`) | **the request was already satisfied.** Not an error. Nothing is sent for it and nothing needs to be. `Receipt.prompt_cache_disposition == "automatic"` |
| **refused** | neither cell is `supported` | `InvalidConnection` when the connection is built |

`automatic` is the answer most connections get, and reporting it as a failure
would be wrong: most vendors cache prompts without markers, and on a
subscription runtime there is no way to turn it off. Reporting it as `explicit`
would be worse — a caller reading a single "caching: yes" could not tell whether
its breakpoints were doing anything.

The refusal is the case where there is nothing to honour *and* nothing already
happening, so the alternative is a setting that silently does nothing. It says
the narrow thing and not the broad one: *modelpass has not established that this
runtime caches prompts*, naming both cells and what each reads. It is **not** a
claim that the vendor does no caching.

#### Refused at construction

Everything needed to decide — the runtime, the value — is on the connection, so
the refusal happens in `Connection.__post_init__`, like an `authMode` a runtime
does not allow and like `CacheControl`'s own `ttl`. By the time a run exists,
the request is known to be meetable. The error class is the existing
`InvalidConnection`; no new error class and no new user-facing vocabulary were
introduced.

#### The lifetime, and what "unspecified" means

Three states, and they are all distinguishable:

| the file says | `prompt_cache` | `plan.ttl` | means |
| --- | --- | --- | --- |
| nothing | `None` | no plan | **nothing stated.** The default mode applies, which on `anthropic-api` is caching on (§1.9a). This is not "caching off" |
| `promptCache = "default"` | `"default"` | `"5m"` on `anthropic-api`, otherwise `None` | the default mode, asked for |
| `promptCache = "custom"` | `"custom"` | `None` | the caller places the breakpoints, at the vendor's own lifetime |
| `promptCache = "none"` | `"none"` | `None` | caching off. Refused on a runtime that caches on its own (§1.9a), except `anthropic-sdk` (§1.9b) |
| `promptCache = "1h"` | `"1h"` | `"1h"` | the default mode at a named lifetime |

A consumer must read `is None`, not falsiness, for the same reason
`maxInputTokens` requires it.

**There is no modelpass TTL vocabulary, and that is a finding rather than a
taste.** The two runtimes that take a lifetime spell it in disjoint words —
`anthropic` 0.97.0 types it `Literal['5m', '1h']` and `openai` 2.32.0 types it
`Literal['in-memory', '24h']`. A single house vocabulary would have had to
invent an equivalence nobody published, or pick one vendor's words and
mis-describe the other. So `modelpass.prompt_cache.PROMPT_CACHE_TTLS` is per
runtime, every value in it was read off the SDK installed in this repository on
2026-09-21, and a test re-reads both literals so an SDK upgrade that moves one
fails rather than drifts. A runtime absent from that table accepts `"default"`
and nothing else, and its refusal says the checkable thing — *modelpass carries
no cache lifetime to this runtime from this key* — rather than the broader claim
that the vendor has no lever.

#### What reaches a wire

Three things. On `anthropic-sdk`, a lifetime or `"none"` goes to Claude Code when it
is started (§1.9b). On `openai-api`, a named lifetime is sent as
`prompt_cache_retention`, which is a typed field of that SDK's Responses
request. `"default"` and `"auto"` send nothing, because the wire has no way to say
"cache at whatever you normally do" other than by not saying anything.

On `anthropic-api`, the lifetime goes on every breakpoint that does not pin its
own, and breakpoints are placed as §1.9a describes (2026-11-04). Before that date a
named lifetime was accepted and never sent.

Everywhere else `promptCache` is a **declaration**, in the same way `retry =
"never"` is a stance rather than a retry loop.

No `prompt_cache_key` is sent either. Grouping requests so they land on the same
cache is a caching *strategy* — it depends on what a caller considers one
workload — and deriving a key from a connection name would be modelpass deciding
that for everybody.

#### Where it is reported

Notes from placing and removing breakpoints (§1.9a) go in `Receipt.notes`.
`Receipt.prompt_cache_requested` and `Receipt.prompt_cache_disposition`, both
`None` on a connection that stated nothing, plus one sentence in
`Receipt.notes`. On `anthropic-api` a connection that stated nothing still caches,
so the request stays `None`, the disposition reads `"explicit"`, and the sentence
says it is on by default. `modelpass list --verbose` prints the request and its
disposition; the bench's accounts page prints the sentence, and says *nothing
stated* rather than *off* for a connection that asked for nothing on a runtime
where modelpass does nothing. An additive config key under the store's 0.1
compatibility policy.

### 1.9a The three modes, `promptCacheTurns`, `promptCacheTime` and the prompt marker (2026-11-04)

```toml
promptCache      = "default"  # "default" | "custom" | "none", or a lifetime
promptCacheTurns = false      # optional
promptCacheTime  = "1h"       # optional; "auto" or a lifetime the runtime accepts
```

Read back as `Connection.prompt_cache_turns` (`bool | None`) and
`Connection.prompt_cache_time` (`str | None`). `prompt_cache.cache_rules` is the one
reading of all three.

| Mode | `system` | `turns` | Lifetime when none is stated | Caller's markers |
| --- | --- | --- | --- | --- |
| absent or `"default"` | always | unless `promptCacheTurns = false` | `"5m"` on `anthropic-api` | removed |
| `"custom"` | never | never | `"auto"` | become breakpoints |
| `"none"` | never | never | not applicable | removed |

A lifetime in `promptCache` means the default mode at that lifetime, which is how
the key read before this section existed. `promptCacheTime` beside one is
`InvalidConnection`.

The default lifetime is stated on the wire rather than left to the vendor, so it
does not move if the vendor's does (`prompt_cache.DEFAULT_CACHE_TIMES`). `"auto"`
sends no `ttl`.

* The system breakpoint goes on the last system text, unless a system block already
  carries one.
* The turn breakpoint goes on the last cacheable block of the message before the
  current turn, each round of a tool loop. It is placed by the adapter on a copy of
  the request, so it moves and never accumulates. A call with no earlier message
  gets none.

**A `cache_control` on a block is not a marker.** It is honoured in `"default"` and
`"custom"`, beside anything modelpass places, and removed only by `"none"`.

**`PROMPT_CACHE_MARKER`** (`"<<<PROMPT_CACHE_MARKER>>>"`) in any text ends a
cacheable prefix in `"custom"`. `Bridge` resolves markers in `_build_request` through
`prompt_cache.arrange_prompt_cache`, so no adapter ever sees one. The text is split
into blocks, every byte but the marker kept, with a breakpoint on the block before
each marker. A stretch of only whitespace gets no block, and a marker with no text
before it marks nothing. Everywhere else the marker is removed in place, so the text
is what it would have been without it, and `Receipt.notes` gives the count. Session
prompts and turns take no breakpoints, so their markers are always removed.

**On `anthropic-sdk` a breakpoint in the first user message moves the text before
it into the system prompt (2026-11-09).** The runtime takes no breakpoints, but
Claude Code ends its own cached prefix at the system prompt, so moving the content
puts the cache boundary where the caller asked. `arrange_prompt_cache` does it, for
the runtimes in `prompt_cache.SYSTEM_PREFIX_RUNTIMES`, before any adapter sees the
call:

* The first non-system message must be a user message whose last breakpoint — a
  `cache_control`, or a `PROMPT_CACHE_MARKER`, which is split into one for this
  purpose — is followed by non-whitespace text. Otherwise nothing moves, and a
  marker is removed as on every other runtime.
* Everything up to and including the block with the last breakpoint becomes a
  system message placed just before that user message, every byte kept and its
  breakpoints removed. `split_messages` joins it after the caller's system text with
  `"\n\n"`. The rest stays the user message.
* Only text moves. Later messages, sessions and `"none"` are untouched.
* `Receipt.notes` says `N cache breakpoint(s) honoured by moving the text before them
  into the system prompt: …`. The moved breakpoints are gone from the request, so
  they are not counted in `cache_breakpoints_requested` and do not produce the
  "requested and dropped" line. The capability cell stays `unsupported`: the SDK
  still has no field for a marker. The content moves, not the marker.

Evidence: before the move, a consumer's 800 stateless calls on 2026-11-09 — a
document and then one of its chunks, several calls per document, on Haiku 5.5 —
recorded 7.46M cache-write tokens and 51k cache reads. §3.6 records that a system
block over the floor is read back against different messages.
`tests/test_live_anthropic.py::test_a_shared_document_is_read_from_cache_on_the_next_call`
is the live check, first run green on 2026-12-21. The same day, a ~9,000-token
document over three calls: unmoved, 0 tokens read; moved, 8,858 read by each call
after the first.

`RunRequest.written_messages` keeps the messages as written, and a failover target
arranges those for itself rather than inheriting another runtime's result.

| Rule | What modelpass does |
| --- | --- |
| At most four breakpoints | The first ones are kept, three when turns are on, and `Receipt.notes` counts the rest |
| A longer lifetime may not follow a shorter one | A caller's shorter pin caps every unpinned breakpoint after it, and a caller's `"1h"` pin raises every unpinned breakpoint before it |
| `promptCacheTurns = true` beside `"custom"` or `"none"` | `InvalidConnection`, because those modes mark nothing |
| `promptCacheTime` beside `"none"` | `InvalidConnection`, because there is nothing to set |

`promptCacheTurns` and `"custom"` are not refused for the runtime's sake. A connection
can move to another vendor with them set, and a note says what they did. `"none"` is
refused where `cache_automatic` is `supported`, because caching there cannot be
stopped, except on the runtimes in `prompt_cache.CACHE_OFF_RUNTIMES`.

`receipt.cache_breakpoints_requested` counts what the arranged call carries, which
includes the system breakpoint and excludes the turn's. `Receipt.cache.ttl` is the
lifetime the connection puts on a breakpoint.

### 1.9b The lifetime on a Claude subscription, and choosing one per call (2026-12-30)

`anthropic-sdk` takes `"5m"`, `"1h"` and `"none"`, in `promptCache` or, for a
lifetime, `promptCacheTime`. It still takes no breakpoint, so its disposition stays
`"automatic"`. modelpass passes the choice in the environment Claude Code is started
with, on a stateless call and on a session alike:

| the connection says | a stateless call | a session |
| --- | --- | --- |
| nothing, `"default"` or `"custom"` | nothing is set | `CLAUDE_CODE_PROMPT_CACHE_TTL=1h` |
| a lifetime | that lifetime | that lifetime |
| `"auto"` | nothing is set | nothing is set |
| `"none"` | `DISABLE_PROMPT_CACHING=1` | `DISABLE_PROMPT_CACHING=1` |

* **It is fixed at launch.** A live session cannot change its lifetime, and
  `Session.send` takes none. Open another session, or resume it by id, on a connection
  that says otherwise.
* **An older program.** The lifetime needs Claude Code 2.1.242. Below that nothing is
  set, `Receipt.cache.ttl` is `None`, and `ttl_detail` says the lifetime was not
  applied. `"none"` is not version-gated.
* **Inherited variables.** Claude Code lets `FORCE_PROMPT_CACHING_5M` beat the
  lifetime, and `DISABLE_PROMPT_CACHING` or `DISABLE_PROMPT_CACHING_<MODEL>` turn the
  cache off. When a lifetime is stated, the ones that are on, in the process
  environment or in `options["env"]`, are set to the empty string for that launch and
  named on the receipt. When none is stated they are left alone, and a session's
  receipt no longer claims the hour. Variables that an administrator sets in managed
  settings are applied by Claude Code itself and are not seen here.
* **`Receipt.cache.off`** is true for `"none"`, and `Receipt.cache.clause` reads
  `cache: off`.

**`Bridge.with_prompt_cache(connection, value) -> Connection`** returns an unsaved
connection set to one mode, lifetime or `"auto"`, checked by the same rules as the
file. A mode clears `promptCacheTime`, and a `promptCacheTurns = true` that would
contradict it. A lifetime changes the lifetime alone, so a connection in `"custom"`
stays there. `None` states nothing. A group is refused with `ValueError`.

Evidence, 2026-12-30: Claude Code's environment variable reference and prompt-caching
page, and the names found in the 2.1.321 program `claude-agent-sdk` 0.2.180 bundles.
**No live call has been made with a stated lifetime, with `"none"`, or with a blanked
variable.** The live check is
`test_live_anthropic.py::test_a_stated_lifetime_is_the_one_claude_reports`. No
capability cell moved: `ttl_control` already read `supported`.

### 1.9c `CacheStatus`: what a call left cached, and until when (2026-12-30)

`TerminalEvent.cache_status`, `Answer.cache_status` and `Session.cache_status` (the
latest turn) say what a call did with the prompt cache and when that probably goes.

**No vendor offers a lookup.** Everything about the future is worked out from what a
finished call reported and when its request started. The next call confirms or
corrects it.

**`expires_at` is the primary fact.** It is `started_at` plus the lifetime, and
`started_at` is the start of the last request that read or wrote the cache, because
Claude measures from there and not from the answer. `UsageEvent.request_started_at`
carries it on the API runtimes and on `anthropic-sdk`, where later requests of a tool
loop are timed from the tool result before them. Elsewhere the start of the run is
used, which makes the expiry early.

| `ttl_source` | where the lifetime came from | `ttl_trusted` |
| --- | --- | --- |
| `reported` | the vendor's split of this call's writes; the shorter, if it wrote at two | yes |
| `carried` | an earlier status; this call only read | as that one was |
| `requested` | nobody reported one, so what modelpass asked for | on an API runtime; not on a subscription |
| `unknown` | none of these. `expires_at` is `None` | no |

`ttl_as_requested` is `False` when the vendor used another lifetime than was asked
for, and `ttl_changed` is true when it differs from the previous call's: that is how a
subscription that falls from 1 hour to 5 minutes on usage credits shows, asked for or
not.

`cache_status` is `None` when the vendor reported no input, as on a call that failed
or was cancelled before it was answered. A session then keeps its last status.

**`state(now=None)` is a recommendation for a display**, made on top of `expires_at`
and leaning away from green. `state().color` is the color.

| state | color | when |
| --- | --- | --- |
| `off` | none | caching is turned off, or the call neither read nor wrote. `off_reason` is `turned_off` or `not_used` |
| `warm` | green | a confirmed read or write, a trusted lifetime, and more than the buffer left |
| `uncertain` | orange | from the buffer before `expires_at` to the buffer after it; or the lifetime is unknown; or a minimum is running out or has passed |
| `expired` | red | the buffer after `expires_at` has passed as well |

| lifetime | green until | red from |
| --- | --- | --- |
| `5m` | 4:30 | 5:30 |
| `1h` | 54:00 | 66:00 |
| `1h`, only asked for on a subscription | 4:30 | 66:00 |
| `30m`, a minimum | 27:00 | never |
| unknown, `in-memory` or `24h` | never | never |

* **The buffer** is the larger of 30 seconds and a tenth of the lifetime
  (`cache_status.STATE_BUFFER_MINIMUM`, `STATE_BUFFER_SHARE`). It is modelpass's
  judgement and not a vendor's figure.
* **OpenAI's lifetimes are minimums** (`expiry_is_minimum`), and its guide names no
  moment by which an entry is gone, so there is no red there. `in-memory` and `24h`
  are retention policies and give no expiry.
* **It speaks about time only.** A changed model, system prompt or tool list misses
  the cache on green as well.
* **`next_change_at(now=None)`** is when the state next changes by itself, so a display
  needs one timer and no polling. `None` when it will not.

**`after(previous)`** combines a status with the one before it for the same prompt. A
session does this itself. For stateless calls modelpass remembers nothing, so keep the
last status and combine; `to_dict` and `from_dict` keep it between runs. Pass only a
status from the same connection, model and prompt beginning, which cannot be checked.

It also says how the last estimate turned out. `previous_estimate` is `held` when the
previous status was `warm` as this call's first request started and that request read
something, and `expected_hit_got_none` when it read nothing. The second is **not**
proof of an expiry: a changed prompt looks the same. `None` when the previous status
had not said `warm`.

`to_dict()` adds `state`, `color`, `off_reason` and `next_change_at` as of the moment
of serialising, which is `state_at`. `from_dict` ignores them.

---

## 2. The three vendors, and the matrix

`Runtime` has nine identities, because **capability identity is the runtime, not
the vendor** (D6):

| Runtime | Family | Adapter | Cells still awaiting the owner's live drive |
| --- | --- | --- | --- |
| `anthropic-sdk` | agent | implemented, validated live | none |
| `openai-sdk` | agent | implemented, validated live | `graceful_cancel`, `sessions_fork` (§3.2) |
| `anthropic-api` | API key | landed (§2.0a) | `ttl_control`, `midconversation_system` |
| `openai-api` | API key | landed (§2.0b) | `thinking` |
| `google-api` | API key | landed (§2.0d) | `thinking` |
| `openai-compatible` | API key, or none | landed (§2.0c) | **every cell, per install** — filled on the connection by `modelpass verify`, never in `STATIC_TABLE` |
| `typesafe-api` | API key, decisions only | landed, live-verified 2026-12-15 (§2.0e) | `cache_automatic` |
| `google-cli` | agent | none — gated placeholder (§2.1) | the whole row |
| `google-sdk` | agent | none — gated placeholder (§2.1) | the whole row |

**The six API live test files, in one place.** Each drives a real endpoint, each is
marked `live`, and all six are deselected by default. Running any of them needs
`SUBPASS_LIVE_TESTS=1` **and** that file's own variable, so having a vendor key on the
machine is never on its own enough to start a spend:

| File | Also needs | What it drives | What a green run moves |
| --- | --- | --- | --- |
| `tests/live/test_anthropic_api_live.py` | `MODELPASS_LIVE_ANTHROPIC_API_KEY` | one chat, one tool round trip, one structured output, one cache breakpoint sent twice | confirms the `anthropic-api` row; `ttl_control` needs two calls more than five minutes apart and stays open |
| `tests/live/test_openai_api_live.py` | `MODELPASS_LIVE_OPENAI_API_KEY` | one chat, one tool round trip, one structured output against a non-strict schema, one reasoning-effort call | `thinking` on `openai-api` |
| `tests/live/test_google_api_live.py` | `MODELPASS_LIVE_GOOGLE_API_KEY` — deliberately neither `GEMINI_API_KEY` nor `GOOGLE_API_KEY`, the two names `genai.Client()` discovers by itself | the same four calls, with one thinking call | `thinking` on `google-api` |
| `tests/live/test_openai_compatible_live.py` | `MODELPASS_LIVE_COMPATIBLE_BASE_URL` (naming the endpoint is the consent) and `MODELPASS_LIVE_COMPATIBLE_MODEL` | one chat, one tool round trip, one structured-output call against your own endpoint | **nothing in this table**, by design — that runtime's cells are per connection |
| `tests/live/test_typesafe_api_live.py` | `MODELPASS_LIVE_TYPESAFE_API_KEY` | one yes/no question, one call with all three question types, one model listing | no cell: the live half of the three `supported` cells' evidence. First green run 2026-12-15 |

| `tests/live/test_openai_decisions_live.py` | `MODELPASS_LIVE_OPENAI_API_KEY` | one yes/no decision, one decision with all three question types over a JSON-object state | no cell: the live half of `decisions` on `openai-api`. First green run 2026-12-15 |

All but the fourth spend money; the fourth spends electricity.


### 2.0 The four API-key runtimes (2026-09-13)

An **agent runtime** is a vendor CLI or agent SDK driven as a child process: it
holds its own sessions, its own login store and its own toolbelt. An **API
runtime** is an HTTP client this process constructs with an explicit key. They
share a vendor and share nothing else.

"Plumbed, adapter pending" is a precise state, and it is worth knowing exactly
what you can and cannot do with one today:

* **You can** write the connection. The runtime parses, `baseUrl` validates,
  `modelpass check` reports it, the store round-trips it, and the preflight
  answers all three of its checks.
* **You cannot** run anything. Every capability that is not a checked absence
  reads `unverified`, including `chat`, so `bridge.chat()` refuses with a
  capability error naming the cell. That is deliberate: this table's rule is that
  **a cell moves only with a recorded drive**, no adapter has been written, and
  a `supported` cell sourced from a vendor's documentation is exactly the
  dishonesty the tri-state exists to prevent. The cells move in the adapter
  tickets — 1.10 and 1.11 for the two that are still waiting.

**All four left that state on 2026-09-13** and are described in §2.0a through
§2.0d below — `google-api` last, in ticket 1.11, which is why the paragraph above
is now a description of a state no shipped runtime is in. It is kept because it
is what the tri-state means and what the next runtime will start life as.
`anthropic-api` is the worked example of what
an adapter ticket costs and of where the line between "checked" and "looked
right" falls; `openai-api` is the same pattern applied a second time, and the
place to look for what that line does when the two vendors disagree.

Three things about them that are settled now rather than later:

* **`baseUrl` is a connection field**, wire key `baseUrl`. **Required** on
  `openai-compatible`, which names an API *shape* (Ollama, LM Studio, OpenRouter,
  a LiteLLM proxy, a gateway) and has no default endpoint. **Optional** on the
  other three, where it is the lever for a proxy or a regional endpoint.
  **Refused** on the agent runtimes, which read their endpoint from their own
  configuration — `ANTHROPIC_BASE_URL` through `allowEnv` is that path. It must
  be `https`, or `http` to `localhost` / `127.0.0.1` / `::1`; it may carry no
  credentials, no query string and no fragment.
* **`openai-compatible`'s vendor is `compatible`, not `openai`.** An Ollama box
  is not an OpenAI account, and `bridge.find(vendor="openai")` must not return
  one. `VENDOR_OF` in `runtimes.py` is the single source of that answer.
* **The preflight launches nothing, so it plans no environment.** `plan.env` is
  empty on these runtimes, on purpose: a scrubbed copy of `os.environ` that
  nobody launches invites an adapter to hand it to an SDK constructor, whose own
  discovery would then read a key the connection never named. What replaces it is
  D2's in-process clause — the credential is resolved explicitly and handed to
  the client constructor, and the SDK never reads the environment — carried on
  the receipt as two directives. The three checks are: the credential resolves to
  a non-empty value, the base URL parses and is safe, and optionally a cached
  token-free model-list probe.

Four more, settled on 2026-11-13:

* **Nothing ambient reaches the client, and that now includes the endpoint.**
  Passing an explicit key was not enough: every other constructor argument left
  unset sends the SDK to the environment. Each default client is now built with
  all of it stated. The base URL is the connection's `baseUrl`, else the
  vendor's own endpoint by name. These variables are ignored:
  `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `OPENAI_BASE_URL`,
  `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID`, `GOOGLE_GEMINI_BASE_URL`,
  `GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_GENAI_CLIENT_MODE`. `openai-compatible`
  refuses a missing base URL. Proxy and CA variables are not touched; the SDKs'
  HTTP layer reads them as before, and no test here holds that.
  `tests/test_api_clients_nothing_ambient.py` builds the real clients with every
  one of those variables set and reads the request off a mock transport.
* **The clients do not retry.** `max_retries=0` on `anthropic-api`, `openai-api`
  and `openai-compatible`; one attempt, stated, on `google-api`
  (`tests/test_api_clients_never_retry.py`).
* **A cancel interrupts a blocked request**, and no tool handler starts after one
  (§1.5b).
* **An ending that is not an answer is not `ok`.** A refusal on `openai-api` and
  `openai-compatible` is `error`, with the reason `the model refused this
  request: <the refusal>`, and no `StructuredOutputEvent`. An `anthropic-api`
  stream that ends with no `stop_reason` is `error`: the Messages API states one
  on every message that ended, so its absence means the stream was cut.
  `google-api` and `openai-compatible` still read content with no finish reason
  as `ok`, because neither wire has another end marker and endpoints that never
  set the field are real. A turn that was truncated, filtered or failed while it
  was asking for a tool runs no tool on `openai-api`, `openai-compatible` and
  `google-api`, and ends on that terminal; `anthropic-api` already entered its
  loop only on `stop_reason == "tool_use"`. On the two OpenAI-shaped runtimes,
  arguments that do not parse as a JSON object get a failed tool result without
  the handler being called. None of this was driven against a vendor.

`openai-compatible` is `unverified` **by construction** and stays that way: two
installs can legitimately disagree about every cell, because what answers is
whatever the base URL points at. `CapabilityRegistry.refine()` is the per-install
upgrade path, which is what that hook was built for, and `modelpass verify
<connection>` is the command that drives it (§2.0c).

### 2.0a `anthropic-api` — the first one with an adapter (ticket 1.6, 2026-09-13)

Status: **adapter landed; live cells pending owner drive.** Install it with the
`anthropic-api` extra (`pip install "modelpass[anthropic-api]"`, which pins
`anthropic>=2,<3` since 2026-12-21, run against **2.24.0**; the adapter was written against 0.97.0).

```python
bridge.chat(connection="claude-api", message="...")            # streams
bridge.chat(connection="claude-api", message="...", tools=[t]) # loop runs in the adapter
bridge.chat(connection="claude-api", message="...", schema=s)  # native structured output
```

**What is the same as `anthropic-sdk`, deliberately.** The event vocabulary and
the token mapping. `cache_read_input_tokens` lands in `cached_input_tokens` and
`cache_creation_input_tokens` in `cache_write_tokens`, counted *beside*
`input_tokens` rather than inside it — the same assignments, asserted side
by side in `tests/test_adapter_anthropic_api.py`, so a consumer's accounting, run
log and guards do not learn that a run changed runtimes.

**What is different, and why.**

* **The adapter owns the tool loop.** `while stop_reason == "tool_use"`, each
  `ToolDef.handler` called in *this* process, results fed back as `tool_result`
  blocks, `tool_call` / `tool_result` emitted as the observations they already
  are. **No turn cap** — the guard's `stopAtTokens` is the bound. A raising
  handler becomes a failed tool result, so the model can retry or explain rather
  than the run dying. D12 is unchanged: `ToolCallEvent` still has no reply path,
  because nothing outside the adapter answers one. A handler that returns an MCP
  image block (`data`, `mimeType`) has it rewritten to the Messages image shape
  on the way out (2026-11-13); content with no Messages shape becomes the
  `[<type>]` text marker the `tool_result` event shows. Not sent to the vendor.
* **Usage arrives per response**, so a token guard stops the loop *between*
  rounds — before the next round's tools run. Better granularity than either
  agent runtime; `interim_usage` is `supported` here and means it.
* **`cache_control` breakpoints reach the vendor intact.** This is the runtime
  the content-block vocabulary of ticket 1.5 exists for. `cache_breakpoints` is
  the first `supported` cell for it in the table.
* **A user turn can carry a PDF** (2026-11-03). A `DocumentBlock` in
  `message=` or in a user turn of `history=` goes to `messages.create` as the
  vendor's own `DocumentBlockParam`: `{"type": "document", "source":
  {"type": "base64", "media_type": "application/pdf", "data": ...},
  "title"?, "cache_control"?}`, in the order the caller gave it. Put the
  document before the question and mark it with `cache_control`, and later
  questions read it from cache. `document_input` is `supported` here, on
  `openai-api` (§2.0b) and on `google-api` (§2.0d), and this is the only one of
  the three where a breakpoint on the document reaches the vendor. modelpass
  sends base64 PDF sources only, and it refuses
  `citations` / `context` instead of dropping them. The receipt counts
  `documents` and `document_bytes`. No PDF bytes are written to the run log,
  receipts or events, and a managed conversation refuses a document instead
  of storing it.
* **Structured output is native** (`output_config={"format": {"type":
  "json_schema", ...}}` in SDK 0.97.0), so the schema-as-forced-tool fallback was
  not built. No strict-subset restriction, unlike `openai-sdk`.
* **Sessions are refused**, naming `bridge.chat(history=[...])` as the multi-turn
  shape against a stateless runtime. There is no vendor-held history to resume.
* **`max_tokens` is required by the API**, so the adapter always sends one:
  `options={"max_output_tokens": N}`, else 4096. That option is a stopgap —
  ticket 1.7 makes the ceiling a first-class request field, and
  `AnthropicAPIAdapter.sampling_params` is the single hook it fills.

**What "driven" means on this row, because it is not what it meant on the agent
runtimes.** Every cell that moved was moved on two things held together: a
fake-transport test showing what modelpass does, and the installed SDK's own
typed surface showing the vendor takes it. Cells needing a *live* observation
neither half can produce stay `unverified`, and each names the live test that
moves it. The live file is `tests/live/test_anthropic_api_live.py` — marker
`live`, deselected by default, gated on `SUBPASS_LIVE_TESTS=1` **and** on
`MODELPASS_LIVE_ANTHROPIC_API_KEY` (a variable of its own, so merely having a key
on the machine never starts a spend). It drives five calls: one short chat, one
tool round trip, one structured output, one cache breakpoint sent twice with
`cache_read_input_tokens > 0` asserted on the second, and one tiny PDF whose
code word must come back in the answer (2026-11-03).

Two cells are still open on purpose and are worth knowing about (`sampling_controls`
and `max_output_tokens` were the third pair, and ticket 1.7 moved both to `supported`
— see §2.3):

| Cell | Why it is still `unverified` |
| --- | --- |
| `ttl_control` | Changed *from* `unsupported`: SDK 0.97.0 types `cache_control.ttl` as `Literal['5m','1h']`, so the shared "no API has a TTL field" is false here, and modelpass carries a caller's ttl through. It is not `supported` because a lifetime cannot be observed by any test in this suite — proving a 1h pin needs two calls more than five minutes apart. |
| `midconversation_system` | The vendor feature is real and model-gated; **modelpass** does not offer it. `RunRequest.system_blocks` collects every system message wherever it sits and sends the lot as top-level `system=`, so a mid-conversation one is hoisted — which changes its meaning and invalidates the prefix it was meant to preserve. Needs a per-message split *and* a live drive. |

### 2.0b `openai-api` — the same pattern, a second vendor (ticket 1.9, 2026-09-13)

Status: **adapter landed; `thinking` pending owner drive.** Install it with the
`openai-api` extra (`pip install "modelpass[openai-api]"`, which pins
`openai>=2,<3`; the adapter was written against **2.32.0**). Note that this is a
*different* extra from `openai`, which installs `openai-codex` for the agent
runtime: two OpenAI runtimes, two packages, one name each.

```python
bridge.chat(connection="openai-key", message="...")            # streams
bridge.chat(connection="openai-key", message="...", tools=[t]) # loop runs in the adapter
bridge.chat(connection="openai-key", message="...", schema=s)  # strict json_schema
```

**It speaks the Responses API, and the reason is the event vocabulary.** The
short version is that `thinking`, the terminal mapping and `max_output_tokens` are all
answerable on Responses and the first of them is not answerable at all on Chat
Completions, which reports reasoning as a token count and no text. There is no
option to select the other transport. That shape belongs to `openai-compatible`
(ticket 1.10), which is a different runtime identity on purpose.

**What is the same as `anthropic-api`, deliberately.** The event vocabulary, the
tool loop's three rules (no turn cap, a raising handler becomes a failed tool
result, cancellation checked on every stream event and before each handler since
2026-11-13, where it was between rounds), the receipt fields, the session
refusals, and the credential handling — an explicit `api_key=` from the
connection, so an ambient `OPENAI_API_KEY` can never bill an account nobody
named. `tests/test_adapter_openai_api.py` is deliberately the same file, section
by section, as `tests/test_adapter_anthropic_api.py`.

**Where the two vendors differ, and where each difference lands.**

* **Usage arithmetic.** OpenAI reports `input_tokens` with the cached prefix
  *inside* it and `input_tokens_details.cached_tokens` beside it; `TokenUsage`
  counts `cached_input_tokens` **separately from** `input_tokens`. So the adapter
  **subtracts**, and a call both vendors would describe as "100 prompt tokens, 30
  of them cached" lands on the same `TokenUsage` either way.
  `input_tokens_details.cache_write_tokens` is subtracted the same way and lands in
  `cache_write_tokens`, `0` on a model that reports no writes (2026-12-30; the
  arithmetic is the vendor's prompt-caching guide's, not observed live).
  `output_tokens_details.reasoning_tokens` stays folded **inside**
  `output_tokens`, where the vendor already counts it and where Anthropic counts
  thinking output.
* **A user turn can carry a PDF** (2026-11-04). A `DocumentBlock` in `message=`
  or in a user turn of `history=` makes that turn's `content` a part list, in
  the caller's order: `{"type": "input_file", "filename": ..., "file_data":
  "data:application/pdf;base64,..."}` beside `{"type": "input_text", "text":
  ...}`. A turn with no document stays a plain string. `filename` is the block's
  `title` with `.pdf` added if it is missing, and an untitled block is sent as
  `document.pdf`. A `cache_control` marker on the document is dropped and named
  on the receipt, like any other breakpoint on this row. The cell rests on
  offline evidence: no live call has been made (§2.2a).
* **No `cache_control`, so the prompt is flattened.** `instructions=` is a
  string, not a block array. System blocks are joined with `flat_text` semantics
  (one blank line between them) and their breakpoints are dropped — named on the
  receipt by the bridge's own R3 disclosure, exactly as ticket 1.5 defined.
  `cache_breakpoints` is `unsupported` here and has been since 1.5. Prefix
  *stability* is the whole of the caching control available.
* **Structured output must be strict.** `text={"format": {"type": "json_schema",
  "strict": true, ...}}`, and the strict subset has no optional properties. The
  caller's schema is run through `schema.to_openai_strict()` rather than refused,
  and `schema.openai_strict_issues()` is reported **as receipt notes before the
  call** — so "your optional `note` will come back present and possibly null" is
  something you read in the preflight rather than discover in the answer. The
  answer is validated against the rewritten schema, the one that was sent, so
  that null is `valid` (2026-11-13; it was judged against the caller's original
  and failed). The rewrite reaches `$defs` and `definitions`. The same holds on
  `openai-compatible`.
* **No default ceiling.** `max_output_tokens` is optional on this API, so
  modelpass sends none when nobody asked. The opposite of `anthropic-api`, where
  the field is required and 4096 is supplied and reported. Inventing one here
  would be modelpass truncating answers nobody asked it to truncate.
* **No `top_k` anywhere.** It is in neither of the SDK's create signatures, so
  `sampling_rules` does not accept it: a caller who sends one gets it dropped
  with a named note rather than a vendor error.
* **Reasoning summaries are opt-in.** `options={"reasoning_summary": "auto"}`
  fills `reasoning.summary`. modelpass does not ask on its own, because a summary
  is billed output nobody requested.

**The open cells, and the one that matters.**

| Cell | Why it is still `unverified` |
| --- | --- |
| `thinking` | **The one a live drive moves.** Half is checked: both reasoning deltas are typed members of `ResponseStreamEvent` and the adapter maps both to `ThinkingEvent`. The half a fake cannot supply is whether anything ever arrives — a summary is emitted only when asked for, and raw reasoning text is gated on the organisation's verification status. `tests/live/test_openai_api_live.py::test_one_reasoning_effort_call` is the drive. |
| `tools`, `mcp` | The *coarse* cells, about the vendor's own server-side tools (`web_search`, `file_search`, `code_interpreter`, the MCP tool type). Their stream events reach a caller as vendor events, but the adapter never sends them and nobody has driven them, so `unsupported` would be a claim about those too. The actionable cells — `tools_in_process` `supported`, `mcp_servers` `unsupported` — are both settled. |
| `midconversation_system` | modelpass's limitation, not the vendor's: `RunRequest.system_blocks` hoists every system message into `instructions=`. The Responses input array could carry one in place; the per-message split in modelpass is the missing half. |

The live file is `tests/live/test_openai_api_live.py` — marker `live`, deselected
by default, gated on `SUBPASS_LIVE_TESTS=1` **and** on
`MODELPASS_LIVE_OPENAI_API_KEY` (a variable of its own, so merely having a key on
the machine never starts a spend). It drives four calls: one short chat, one tool
round trip, one structured output against a schema that is *not* already strict,
and one reasoning-effort call that asks for a summary.

#### Decisions on `openai-api` (2026-12-15)

Status: **landed and live-verified on 2026-12-15.**

`bridge.decide()` on an `openai-api` connection sends one `POST /v1/decisions`,
OpenAI's Decisions API, read from the vendor's "Create a decision" reference and
Decisions guide on 2026-12-15. The contract is §1.5d; what is particular to this
runtime:

* **It runs on `gpt-6-luna`**, which the reference states is the only supported
  model, unless the call passes `model=`. It does not use the connection's own
  `model`: that is the connection's chat model, and a decision sent to it would
  be refused. The receipt's model line and the run log name the model that ran.
* **The pinned SDK has no typed resource for it.** `openai` 2.32.0 has no
  `client.decisions` (read 2026-12-15); the guide's `client.decisions.create`
  belongs to a later release. The request goes through the same client's
  generic `post("/decisions", ...)`, so it carries what every chat request on
  this runtime carries: the connection's explicit key, its base URL, no retry,
  nothing ambient. A test drives the real client over a mock transport to hold
  that, and another fails when the installed SDK gains the resource.
* **The mapping.**

  | modelpass | `POST /v1/decisions` |
  | --- | --- |
  | `YesNo(instructions, yes, no)` | `{"type": "predicate", "name", "instructions"}` |
  | `Choice(instructions, options)` | `{"type": "choice", "name", "instructions", "choices": [{"value", "description"?}]}` |
  | `Score(instructions, levels)` | `{"type": "score", "name", "instructions", "levels": [{"label"}]}` |
  | a string `state` | `input`, as written |
  | a JSON object, or an array of objects | one user message holding an `input_json` part |
  | any other array | its compact JSON text |

* **Two places the mapping writes something the caller did not, both on the
  receipt.** The API has no field for what counts as yes or no, so a `YesNo`'s
  `yes` / `no` descriptions are appended to its instructions on `Yes means:` /
  `No means:` lines. And an array that is not all objects has no `input_json`
  shape (an array at the top of `input` means a list of messages), so it is
  sent as JSON text.
* **Answers are read by position and checked by name.** The API answers in
  question order and echoes each name. An answer out of place, of the wrong
  type, for a choice that was not offered, or without one probability per
  option or level, ends the run `error`. A `refusal` is none of those: it
  becomes a `RefusedAnswer` and the run is `ok`.
* **Usage.** `input_tokens_details.cached_tokens` and `.cache_write_tokens` are
  both subtracted from `input_tokens` and reported beside it, as `TokenUsage`
  counts them. That both sit inside `input_tokens` is read from the field
  names; it has not been observed on a cached call.
* **At most 400 questions** per call, refused before the preflight.
* **Not sent:** images, message history, tool calls, `prompt_cache_key`,
  `prompt_cache_options`, `safety_identifier`. `openai-compatible` does not
  inherit the path: its `decisions` cell is a checked `unsupported`.

The live file is `tests/live/test_openai_decisions_live.py`: marker `live`,
gated on `SUBPASS_LIVE_TESTS=1` **and** `MODELPASS_LIVE_OPENAI_API_KEY`. Two
calls: one yes/no question, and one with all three question types over a
JSON-object state.

**Live record, 2026-12-15** (owner-instructed): both tests green. `gpt-6-luna`
answered a `Score`, a `Choice` and a `YesNo` carrying yes/no descriptions, over
a JSON-object state sent as `input_json`, all three under the caller's names
with each set of probabilities summing to 1, for 456 input tokens and 0 output.
So the generic `post` path, the appended descriptions and `input_json` are all
accepted by the real endpoint. Not driven live: a refusal, an error response, a
rate limit, an array state, and a cached call (the usage mapping's subtraction
is still unobserved).

### 2.0c `openai-compatible` — one shape, many endpoints, one drive each (ticket 1.10, 2026-09-13)

Status: **adapter landed; every capability cell is a question about *your*
endpoint until you answer it.** Install it with the same `openai-api` extra
(`pip install "modelpass[openai-api]"`): it is the same `openai` HTTP client
pointed at somebody else's server, and a second extra would install one wheel
under two names.

```bash
# A local Ollama, which authenticates nobody.
modelpass connect compatible --base-url http://localhost:11434/v1 --model llama3.1
modelpass verify compatible-api        # <- the step this runtime cannot skip
```

```python
bridge.chat(connection="compatible-api", message="...")            # after verify
bridge.chat(connection="compatible-api", message="...", tools=[t]) # if verify said so
bridge.chat(connection="compatible-api", message="...", schema=s)  # if verify said so
```

**It speaks Chat Completions, and the reason is the opposite of `openai-api`'s.**
The short version is that §2.0b asked *which surface says more* and this section asks
*which surface is actually implemented by the thing behind the URL*. Ollama, LM
Studio, vLLM, llama.cpp, a LiteLLM proxy and OpenRouter all implement
`POST /v1/chat/completions`; Responses is OpenAI's and a minority of the rest.
An adapter defaulting to Responses would 404 against the commonest case.

**Responses is selectable per connection**: `options={"wire": "responses"}` runs
§2.0b's code path unchanged — the adapter is a subclass of `OpenAIAPIAdapter` and
that branch is one `super().run()`. Use it against a gateway that implements
Responses; drop it if the call 404s. The option says which of modelpass's paths
runs and claims nothing about the endpoint, so `support_for()` returns "no
opinion" for it.

**Three things that differ from every other runtime.**

* **A connection may declare no credential.** `credentialRef = "none"` — a
  credential kind accepted here and refused everywhere else — says the endpoint
  authenticates nobody, which is the plain truth about a local box. The receipt
  says so in those words, and the client is still constructed explicitly with a
  visible placeholder in the `api_key=` slot the SDK requires. `env:` and
  `secret:` work exactly as they do elsewhere, and a proxy or gateway will want
  one. `modelpass connect compatible` with no key flags writes this shape.
* **Usage may simply not arrive.** `stream_options={"include_usage": True}` is
  sent on every call, and a server is free to ignore it. Where none comes back
  the adapter emits **no usage event at all** rather than a zeroed one: "nobody
  told us" and "this run cost nothing" are different claims and only one is true.
* **`top_k` is dropped and named.** It is in neither of `openai` 2.32.0's create
  signatures; the servers that take one disagree about where it goes (Ollama in
  its own options block, vLLM at the top level). modelpass will not guess an
  `extra_body` key that would ride along on every endpoint that does not take
  one. `temperature`, `top_p` and `max_output_tokens` are sent —
  `max_output_tokens` as **`max_tokens`**, the spelling every compatible server
  has implemented since the beginning.

**Structured output is where endpoints differ most.** `response_format:
{"type": "json_schema", ...}` is the least widely implemented thing this adapter
sends. A server that refuses it raises `StructuredOutputRejected` — a
`CapabilityNotSupported` subclass, so a consumer already matching that name
catches it — whose message says what to try. modelpass deliberately does **not**
fall back to `response_format: {"type": "json_object"}`: that constrains the
answer to be JSON without constraining it to be your schema, and delivering
unvalidated JSON where a schema was asked for is the silent downgrade D13 exists
to refuse.

#### `modelpass verify` — the per-install drive

**`openai-compatible` is `unverified` by construction, so an unverified
connection cannot chat.** `bridge.chat()` refuses with a capability error naming
`modelpass verify`. That is the tri-state working, not a gap: the alternative is
modelpass claiming an arbitrary URL can hold a conversation because its scheme
parsed.

`modelpass verify <connection>` is the answer, and it is the only command in
modelpass that spends in order to learn something — it says so before it does.
Four steps in increasing order of cost:

| Step | What it costs | What it decides |
| --- | --- | --- |
| `models.list()` | nothing | is anything there, and what does it serve. A failure here ends the drive and **writes nothing**: a record saying "driven, and it can do nothing" about a box that was switched off is the worst lie this file could hold |
| one short chat | ~60 tokens | `chat`, `streaming`, `incremental_text`, `usage_tokens` |
| one tool round trip | ~2 rounds | `tools_in_process` |
| one structured-output call | ~60 tokens | `structured_output` — and `False` on a rejection, which is a *finding* |

The verdicts are written to the connection under the additive store key
`verifiedCapabilities` (store policy 0.1: an older build preserves it verbatim
and reports it rather than dropping the evidence):

```toml
[connections.compatible-api.verifiedCapabilities]
supported = ["chat", "incremental_text", "streaming", "tools_in_process", "usage_tokens"]
unsupported = ["structured_output"]
checkedAt = "2026-09-13T18:51:00+00:00"
models = ["llama3.1", "qwen2.5"]
```

`Bridge.registry_for(connection)` folds them into a registry **copy** through
`CapabilityRegistry.refine()` — the hook D6 has carried since Anthropic's init
array and which had exactly one caller until now. `STATIC_TABLE` is never
touched. Two installs of this runtime can legitimately disagree about every cell;
if a drive passes against your Ollama and fails against a colleague's LM Studio,
both runs were correct.

**What the drive deliberately does not decide**, and the line is 1.6's line
between "checked" and "looked right": `interim_usage` (one short call cannot tell
usage-during from usage-at-the-end), `thinking` (a server that emitted no
reasoning on one prompt has not been shown unable to), and the two sampling cells
(a server that accepted `temperature` has not shown that it applied it). Those
stay where the static table left them, and the `verify` output says so.

The live file is `tests/live/test_openai_compatible_live.py` — marker `live`,
deselected by default, gated on `SUBPASS_LIVE_TESTS=1` **and** on
`MODELPASS_LIVE_COMPATIBLE_BASE_URL` (naming the endpoint is the consent, the way
a key variable is on the metered files) plus `MODELPASS_LIVE_COMPATIBLE_MODEL`.
It spends nothing but electricity against a local Ollama, and a green run moves
nothing in the shared table — by design.

### 2.0d `google-api` — the fourth vendor, and the last one (ticket 1.11, 2026-09-13)

Status: **adapter landed; `thinking` pending owner drive.** Install it with the
`google-api` extra (`pip install "modelpass[google-api]"`, which pins
`google-genai>=1,<2`; the adapter was written against **1.73.1**). That is
`google-genai`, the current SDK — never the retired `google-generativeai`. There
is no `google` extra beside it, because the two Google *subscription* runtimes
have no adapter at all; §2.1 is why that asymmetry is the decision rather than an
oversight, and this ticket changed nothing about it.

```bash
modelpass connect google --api-key-stdin       # writes a google-api connection
```

```python
bridge.chat(connection="gemini-api", message="...")            # streams
bridge.chat(connection="gemini-api", message="...", tools=[t]) # loop runs in the adapter
bridge.chat(connection="gemini-api", message="...", schema=s)  # native json schema
```

**What is the same as the three before it, deliberately.** The event vocabulary,
the tool loop's three rules (no turn cap, a raising handler becomes a failed tool
result, cancellation checked on every stream event and before each handler), the
receipt fields, the session refusals, and the credential handling — an explicit
`api_key=` from the connection. That last one matters more here than anywhere else: `genai.Client()`
discovers **two** ambient names, `GEMINI_API_KEY` *and* `GOOGLE_API_KEY`, so an
adapter that let the SDK find its own key would have two ways to bill an account
nobody named. `tests/test_adapter_google_api.py` is the same file, section by
section, as `tests/test_adapter_openai_api.py`.

**Where this vendor differs, and where each difference lands.**

* **The stream is a sequence of whole responses, not typed events.**
  `models.generate_content_stream(...)` yields `GenerateContentResponse` chunks
  carrying whatever parts have arrived; there is no `type` string to match on, so
  the mapping reads *parts*. Anything without a word in the vocabulary becomes a
  vendor event named `part.<field>` rather than `stream.<type>`.
* **A thought is a flag on a text part.** `Part.thought` is a boolean and the
  thought itself arrives in the ordinary `text` field — so a reader that ignores
  the flag streams the model's private reasoning into the answer a user reads.
  modelpass separates them: a thought part becomes a `ThinkingEvent`, is never a
  `text_delta`, and is never the text a schema is validated against.
* **A user turn can carry a PDF** (2026-11-04). A `DocumentBlock` in `message=`
  or in a user turn of `history=` makes that turn's `parts` a list in the
  caller's order: `{"inline_data": {"data": <bytes>, "mime_type":
  "application/pdf"}}` beside `{"text": ...}`. A turn with no document keeps its
  single text part. The block's `title` is not sent: `google-genai` 1.73.1 raises
  on `Blob.display_name` for the Gemini API. A `cache_control` marker is dropped
  and named on the receipt, like any other breakpoint on this row. The cell
  rests on offline evidence: no live call has been made (§2.2a).
* **The assistant turn is called `model`.** A conversation sent with
  `role="assistant"` is not one this API understands.
* **Tool results are `function_response` parts in a `user` turn**, sent after the
  model's own turn is replayed verbatim — `thought_signature` included, for the
  same reason `openai-api` replays reasoning items. `FunctionCall.args` arrives
  already parsed (no JSON string to decode) and `FunctionCall.id` is optional and
  usually absent, so modelpass falls back to the function's name as the event id.
  Parallel calls are answered in **one** user turn.
* **Usage arithmetic, and this is the mapping worth reading.**
  `prompt_token_count` includes the cached content, so the adapter **subtracts**
  `cached_content_token_count` from it — the same correction `openai-api` makes.
  And `thoughts_token_count` is reported *beside* `candidates_token_count` rather
  than inside it (the SDK documents `total_token_count` as the sum of the four),
  so the adapter **adds** it into `output_tokens`: on every other runtime the
  thinking tokens are already inside the vendor's own output count, and leaving
  them out here would make a Gemini run's `output_tokens` mean something narrower
  than everyone else's. The result is that `TokenUsage.total_tokens` equals the
  vendor's own total. `cache_write_tokens` is always `0`.
* **`top_k` is accepted**, which neither OpenAI runtime does. It is a
  `GenerateContentConfig` field, it is sent, and nothing is dropped.
* **The reasoning dial becomes a *level*, never a budget.**
  `ThinkingConfig.thinking_level` is `MINIMAL | LOW | MEDIUM | HIGH` and
  modelpass's dial is `low | medium | high`, so the three positions map onto three
  of the vendor's own named values with nothing invented in between.
  `thinking_budget` — the other field — is a token count whose allowed range the
  SDK documents as *model dependent*, and ticket 1.7 refused to invent one of
  those for Anthropic. modelpass sends none, and that is the recorded decision.
* **Thoughts are opt-in.** `options={"include_thoughts": True}` fills
  `thinking_config.include_thoughts`. modelpass does not ask on its own, because
  thought output is billed output nobody requested — 1.9's `reasoning_summary`
  decision in this vendor's spelling.
* **Structured output needs no rewrite.** `response_mime_type:
  "application/json"` plus `response_json_schema: <your schema>` (the mime type is
  required when a schema is sent, and `response_schema` — the vendor's own
  `Schema` object — must then be omitted). There is no `strict` flag, so an
  optional property stays optional and there is nothing to disclose, which is the
  opposite of §2.0b.
* **No `cache_control`, and Gemini's reason is its own.** Implicit caching is
  automatic and unaddressable; explicit caching is a **separate resource** —
  `client.caches.create()` returns a named object with a TTL that a later request
  references through `config.cached_content`. An Anthropic-shaped breakpoint has
  nowhere to go in either, so the system prompt is flattened into
  `config.system_instruction` with `flat_text` semantics and the drop is named on
  the receipt by the bridge's own R3 disclosure. **modelpass does not create
  cached-content objects**: doing so would make the library the owner of a billed,
  expiring, server-side resource nobody asked it to create. That is why
  `ttl_control` is `unsupported` here for a different reason from the other rows.
* **The status code is spelled `code`.** `google.genai.errors.APIError` carries
  `code` (and `status`, the RPC name) rather than `status_code`. A 429 is still
  `quota_exhausted`, typed off the number and never matched on the message.
* **A blocked prompt arrives as a *successful* response with no candidates**, in
  `prompt_feedback.block_reason`. It is read separately from `finish_reason` and
  reported ahead of it, because a run that said `ok` there would be reporting an
  empty success.
* **Every member of the installed `FinishReason` enum is judged** (2026-11-13,
  `google-genai` 1.73.1). `LANGUAGE`, `NO_IMAGE` and `IMAGE_OTHER` fell through
  to `ok` and are `error` now. A test walks the installed enum, so a member a
  later SDK adds fails the suite instead of being waved through.
* **Parallel calls to one tool get distinct ids** (2026-11-13). `FunctionCall.id`
  is usually absent, and the fallback id on the `tool_call` and `tool_result`
  events was the tool name. The first call keeps the name; later ones are
  `name#2`, `name#3`, counted across the run. A vendor id is used unchanged.

**The open cells, and the one that matters.**

| Cell | Why it is still `unverified` |
| --- | --- |
| `thinking` | **The one a live drive moves.** Half is checked: `Part.thought` is typed, and the adapter separates thoughts from the answer. The half a fake cannot supply is whether one ever arrives — thoughts are emitted only when asked for and only by a model that thinks. `tests/live/test_google_api_live.py::test_one_thinking_call` is the drive. |
| `mcp_servers` | **A cell that moved the *other* way in this ticket**, from a checked absence back to an open question — the same correction ticket 1.6 made to `anthropic-api`'s `ttl_control`. The shared "an API endpoint runs no MCP client" note is false for this vendor: `Tool.mcp_servers` is `list[McpServer]`, a per-run declaration asking Gemini to connect to a server itself. modelpass never sends it and nobody has driven it, so it is neither a yes nor a checked no. |
| `tools`, `mcp` | The *coarse* cells, about the vendor's own server-side tools (`google_search`, `code_execution`, `url_context`, `file_search`) and its MCP tool type. The adapter never sends them, so `unsupported` would be a claim about those too. The actionable cell — `tools_in_process` — is `supported`. |
| `midconversation_system` | modelpass's limitation, not the vendor's: `RunRequest.system_blocks` hoists every system message into `config.system_instruction`. |

The live file is `tests/live/test_google_api_live.py` — marker `live`, deselected
by default, gated on `SUBPASS_LIVE_TESTS=1` **and** on
`MODELPASS_LIVE_GOOGLE_API_KEY` (a variable of its own, deliberately neither of
the two names the SDK would find by itself). It drives four calls: one short chat,
one tool round trip, one structured output against a schema that is not strict,
and one thinking call that asks for thoughts.

### 2.0e `typesafe-api` -- a decision endpoint, not a chat one (2026-12-15)

Status: **adapter landed and live-verified on 2026-12-15.** Nothing to install:
there is no extra.

```bash
modelpass connect typesafe --api-key-env TYPESAFE_API_KEY --model jev-latest
```

```python
bridge.decide("typesafe-api", state, {"spam": YesNo("Is this spam?")})
```

TypeSafe's Jev is a decision model. Its API, read from the vendor's OpenAPI
document (https://api.typesafe.ai/openapi.json, version 0.2.0, on 2026-12-15),
has two operations: `GET /v1/models` and `POST /v1/systemone`. The second takes
`model`, `state` and `questions` and returns `model`, `answers` and `usage`.

**This row is the inverse of the other API rows.** Three cells are `supported`
(`decisions`, `usage_tokens`, `api_key_auth`), `cache_automatic` is
`unverified`, and every other cell is a checked `unsupported`, `chat` included:
the endpoint generates no text, so there is no conversation, stream, tool,
schema, sampling field or file channel. `chat()`, `ask()` and the session
constructors are refused on a `typesafe-api` connection, and the refusal names
`bridge.decide()`. Sentences elsewhere in this document about "the four API
runtimes" (the in-adapter tool loop, the vendor's async client, `max_retries=0`
on an SDK client) describe the four chat API runtimes and not this one.

**What modelpass sends.**

| modelpass | `POST /v1/systemone` |
| --- | --- |
| `YesNo(instructions, yes, no)` | `{"type": "noul", "instructions", "criteria": {"true", "false"}}`; `criteria` only where one was given |
| `Choice(instructions, options)` | `{"type": "choice", "instructions", "criteria": {<option>: <description or null>}}` |
| `Score(instructions, levels)` | `{"type": "score", "instructions", "criteria": [<level>, ...]}` |
| the connection's credential | `Authorization: Bearer <key>` |
| `options={"long_context": True}` | `TypeSafe-Danger-Zone-Long-Context: true` |

**What modelpass reads back.** `noul` (a probability) for a `YesNo`; `choice`,
`confidence` and `probabilities` for a `Choice`; `score`, `confidence` and
`probabilities` for a `Score`, whose keys are the level indices as strings. The
score answer's `legend` is not carried: it repeats the question. `usage` is
`input_tokens`, which the vendor bills, and `output_tokens`, which it describes
as free of charge. `model` is the id that answered, which may be a versioned id
where an alias was sent.

**What is not sent.** `box` questions and `assets` (images), which have no place
in modelpass's vocabulary until a second vendor has them, and so never the
`TypeSafe-Danger-Zone-Images` header.

**No vendor package, on purpose.** TypeSafe ships `typesafe-sdk`, and its
documentation says that client retries 429 and 529 by default. modelpass never
retries and lets nothing under it retry (section 1.5b), and the whole surface is
one JSON POST, so the adapter makes it with `http.client`: one attempt, no
redirect followed (so the bearer token goes to the named host and nowhere else),
nothing read from the environment. `TYPESAFE_API_KEY` and `TYPESAFE_API_BASE`
are ignored unless a connection names the first as its credential.

Three consequences, stated:

* **Proxy environment variables are not read** on this runtime. `http.client`
  connects to the host in the URL.
* **A model is required.** The request has no default model. A connection with
  none can be written and checked; a call against it must pass `model=`, or it
  is refused before anything is sent.
* **A cancel or a timeout closes the connection** of a request that is not
  answering. The request runs on its own thread, so the bound holds on any
  transport.

**Failures.** A non-200 is a terminal typed off the status code: 429 is
`quota_exhausted` (with the `retry-after` seconds where the header names a
number), anything else is `error` with `HTTP <status>` and the vendor's own
`detail`, shortened. A 200 whose body is not JSON, or whose answers cannot all
be read, is `error`.

**The evidence, and what it does not cover.** `tests/test_decisions.py` drives a
fake transport for the mapping and the pipeline, and a loopback server for the
default transport. The live file is `tests/live/test_typesafe_api_live.py`:
marker `live`, deselected by default, gated on `SUBPASS_LIVE_TESTS=1` **and** on
`MODELPASS_LIVE_TYPESAFE_API_KEY`. It drives three calls: one yes/no question,
one call with all three question types, and one model listing.

**Live record, 2026-12-15** (owner-instructed): all three tests green.
`jev-latest` was answered by `jev-1.14.0`. One call asking a `Score`, a `Choice`
and a `YesNo` about an unambiguous billing complaint returned all three under
the caller's names, each set of probabilities summing to 1, for 419 input and 69
output tokens, in about 0.7 seconds of wall time including connection set-up.
`GET /v1/models` listed `jev-latest`. Not driven live: a non-200 response, a
rate limit, `long_context`, and a state that is a JSON object.

None of this says
whether a decision model's answers are right for a given workload. The
independent evaluations read on 2026-12-15 were mixed by task, and a threshold
chosen on one sample missed its target on fresh data about half the time.

### 2.1 Google is excluded as a *subscription* runtime

**`google-api` is not.** The asymmetry is deliberate and is the D5 amendment of
2026-09-13: the Antigravity Additional Terms govern the *subscription*, while a
Gemini API key falls under the Google Cloud terms instead — the Additional Terms
say so themselves — and Google's own SDK cannot authenticate against the
subscription at all. Gating `google-api` would gate something nobody prohibited.
Do not "fix" the inconsistency in either direction without re-reading
[legal/google.md](legal/google.md) and the primary terms.

`GOOGLE_CLI` and `GOOGLE_SDK` exist in `src/modelpass/runtimes.py` and sit in
`EXPERIMENTAL_RUNTIMES`, the frozenset of runtimes that require an explicit
opt-in before use (D5). Requesting one raises.

**Read the scope of that exclusion precisely: it is about the *subscription*, not
about Google as a vendor and not about Gemini as a model family.** The gate is
the mechanism; the reason is the terms. What follows is the project's own
plain-language reading, **not legal advice** — Google's own terms are the only
authority and Google may change them at any time, without notice. The fuller
statement, with primary links, is [legal/google.md](legal/google.md).

The [Antigravity terms](https://antigravity.google/terms) state that using third
party software, tools or services to access the Service "is a breach of this
Agreement", with breaches grounds for suspension or termination of the account —
and the terms name a third-party tool as their example. **Re-verified against the
primary source on 2026-08-31: unchanged, still no carve-out.**

**"But Google ships an SDK — doesn't that contradict the ban?"** No, and the
resolution is that the SDK and the subscription are two different products under
two different agreements:

* The clause above lives in the Antigravity **Additional Terms**, which govern the
  **subscription** service (Google AI Pro / Ultra quota, reached by Antigravity
  OAuth). That is where the third-party-access ban applies.
* **API-key access is governed by different terms**, and the Additional Terms say
  so themselves: a Gemini Enterprise Agent Platform API key holder falls under
  the Google Cloud terms *instead of* those Additional Terms. Metered Gemini
  through an API key is an ordinary commercial product and is not implicated by
  that clause at all.
* Google's Python SDK targets **that** path — it requires `GEMINI_API_KEY` or
  Vertex ADC and **cannot authenticate against the subscription**. So the SDK's
  existence says nothing about subscription access, because the SDK cannot reach
  the subscription.

Why modelpass excludes the subscription runtime, in order:

1. **The only subscription surface would be subprocessing the `agy` CLI** — which
   is exactly the ambiguous third-party-access case. modelpass is unambiguously
   third-party software, and whether wrapping Google's own binary counts as
   "third party software ... accessing the Service" is at best unclear.
2. **The stakes are a stranger's Google account being terminated**, and that
   fails this project's bar. Ambiguity is survivable when the downside is a
   failed run; it is not when the downside is somebody else's account.
3. **Google's SDK structurally cannot use the subscription anyway**, so there is
   no second, cleaner route to build instead.

**Contrast Anthropic, which is supported precisely because it *does* have the
carve-out Google lacks**: Anthropic's terms prohibit a *specific shape* —
developers routing requests through other users' consumer credentials — while
explicitly covering individual Agent SDK use under one's own plan. The permitted
shape is written down affirmatively. Google's sentence is a blanket prohibition
with no equivalent.

The two identities stay in the codebase as gated placeholders whose capability
rows report honestly, so that **if Google ever publishes an Anthropic-style
carve-out**, the adapter work re-opens against a changed fact rather than a
changed design.

**A metered `api_key`-mode Gemini adapter is not prohibited — it is simply
unbuilt.** Nothing in the reading above stands against it; the blocker is demand,
not legality. Until one exists, use Google's metered APIs (Gemini API key, or
Vertex) under their own terms and billing, outside modelpass. What you should not
do is wire a *subscription* through community auth plugins: that pattern is the
named breach example.

### 2.2 The capability matrix

Reproduced from `STATIC_TABLE` in `src/modelpass/capabilities.py`. Query it in
code with `bridge.registry.support(runtime, capability)`; the dated evidence for
any cell is `bridge.registry.note(runtime, capability)`.

| Capability | `anthropic-sdk` | `openai-sdk` |
| --- | --- | --- |
| `chat` | supported | supported |
| `streaming` | supported | supported |
| `thinking` | supported | **supported** (summaries, not raw reasoning) |
| `usage_tokens` | supported | supported |
| `sessions_resume` | supported | supported |
| `sessions_fork` | supported | **unverified** |
| `subagents` | supported | unsupported |
| `mcp` | supported | supported |
| `tools` | supported | supported |
| `mcp_servers` | supported | **unsupported** (exec-only) |
| `tools_in_process` | supported | **supported** |
| `interim_usage` | supported | **supported** |
| `structured_output` | supported | supported |
| `incremental_text` | supported | **supported** |
| `ephemeral_multi_turn` | supported | unsupported |
| `system_prompt_replace` | supported | **supported** |
| `midconversation_system` | unsupported | unsupported |
| `sessions_list` | supported | **supported** |
| `ttl_control` | supported | unsupported |
| `cache_automatic` | **supported** | **supported** |
| `resume_carries_system_prompt` | unsupported | **supported** |
| `graceful_cancel` | supported | **unverified** |
| `subscription_auth` | supported | supported |
| `api_key_auth` | supported | supported |
| `sampling_controls` | **unsupported** | **unsupported** |
| `max_output_tokens` | **unsupported** | **unsupported** |
| `document_input` | **supported** (`image/*`, `application/pdf`, `text/plain`; current message) | **supported** (`image/*` only, current message; app-server, exec opt-out narrows it) |
| `audio_input` | **unsupported** | **supported** (app-server; exec opt-out narrows it) |
| `decisions` | **unsupported** | **unsupported** |

**The four API runtimes are not reproduced here**, because one of the four rows
is `unverified` by construction and a table of `unverified` would read as a
table.
`anthropic-api` (§2.0a), `openai-api` (§2.0b) and `google-api` (§2.0d) have
adapters and have their open cells listed in those sections.
`openai-compatible` (§2.0c) has an adapter and a row that stays `unverified` **by
construction**: its cells are filled per connection by `modelpass verify`, never
in this table. Ask the
registry — `bridge.registry.row(runtime)` and `bridge.registry.note(runtime,
capability)` — rather than this page.

`document_input` is the 2026-11-03 cell: can a call carry a whole document (a
PDF `DocumentBlock`) to the model. It is `supported` on `anthropic-api` (§2.0a),
`openai-api` (§2.0b) and `google-api` (§2.0d), **`supported` for images, PDFs
and plain text on `anthropic-sdk`** (2026-12-20 and 2026-12-21, below) **and for images
only on `openai-sdk`** (2026-12-21, below), and a **checked** `unsupported` on every
other row, `openai-compatible` included. What was checked is
modelpass's own adapters, which render content as text on those rows, so the
cell describes this library and not the vendor. A call that carries a document
to such a runtime is refused before preflight.

**On `anthropic-sdk` the channel is narrower than the cell** (images 2026-12-20,
PDFs and plain text 2026-12-21). A `DocumentBlock` in the *current* user message goes
out as the content block `anthropic-api` sends, in one streaming-input user message,
its text blocks beside it in the caller's order: `image/*` as an `image` block (no
`title`), `application/pdf` as a base64 `document`, and `text/plain` as a `document`
with a `PlainTextSourceParam` source, which must be UTF-8. A document's `title`
travels; `cache_control` does not. Earlier turns travel as one text block before it.
Every other type, text that is not UTF-8, and any file in `history` are refused on
`document_input` before preflight, each with its own message, by the adapter's
`check_documents`, which the bridge asks after the cell (and again on a failover
gate). `schema=` still goes out as `output_format`. Sessions (`send`) take text only.

**`document_input` says whether a runtime can carry a file, never which types.**
Which types a model reads is the vendor's to say, and modelpass keeps no list of
them (2026-11-04), the two subscription runtimes excepted (`anthropic-sdk` above,
`openai-sdk` below). `DocumentBlock.media_type` takes any well-formed `type/subtype`.
Each adapter picks a wire shape by family: on `anthropic-api` an `image` block for
`image/*`, a `PlainTextSourceParam` document for `text/plain` (which must be
UTF-8), and a base64 document otherwise; on `openai-api` `input_image` for
`image/*` and `input_file` otherwise; on `google-api` `inline_data` for everything.

Two things answer the type question:

* **`Bridge.input_support(connection, *, model=None)`** returns an `InputSupport`
  and spends no tokens. `anthropic-api` reports from `capabilities` on
  `models.retrieve`, and `openai-sdk` from `inputModalities` on `model/list`.
  `openai-api` and `google-api` publish nothing queryable (`openai` 2.32.0 `Model`
  and `google-genai` 1.73.1 `Model` have no such field), so `queried` is false. A
  failed query is reported in `detail`, not raised. It is advisory and never gates
  a call.
* **`DocumentRejected`**, a subclass of `CapabilityNotSupported`, is raised when a
  vendor answers HTTP 400, 413, 415 or 422 to a call carrying a file. It has
  `media_types` and `status_code` and quotes the vendor's message. It does not
  assert the file was the cause: a 400 can be about another part of the request,
  and separating them would mean matching vendor prose. Other statuses, and calls
  with no file, keep their ordinary terminal event. Not retryable.

A vendor accepting a file is not proof the model read all of it.

**On `openai-sdk` the channel is narrower than the cell too** (2026-12-21):

* **What is sent.** Each `image/*` `DocumentBlock` in the *current* user message is
  written unaltered to a private temporary folder
  (`modelpass-image-*/image-<n>.png`) and sent as a `localImage` item on
  `turn/start`, in block order beside the text. The folder is removed when the run
  ends, however it ends. The model sees the neutral path; `title` is not sent.
  `schema=` still goes out as `outputSchema`. The protocol's inline `image` item
  works as well and is not used: Codex echoes the turn's input in its
  notifications, so the picture would come back in the caller's event stream.
* **PNG, JPEG, GIF, WebP or BMP only.** Codex decodes the picture itself. One it
  cannot decode (seen with a TIFF, an SVG and a damaged PNG) is dropped, the
  model answers without it, and the turn still ends `ok` with nothing on the
  stream to say so. So the first bytes are checked, whatever `media_type` says, and
  any other format is refused before preflight. This is the one place modelpass
  keeps a list of types. It does not catch a damaged file with a good signature,
  or one over Codex's own size limit; a 60 MB BMP was read, and the limit was not
  found.
* **Refused before preflight**, each with its own message, by `check_documents`:
  every other type and an image in `history`. Codex's input types have no file
  item, so a PDF has no route through a ChatGPT subscription; the evidence is in
  §2.2a and the request is
  [openai/codex#1797](https://github.com/openai/codex/issues/1797).
* **`options={"transport": "exec"}` makes it `unsupported`** for that request.
  `codex exec --image FILE` does work, but attaches the pictures to one prompt
  string, so their place among the text is lost, and modelpass does not use it.
* **Sessions (`send`) take text only.**

`audio_input` is the 2026-12-14 cell: can a call carry an audio file (an
`AudioBlock`) to the model. It is `supported` on `openai-sdk` only, on the
default app-server transport, and a checked `unsupported` on every other row —
modelpass's own adapters have no audio channel there and refuse the block before
anything is sent. Nothing is known live about audio on `openai-api`
(`input_audio`), `google-api` or the two Anthropic runtimes, and the cells claim
nothing about those vendors. `options={"transport": "exec"}` makes it
`unsupported` for that request: exec takes one prompt string.

What `openai-sdk` does with an `AudioBlock`, and what it refuses:

* **The protocol takes a path, the block holds bytes.** Each block in the
  message being sent is written unaltered to a private temporary folder
  (`modelpass-audio-*/audio-<n>.wav`) and sent as a `localAudio` item on
  `turn/start`, in block order relative to the text. The folder is removed when
  the run ends: on success, on an error, on a cancel or an abandoned stream. The
  names are neutral because the model sees the path; `title` is not sent.
* **Current message only.** History on this transport is `thread/inject_items`
  or, when a build refuses that, a labelled text transcript. Neither has a
  driven audio shape, so audio in an earlier turn of `history=` is refused with
  `CapabilityNotSupported` rather than replayed without it.
* **Size.** Codex forwards the file as a base64 `data:` URL, and the vendor
  refused one of 59,289,682 characters against a 52,428,800-character maximum
  (2026-12-14). A block whose data URL would be longer is refused before the
  turn with `AudioTooLarge` (a `CapabilityNotSupported`, with `limit` and
  `size`). modelpass never resamples, re-encodes or trims to fit.
* **Type.** Codex learns the type from the file suffix, so a media type with no
  known suffix is refused. Only WAV has been driven (24-bit/48 kHz stereo and
  16-bit mono).
* **Records.** The receipt counts `audio` and `audio_bytes`; nothing modelpass
  writes carries the bytes; a managed conversation refuses audio.
  `InputSupport.carries_audio` says whether a connection's runtime carries it.

A route that accepts a file is not proof the model heard it.
`modelpass.hearing.check_hearing(bridge, connection, model=...)`, or
`modelpass hearing NAME --model MODEL`, sends a 12-second non-speech test sound
(rising notes, a thump alone, falling notes over the thump), asks five questions
against a strict schema and returns `passed`, `failed` or `no-audio`. **It
spends one call** and never runs unless called; the call lands in the run log.
It is a command of its own rather than part of `modelpass verify`, because the
only capability record `verify` writes (`verifiedCapabilities`) is read for
`openai-compatible` alone.

`decisions` is the 2026-12-15 cell: can this runtime answer typed questions with
probabilities and no prose, which is what `Bridge.decide` asks (§1.5d). It is
`supported` on `typesafe-api` (§2.0e), live-verified 2026-12-15, and on
`openai-api` (§2.0b, "Decisions"), live-verified the same day. It is a checked
`unsupported` on every other row in the sense `document_input` uses: modelpass's
own adapters send no decision request there, and `decide` is refused before
anything is sent. It is not a claim about the vendors. Neither Codex build on the development machine
(`codex-cli` 0.151.0 and 0.177.3, `app-server generate-json-schema`, with and
without `--experimental`, read 2026-12-15) has a method that takes typed
questions, so there is no subscription route to one.

`sampling_controls` and `max_output_tokens` are the R5 cells, added 2026-09-13
and filled by ticket 1.7 — see §2.3. `cache_automatic` is the 2026-09-21 cell —
see §1.9 for what it means and §2.4 for what moved it.

On the two agent runtimes they are **`unsupported`, as a checked absence**: no
`temperature`, `top_p`, `top_k` or output-length parameter appears anywhere in
`adapters/anthropic.py`, `adapters/openai.py` or `adapters/codex_appserver.py`,
and neither CLI protocol carries one. These are coding agents, not completions
endpoints. `anthropic-api`, `openai-api` and `google-api` are all `supported`;
`google-cli` and `google-sdk` stay `unverified` because nobody has driven them, and
`openai-compatible` stays `unverified` in this table by construction — ticket 1.10
drove its sampling row and what a given endpoint accepts is still a per-install answer.

A runtime-level `supported` means **the field exists on that runtime's wire
protocol** and never "your model will honour it". That second question is per
model, and it is answered by the receipt rather than by the table.

Two readings of that table that are easy to get wrong:

* **`resume_carries_system_prompt` inverts.** `unsupported` on Anthropic is not a
  deficiency — it is why `resume_chat(system_prompt=...)` is *required* there and
  *refused* on Codex. See §1.3.
* **Several `openai-sdk` rows are transport-dependent, and on 2026-08-31 they
  moved.** The cells describe the **default** transport, and the default became
  `codex app-server` that day. Six moved up — `thinking`, `tools_in_process`,
  `interim_usage`, `incremental_text`, `system_prompt_replace`, `sessions_list`
  — and **one moved down**: `mcp_servers`, which is a `codex exec` capability
  with no driven equivalent on the new default. None of that was new evidence
  about the vendor; it is the same 2026-08-31 evidence (§3.2) read against a
  different default, which is exactly why the rule is that **a row and the
  default flip together, in the same commit** — that commit *is* the
  re-verification, because it is the commit in which a cell becomes true (or
  false) of a caller who selects nothing.
* **`interim_usage` is the one with teeth.** `thread/tokenUsage/updated` arrives
  after each model response, mid-turn, so a `stopAtTokens` on Codex is now a real
  circuit breaker rather than a post-hoc report. If you chose a Codex ceiling
  while it could never fire, re-read the number ([guards.md](guards.md)).
* **`thinking` carries its caveat inside the yes.** What arrives is the reasoning
  *summary* stream; raw `item/reasoning/textDelta` did not fire even at
  `effort: "high"` with `summary: "auto"`. Promising your users "the model's
  reasoning" would overstate what the wire carries.
* **The cell is not the gate.** The registry answers *what can I rely on by
  default*, which is what `find()` and `registry.support()` are for;
  `bridge.chat()`, the session constructors and `list_sessions()` ask the adapter
  whether *this request* will work. Since the flip that hook answers by
  **narrowing**: `options={"transport": "exec"}` makes the six cells above false
  for that request and `mcp_servers` true, which is the mirror of what it did
  before. A caller who opted out gets a refusal naming the default they opted out
  of. The migration is recorded in
  the 2026-08-31 transport migration (recorded internally, not published).

Cells the README elaborates on with the consequences for what you can promise
your users — built-in tools, interim usage as a circuit breaker vs a report, the
structured-output schema subset — are in
[../README.md#capabilities-per-runtime](../README.md).

---

### 2.2a Where the cells came from: the verification record

No cell in this document moved on a reading of the vendor's marketing. Each one
was moved by a dated pass against an artifact — the installed SDK's own typed
surface, the shipped binary, the vendor's primary documentation — or by a live
drive that cost real allowance, and the evidence was recorded at the time.

The write-ups themselves are kept beside the code and not published: they quote
private consumer repositories, unshipped work and one machine's environment.
What follows is the part that supports a claim you can act on — **what was
checked, against which build, on what date, and the measurement the cell rests
on.** The per-cell version of the same thing is
`bridge.registry.note(runtime, capability)`, which is machine-readable and
travels with the install.

| Date | Pass | Against | What it settled |
| --- | --- | --- | --- |
| 2026-08-15 | Twelve fields per vendor | Primary vendor documentation | The static table's first fill, the three auth-mode traps, and why Google is not a subscription runtime |
| 2026-08-16 | Claude Agent SDK re-read | `claude-agent-sdk` 0.2.139 / Claude Code 2.1.63, installed | The env-scrub deviation, `graceful_cancel`, `RateLimitEvent`, `apiKeySource` |
| 2026-08-16 | Codex cancellation, driven live | `codex-cli` 0.117.0, ChatGPT login | `graceful_cancel: unsupported` on `openai-sdk`, and what a killed run leaves behind |
| 2026-08-16 | MCP and custom tools | Both installed artifacts, plus token-free live `codex mcp` runs | `mcp_servers` and `tools_in_process` on both runtimes |
| 2026-08-17 | Structured output, driven live | Both runtimes, on real logins | `structured_output` on both, and the schema subset they disagree about |
| 2026-08-30 | `command_execution` captured live | `codex exec --json` | The item's real field names, the fourth `status`, and one bug |
| 2026-08-31 | App-server transport, driven live | `codex` 0.151.0-alpha.7.1 | `system_prompt_replace`, the tool-belt switch, and the six cells the default flip moved (§3.2) |
| 2026-09-13 | The four API runtimes | `anthropic` 0.97.0, `openai` 2.32.0, `google-genai` 1.73.1, typed surfaces | §2.0a–§2.0d, including every cell those sections leave open |
| 2026-09-21 | `cache_automatic` | `openai` 2.32.0 typed surface; two recorded captures already in the tree | The one new cell, on three rows; five rows left `unverified` (§2.4) |
| 2026-11-03 | `document_input` | `anthropic` 0.97.0 typed surface (`DocumentBlockParam`, `Base64PDFSourceParam`), installed; `tests/test_document_blocks.py::test_anthropic_api_sends_the_document_block_with_its_cache_control_in_order` against a fake client | `supported` on `anthropic-api`; a checked `unsupported` on the other seven rows, which render content as text and refuse a document before preflight. Live half: `tests/live/test_anthropic_api_live.py::test_one_pdf_document_question`, owner-run |
| 2026-11-04 | `document_input` | `openai` 2.32.0 (`ResponseInputFileParam`) and `google-genai` 1.73.1 (`Part`, `Blob`) typed surfaces, installed; `tests/test_document_blocks_api.py`, with no client involved | `supported` on `openai-api` and `google-api`, offline evidence only. No live test exists for either yet |
| 2026-11-04 | `input_support` | `anthropic` 0.97.0 (`ModelInfo.capabilities`, `ModelCapabilities`); `openai-codex` 0.154.0 generated `Model.input_modalities`; `model/list` driven live on codex 0.154.0, token-free, every listed model answering `['text', 'image']`; `openai` 2.32.0 and `google-genai` 1.73.1 `Model`, which have no such field; `tests/test_document_blocks_api.py` | Query on two rows, send-time refusal on the other two. No file has been sent to any vendor yet |
| 2026-12-14 | `audio_input` | `codex app-server generate-json-schema` from `codex-cli` 0.177.3 (the Codex desktop app's program, OpenAI.Codex 26.1209.4107.0): `UserInput` in `v2/TurnStartParams.json` has `audio` (`url` or `fileId`) and `localAudio` (`path`), without `--experimental` (excerpt: `tests/fixtures/appserver/user-input-schema-0.177.3-2026-12-14.json`). Driven live the same day on that build, connection `openai-sub`, model `gpt-6.3-astra`, through a monkeypatched turn input: a non-speech test sound, music passages, two to five clips in one turn and a whole 3:51 song were described correctly; 24-bit/48 kHz stereo and 16-bit mono WAV both worked; `outputSchema` worked beside audio; about 500-800 input tokens for 8-27 s, about 5,000 for 3:51; a 59,289,682-character data URL was refused against a 52,428,800 maximum. `tests/test_audio_blocks.py` holds the shipped code against the schema excerpt and a scripted app-server | `supported` on `openai-sdk` (app-server), on a surface the vendor ships but does not document; a checked `unsupported` on the other seven rows. The shipped code has not been driven live yet: `tests/live/test_hearing_live.py`, owner-run |
| 2026-12-15 | `decisions` and the `typesafe-api` row | TypeSafe's OpenAPI document, https://api.typesafe.ai/openapi.json, version 0.2.0 (`SystemOneRequest`, `NoulQuestion`, `ChoiceQuestion`, `ScoreQuestion`, their answers, `Usage`, the HTTP bearer scheme); `tests/test_decisions.py` against a fake transport and a loopback server. For the other rows: `codex app-server generate-json-schema` from `codex-cli` 0.151.0 and 0.177.3, with and without `--experimental`, which list no method taking typed questions | `decisions`, `usage_tokens` and `api_key_auth` `supported` on `typesafe-api`, and live-verified the same day by `tests/live/test_typesafe_api_live.py` (three tests green, answered by `jev-1.14.0`, 419 input tokens for a three-question call); `cache_automatic` `unverified` there and every other cell a checked `unsupported` |
| 2026-12-15 | `decisions` on `openai-api` | OpenAI's "Create a decision" reference (developers.openai.com/api/reference/resources/decisions/methods/create) and Decisions guide; `openai` 2.32.0, installed, which has no `client.decisions` and does have a generic `post`; `tests/test_decisions_openai.py` against a fake client and against the real client over an `httpx.MockTransport` | `supported` on `openai-api`, sent through `client.post("/decisions")`, and live-verified the same day by `tests/live/test_openai_decisions_live.py` (both tests green, `gpt-6-luna`, 456 input tokens for a three-question call over an `input_json` state); a checked `unsupported` on the other seven rows. That `input_tokens` includes the cached and cache-write counts is read from the field names, and no cached call has been observed |
| 2026-12-20 | `document_input` on `anthropic-sdk` | `claude_agent_sdk` 0.2.180, installed (`ClaudeSDKClient.query` writes each dict of an `AsyncIterable` prompt to the CLI's stdin as one stream-json line); driven with the SDK directly on Claude Code CLI 2.1.353 under a claude.ai login (an `image` block answered about the picture, a second turn kept it, `output_format` worked beside two screenshots); `tests/test_sdk_images.py` against a stand-in client | `supported` for `image/*` in the current user message only; PDFs, other types and images in history refused before preflight. Live-verified through modelpass the same day by `tests/live/test_sdk_images_live.py` (both tests green, `haiku`: plain answered "Red", with a schema `{'colour': 'Red'}`, both runs in the run log as `subscription`). Not driven: a vendor refusal of an image. Sessions unchanged |
| 2026-11-04 | `document_input` on `openai-sdk` | `UserInput` and `ContentItem` in `codex-rs/protocol` on `openai/codex` main (latest release `rust-v0.166.0`); the `codex` 0.154.0 binary, which contains no `input_file` string; a third-party report on `openai/codex#1797` that `thread/inject_items` rejects `input_file` locally | Stays a checked `unsupported`. The route is closed in the Codex client. Revisit when `#1797` lands. (Images moved on 2026-12-21, next row; this still holds for every other type) |
| 2026-12-21 | `document_input` on `openai-sdk` | `codex app-server generate-json-schema` from `codex-cli` 0.179.0-alpha.5.1 (the Codex desktop app's program, OpenAI.Codex 26.1215.5372.0): `UserInput` is identical to the 0.177.3 excerpt in `tests/fixtures/appserver/`, with `image` (`url` or `fileId`) and `localImage` (`path`), without `--experimental`. Driven live the same day on that build under a ChatGPT login, model `gpt-6.2-sol`: a 64 by 64 red square was answered "Red" as an inline `image`, as `localImage`, and through `codex exec --image`; JPEG, GIF, WebP, BMP and a 60 MB BMP were read; a TIFF, an SVG and a damaged PNG were dropped and the turn still ended `ok`. `model/list` reports `image` for all 13 models. `tests/test_codex_images.py` holds the shipped code against the schema excerpt and a scripted app-server | `supported` for `image/*` in the current user message only, on the app-server transport; PDFs, other types, images in history and image formats Codex does not decode refused before preflight. Live-verified through modelpass the same day by `tests/live/test_codex_images_live.py` (both tests green, `gpt-6.2-sol`: plain answered "Red", 7,812 input tokens; with a schema `{'colour': 'red'}`, 7,846; both runs in the run log as `subscription`). Not driven: a vendor refusal of the picture itself. Sessions unchanged |
| 2026-12-21 | `application/pdf` and `text/plain` on `anthropic-sdk` | `claude_agent_sdk` 0.2.180 on Claude Code CLI 2.1.353 under a claude.ai login, driven with the SDK directly on `haiku`: a one-page PDF (base64 `document`) and a text document (`text` source) were each answered from; `tests/test_sdk_images.py` against a stand-in client | `supported` for both in the current user message, beside images; other types, text that is not UTF-8 and files in history refused before preflight. Live-verified through modelpass the same day by `tests/live/test_sdk_images_live.py` (the five document tests green, `haiku`, each run in the run log as `subscription`): a PDF answered "WALNUT" and, with a schema, `{'code_word': 'WALNUT'}`; a text document answered "PELICAN"; a PDF's `title` was given back though the page does not show it; a PDF, a text document and an image in one message were all answered from. Not driven: a long or scanned PDF, a title on a text document, a vendor refusal. Sessions unchanged |

A code review on 2026-11-13 changed behaviour on every runtime and moved no cell.
What it read: `claude-agent-sdk` 0.2.180's transport (the child environment is
still `{**os.environ, **options.env}`, and `ClaudeSDKClient` takes a
`transport`); `anthropic` 0.97.0 over a mock transport (a stream closed before
`message_delta` leaves `stop_reason` as `None`); `google-genai` 1.73.1's
`FinishReason` enum and its retry default; the real `anthropic`, `openai` and
`google-genai` clients against a mock transport and a silent loopback server, on
Windows. Nothing was driven against a vendor or a real Codex server, and the
POSIX process-group kill was not run.

#### The auth-mode findings, which are the reason this library exists

**Anthropic fails *toward* metered.** Subscription OAuth from `/login` resolves
**last** in Claude Code's credential precedence, below cloud-provider variables,
`ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_API_KEY`, `apiKeyHelper` and
`CLAUDE_CODE_OAUTH_TOKEN` (2026-08-15). A stray API key in the environment
therefore wins silently and moves the run onto metered billing. Declining to set
a key is not enough; the adapter has to remove one.

**And it cannot remove one through the SDK.** Read off
`claude-agent-sdk` 0.2.139's own transport on 2026-08-16:
`ClaudeAgentOptions.env` is merged **on top of** a full `os.environ` snapshot, so
it can only add. That is why `adapters/anthropic.py` removes the planned names
from `os.environ` itself for the duration of the spawn, under a module lock,
restoring them in a `finally` — and why it recomputes them against the live
environment rather than trusting the plan. Setting a name to `""` was rejected:
an empty `ANTHROPIC_API_KEY` still occupies its precedence slot and
authenticates as an empty key. The residual risk is stated rather than hidden —
another thread mutating `os.environ` during the spawn window is a race this
design cannot close.

"The duration of the spawn" was wider than it sounds until 2026-11-13: the scrub
wrapped `ClaudeSDKClient.connect()`, which goes on to the initialize handshake,
up to a minute on a slow start. It now covers the transport's own `connect()`
only, which starts the child, and is released before the handshake (§3.1). The
merge was re-read on 0.2.180 and is unchanged.

**OpenAI fails toward metered too**, for a different reason: the SDK injects
`CODEX_API_KEY` into the CLI environment and the vendor's own CI guidance
recommends setting it. Hence `forced_login_method` pinned to ChatGPT, plus the
scrub. **Google fails closed** — an unauthenticated headless run exits with an
authentication error rather than hanging.

**The runtime's own statement is better than any of it.** The Anthropic init
`SystemMessage` carries `apiKeySource`, which reads `"none"` under subscription
OAuth (observed 2026-08-16). The adapter cross-checks it mid-run and raises
`AuthModeMismatch` rather than inferring the billing mode beforehand. Two
related shapes from the same read: `is_error` is **not** implied by `subtype` —
a 401 arrives as `subtype='success'`, `is_error=True`, `api_error_status=401`,
so a mapper trusting `subtype` reports a failed run as a success — and the SDK
raises a bare `Exception` *after* yielding the error `ResultMessage`, which the
adapter swallows in favour of the result it already has.

#### Cancellation, and what a killed Codex run leaves behind

`ClaudeSDKClient.interrupt()` exists, which is the whole of
`graceful_cancel: supported` on `anthropic-sdk`. On `openai-sdk` there is no
documented cancel, so it was driven: `codex-cli` 0.117.0 under ChatGPT auth,
cancellation by hard process-tree kill, which is the floor Windows leaves (there
is no graceful SIGTERM). Findings, 2026-08-16:

* **No terminal event of any kind is emitted.** The stream ends after
  `thread.started` + `turn.started`, so the adapter synthesizes its own
  `canceled` terminal. This is why the cell is `unsupported` rather than
  `unverified`: it is a checked absence.
* **A thread is durable only after its first turn completes.** Killed during a
  thread's first turn, the whole thread is lost — no rollout is written and
  `codex exec resume <id>` fails with `no rollout found`. Killed during a later
  turn, the thread survives and resumes cleanly, and the in-flight turn
  (including the user message that started it) vanishes without trace.
* **Only a hard kill loses data.** A turn that failed with a server-side model
  error still wrote its rollout.
* **Whether the killed turn was billed is unknowable locally.** The generation
  was in flight server-side; assume tokens may still have been drawn.
* **The harness overhead is real and large.** A baseline "reply OK" run reported
  `input_tokens: 51618, output_tokens: 16` — roughly 50k tokens of harness
  prefix per `exec` invocation, which a stateless call pays every time. Read any
  token guard on this runtime against that number, not against your prompt.
* **Error payloads are JSON-encoded strings inside `error.message`**, so a
  status code needs a second parse. The same double-encoding shows up in the
  schema rejections below.

#### Tools and MCP

On `anthropic-sdk` (installed package, 2026-08-16): `mcp_servers` takes stdio,
SSE, HTTP and in-process SDK server configs; `@tool` + `create_sdk_mcp_server`
register caller functions in-process, which is `tools_in_process: supported`.
Two details the adapter depends on — `tools=[]` is the documented "remove every
built-in" switch and the transport really passes an empty list through
(`if self._options.tools is not None:` → `--tools ""`, so a falsy check there
would have left every built-in on); and `max_turns` counts **agentic** turns, so
`max_turns=1` forbids a tool result from ever coming back. `ToolResultBlock`
arrives in `UserMessage.content`, not in the assistant message.

On `openai-sdk`, per-run MCP declaration works — `-c
'mcp_servers.<name>={command=…}'` was driven token-free through `codex mcp list`
— but **`-c` merges, it does not replace**: assigning an empty table leaves the
user's configured servers in place, while a per-server `enabled=false` does
disable one. So exclusivity is enforced by enumerate-and-disable
(`codex mcp list --json`, then one `enabled=false` per configured server),
failing closed if enumeration fails. Relocating `CODEX_HOME` to an empty config
directory would isolate it and would also orphan `auth.json`, breaking the
subscription login.

`tools_in_process` is `unsupported` on `openai-sdk` as a **checked absence** for
the default transport: `codex exec` is an MCP client and a subprocess, with no
equivalent of `create_sdk_mcp_server`. The app-server transport does register
caller functions natively (`ThreadStartParams.dynamicTools`, an `item/tool/call`
request, a `{contentItems, success}` response — driven live 2026-08-31 and
captured at `tests/fixtures/appserver/live-capture-2026-08-31.jsonl`), and the
cell describes the default.

**A lesson worth keeping, because the record carried the wrong conclusion for
fifteen days.** "Codex has no `tools=[]`" is true; "so the toolbelt cannot be
switched off" does not follow, because Codex has a *config* layer. Six `-c` keys
(`features.shell_tool`, `features.view_image`, `features.browser_use`,
`features.image_generation`, `features.apps`, `web_search`) switch it off:
measured on app-server 2026-08-31, an otherwise identical bare call went from
**15,890 to 10,269 prompt tokens**, 5,621 removed, with the caller's own
`dynamicTools` unaffected. "The vendor has no parameter for X" is not "X is not
achievable" until the config layer has been checked too.

`command_execution` was captured live on 2026-08-30 — field names confirmed on
both `item.started` and `item.completed`, with no others, and a fourth `status`
nobody had documented: **`declined`**, emitted when the Windows sandbox refuses a
command. The bug it exposed is why the fixture is committed
(`tests/fixtures/tools/openai-command-execution-2026-08-30.jsonl`): the mapper
derived `is_error` from `status == "failed"` and a non-zero `exit_code`, so a
declined command reached `is_error=True` only incidentally, through its
`exit_code` of `-1`. A declined item with `exit_code: null` would have been
reported to the caller as a **success**, carrying the sandbox's refusal text as
its output. `mcp_tool_call`'s field shapes have still never been observed, and
the adapter falls back to `vendor_event` whenever expected keys are absent.

#### Structured output, and the subset the two runtimes disagree about

Driven live on both runtimes on 2026-08-17, on real logins, for five tiny runs —
three of which were schema rejections that land at request validation, before any
generation, and therefore cost nothing at all. Sanitized captures are committed
under `tests/fixtures/structured_output/` and are what the offline mapping tests
run against.

**Both runtimes have a native mechanism**, so modelpass builds no submission tool
by hand. On `anthropic-sdk` it is `ClaudeAgentOptions.output_format` →
`--json-schema`, and the answer arrives on `ResultMessage.structured_output`
already parsed. Three things that run settled and would otherwise have been
guesses: the **loose** schema form is accepted (an optional property absent from
`required`, no `additionalProperties` anywhere); `max_turns=1` does not need to
move, because the submission round trip comes back as `num_turns: 2` with
`terminal_reason: "completed"` rather than `"max_turns"`; and `tools=[]` does
not switch it off, because the runtime injects its own `StructuredOutput` tool
regardless. Mechanically it *is* a tool call, which is why the adapter routes
both blocks to `vendor_event` — a caller who declared no tools must not see tool
traffic — correlating by `tool_use_id` rather than by the result's wording,
which is the runtime's and can change.

On `openai-sdk` the mechanism is `--output-schema`, and **the answer is the
final `agent_message` item's `text`** — a JSON string in the ordinary place a
plain answer would be. There is no distinct item type for it and nothing on
`turn.completed`. That is the single most important mapping fact on this runtime
and it is documented nowhere; it was read off a real run.

**The subset is strict there, and two live 400s pin it.** One for a nested item
object with an optional property: *"'required' is required to be supplied and to
be an array including every key in properties"*. One for a schema with no
`additionalProperties`: *"'additionalProperties' is required to be supplied and
to be false"*. So a schema derived from a Python dataclass with defaults is
accepted by one runtime and rejected by the other. modelpass **reports rather
than refuses**: `schema.openai_strict_issues()` names every violation with its
path and the preflight receipt carries it, and `schema.to_openai_strict()`
applies the vendor's own recipe on request — not automatically, because turning
an optional field into a mandatory nullable one changes the shape of the answer
a caller gets back.

`schema=` and `tools=` together raise `InvalidSchema` on both runtimes: the
combination is reported broken upstream on one
([openai/codex#15451](https://github.com/openai/codex/issues/15451), where
`--output-schema` is silently ignored while MCP servers are active) and
unverified on the other, and one that quietly worked on one runtime and quietly
did not on the other would be worse than one that refuses on both.

Four things about structured output are **still** unverified, stated so they are
not mistaken for checked: behaviour on a schema the model cannot satisfy; very
large or deeply nested schemas; `$ref` / `anyOf` / `oneOf`, which are passed
through untouched and which the strict checker skips rather than fails; and a
live schema-bound failover across runtimes.

#### `system_prompt_replace` on `openai-sdk`: the measurement

`ThreadStartParams.baseInstructions` **substitutes**, and the arithmetic is what
proves it. Four fresh ephemeral threads, one identical question, `inputTokens`
read off the first `thread/tokenUsage/updated` (codex 0.151.0-alpha.7.1,
app-server, 2026-08-31):

| `baseInstructions` sent | `inputTokens` | vs none |
| --- | ---: | ---: |
| none | 15,946 | — |
| ~8 tokens | 12,403 | −3,543 |
| ~800 tokens | 13,195 | −2,751 |
| ~1,600 tokens | 13,995 | −1,951 |

**The slope is 1** — 792 tokens added between the second and third rows, 800
between the third and fourth — so every supplied token adds exactly one. **The
intercept names the block being replaced**: extrapolating to zero gives ~12,395
against 15,946 with the parameter absent, so supplying it removes a fixed
**~3,550-token** block, and supplying a *ten-token* one removes it just the
same. An append cannot go down by 3,543 when ten tokens are supplied.

**The caveat is the part product copy gets wrong.** Every case above still
answered "Yes" to *"Are you a coding agent?"*, including one whose entire
instruction set was "Answer the user's question directly and briefly." That is
not the instructions surviving: the remaining ~12.4k of prefix is not base
instructions at all — it is tool definitions, environment context and
`AGENTS.md`, untouched by this parameter. Identity is read off the toolbelt as
much as off the prompt, and the toolbelt is the separate switch described above.
The honest sentence is **"your persona instead of Codex's framing"**, not "Codex
stops being a coding agent".

---

### 2.3 Sampling controls, and the report that comes with them (R5, 2026-09-13)

`Sampling` is a frozen request type with five optional fields —
`temperature`, `top_p`, `top_k`, `max_output_tokens`, `reasoning_effort` — each
validated at the constructor, and `None` on each meaning *say nothing about it*
rather than any value a caller could pass. `bridge.chat(sampling=...)` and
`bridge.preflight(sampling=...)` both take it. `options={"max_output_tokens":
N}`, which ticket 1.6 shipped as a stopgap, is now an alias for the same field
and is folded in by `RunRequest.effective_sampling`, so one value reaches the
wire and one appears on the report.

**Support varies per model, not only per runtime, and that is the whole of R5.**
`modelpass/sampling_rules.py` holds one table, keyed by runtime and refined by
anchored model family:

| Runtime / family | Rule | Read from |
| --- | --- | --- |
| `anthropic-api` (every model) | `max_output_tokens` and `reasoning_effort` only; `max_tokens` **required**, default 4096; effort → `output_config.effort`. **No `temperature`, `top_p` or `top_k` since 2026-12-21**: dropped and named. Until then the 4.x models took one of `temperature` / `top_p`, and the adaptive-thinking families lost all three once an effort was asked for | `anthropic` 2.24.0 typed surface and API version `2026-10-21` (was 0.97.0) |
| `openai-api` (default) | `temperature`, `top_p`, `max_output_tokens`; **no `top_k`** — the field is not in either create signature | `openai` 2.32.0 typed surface |
| `google-api` (default) | `temperature`, `top_p`, **`top_k`**, `max_output_tokens`; effort → `thinking_config.thinking_level`; **never a `thinking_budget`** | `google-genai` 1.73.1 typed surface |
| `o1` / `o3` / `o4` | no sampling at all; effort only | the same agent host and evaluation harness |
| `gpt-5` | `temperature` forced to 1.0; no `top_p` / `top_k`; effort accepted | the same agent host |
| `anthropic-sdk`, `openai-sdk` | nothing accepted | a grep over both adapters |

The `openai-api` row was driven by ticket 1.9, `openai-compatible`'s by 1.10 and
`google-api`'s by 1.11, so all four API rows are marked **verified**; the four
agent rows are not, and `google-cli` / `google-sdk` accept nothing because
nothing about them has been driven. Every row carries a dated source note
(`rules_for(runtime, model).source`).

An unknown model gets the runtime's defaults plus the note *"model rules unknown
for X; runtime defaults applied"*. Families are matched at a token boundary,
never by substring, so `gpt-4o-mini` is a `gpt-4o` and is never read as a
reasoning model.

**The report.** Every receipt and every `runs.jsonl` line carries
`sampling_requested`, `sampling_applied` and `sampling_notes` — and the notes are
the point:

```
temperature 0.2 requested; gpt-5 accepts only 1.0, sent 1.0
top_k not supported on openai-api, dropped
max_output_tokens not requested; anthropic-api requires one, sent the modelpass default 4096
```

It is filled **before the run**, from the table rather than from the vendor, so
it can be read before spending. What a vendor did with a value it accepted is not
knowable here and is not claimed. The run-log keys are additive; a line written
before they existed reads back as empty.

**Sampling on an agent runtime is not an error.** Every field but `reasoning_effort`
is dropped, every drop gets a sentence, and the run proceeds. `reasoning_effort`
reaches a stateless call as that call's level (2026-11-05). That is the asymmetry with `tools=`,
which refuses: asking a runtime to run a tool it cannot run has no sensible
outcome but a refusal, whereas "send what it takes, say what happened to the
rest" is available here.

**`max_output_tokens` is not `stopAtTokens`.** A ceiling on one answer, enforced
by the vendor by truncating, versus a modelpass guard over a whole run's total
spend that ends the stream. Two settings, two keywords, set both if you want
both.

**Sessions take no sampling.** `Session.send` has no `sampling=`, deliberately:
sessions exist only on the two agent runtimes, whose cells are `unsupported`, so
the parameter could only ever be a field that is always dropped. If a future
runtime holds a history *and* takes sampling, it belongs at the session
constructor beside `system_prompt` — fixed for the conversation, for the
prefix-stability reason §1.4 gives — and not on `send`.

---

### 2.4 `cache_automatic` — does this runtime cache prompts unasked? (2026-09-21)

The third cache cell, added with `promptCache` (§1.9). `cache_breakpoints` asks
whether a caller may say *where* the prefix ends; `ttl_control` asks how *long*
one lives; neither of them answers *does it happen at all*. Before this cell the
table could not tell "this runtime ignores your caching request" from "this
runtime was already doing it", which are the two most different answers a caller
can get.

`supported` here is never "you can control this" — it is the opposite. It marks
the runtimes where a request to cache is already satisfied and there is nothing
to send.

| Runtime | Cell | What moved it |
| --- | --- | --- |
| `anthropic-sdk` | **supported** | `tests/fixtures/structured_output/anthropic-structured-output-2026-08-17.json`, a live capture whose four runs each report `cache_creation_input_tokens: 605` — modelpass sent no caching instruction and on this row cannot, since `cache_breakpoints` is `unsupported` and there is no field to send one in. SDK half: `claude_agent_sdk` 0.2.148 declares `cacheReadInputTokens` / `cacheCreationInputTokens` on the usage shape |
| `openai-sdk` | **supported** | `tests/fixtures/appserver/live-capture-2026-08-31.jsonl`: one thread whose first turn reports `cachedInputTokens: 0` and whose later turns report 12,032 and 24,064, with `cacheWriteInputTokens: 0` throughout and no cache field anywhere on the transport |
| `openai-api` | **supported** | `openai` 2.32.0 makes `ResponseUsage.input_tokens_details.cached_tokens` a **required** int on every response, and types `prompt_cache_retention` as `Optional[Literal['in-memory', '24h']]` with a docstring offering to *extend* a cache the request has no way to start |
| `anthropic-api` | unverified | Never consulted: `cache_breakpoints` is `supported`, so a request resolves to `explicit` before this cell is read. Left open rather than marked `unsupported`, because "this endpoint does no caching you did not ask for" is a claim about vendor behaviour that nobody has driven |
| `google-api` | unverified | **Deliberately not moved on this document's own prose.** The `cache_breakpoints` note says Gemini's implicit caching is "automatic and unaddressable", and that sentence was written to explain why a breakpoint has nowhere to go, not from a read of anything. What `google-genai` 1.73.1 actually shows is the *explicit* mechanism: `GenerateContentConfig.cached_content` names a resource the caller created, and `cached_content_token_count` is the read side of that resource. Moving the cell needs two live calls with an identical prefix and no `cached_content` |
| `openai-compatible` | unverified | By construction, like every cell on that row |
| `google-cli`, `google-sdk` | unverified | Experimental runtimes; nothing driven |

The consequence a caller feels: `promptCache` is **refused** on `google-api`,
`openai-compatible` and the two Google experimental runtimes. That is the
designed behaviour of an unverified cell rather than a gap — `supports()` has
treated `unverified` as unusable since the table was written, and honouring a
caching request on a cell nobody has checked would be the guess this table
exists to refuse.

---

## 3. The two implemented vendors, in depth

### 3.1 Anthropic (`anthropic-sdk`)

**Install and auth.** `pip install modelpass[anthropic]` brings `claude-agent-sdk`.
**Which Claude Code runs** (owner decision, 2026-11-30): the connection's own
`program` if set; otherwise Claude Desktop's own verified copy
(`%APPDATA%\Claude\claude-code\<version>\<hash>\claude.exe`, used only once
Claude Desktop has written `.verified` beside it); otherwise the SDK's bundled
executable, then `claude` on `PATH`. The receipt's `claude binary:` line names
the program, its version and why. `options={"cli_path": ...}` is refused: a
client app does not choose the program. The login and version checks use the
chosen executable and the connection's configured login directory. Sign in with `claude /login`, which lands a credential in
`~/.claude/.credentials.json` (macOS: Keychain). modelpass never opens that store,
on any platform — not the file, not the Keychain — and so never reads, copies,
replays or transmits what is in it: it launches the runtime and the runtime
authenticates itself. Both subscription and API-key auth are supported; a
*subscription* connection **fails closed**, meaning that if the preflight cannot
confirm a subscription login it reports `ok=False` and the bridge raises rather
than falling through to an API key.

**What the preflight knows about the login (2026-11-13).** One thing: the answer of
the documented, token-free `claude auth status` command, run with the connection's
`CLAUDE_CONFIG_DIR` and scrubbed environment. Until this date the preflight read
`.credentials.json` for the token's expiry, the plan and the rate-limit tier. That
file is an undocumented internal format and macOS already worked without it, so the
owner decided modelpass opens it nowhere. `CredentialStatus`, `credentials_path` and
`read_credential_status` are gone from `modelpass.adapters.anthropic`, and a test
fails if any string in the package names the file.

Only `loggedIn: true` passes. `loggedIn: false` is refused with the `claude /login`
command for that config directory; no readable answer is refused as *could not
confirm a login*, naming `claude auth status` as the thing to run. Four fields are
read: `loggedIn`, `subscriptionType` (the receipt's `plan_name`), `planTier` and
`loginExpiresAt` (receipt notes, when the CLI reports them). The last two were seen
on Claude Code 2.1.322 on 2026-11-13 (`planTier: max_5x`, `loginExpiresAt` an ISO
date twelve days out) and are not in the vendor's documentation, so they are
reported and decide nothing: a `loginExpiresAt` in the past is a note, not a refusal.

What is no longer knowable before a run, and is said on every passing receipt: the
access token's expiry, and whether it can be refreshed. The old `rate limit tier`
note is gone with the file. A login that has lapsed is found by the run, which ends
`error` with `HTTP 401: ...` followed by the instruction to re-run `claude /login`
(on a subscription connection only). The init message's `apiKeySource` check is
unchanged, so a lapsed login still cannot become a metered run. Not driven live:
the 401 shape is the one observed live before this change, and no run was made against an
expired login for this change.

**Multiple accounts.** [Claude Code's supported isolation
boundary](https://code.claude.com/docs/en/team#credential-management) is
`CLAUDE_CONFIG_DIR`: all credentials, settings, plugins and history move
beneath that root. A connection's `configDir` field (or `--config-dir PATH` at setup)
sets it per launch. The value is carried on the preflight plan and receipt, and
`claude auth status` runs with the same value, so the directory reported is
the directory the child receives. An ambient `CLAUDE_CONFIG_DIR` is scrubbed unless a
connection explicitly names its own; this prevents an IDE-launched process from
silently switching accounts.

**macOS.** Claude Code prefers the login Keychain there, and keys the Keychain entry to
`CLAUDE_CONFIG_DIR` — a session with a different directory reads a different entry — so
directory isolation is real on macOS too. modelpass has no macOS branch any more
(2026-11-13): it opens neither the Keychain nor the plaintext `.credentials.json`
Claude Code falls back to when the Keychain refuses a write, and asks `claude auth
status` as it does everywhere else. **One behaviour changed there:** a probe that
returned nothing used to leave the receipt usable with a note, and now refuses, as
on every platform. Codex needs no macOS-specific handling: its keyring entry is keyed
by `CODEX_HOME` in the same way. **None of this has been exercised on a Mac**; the
tests patch `sys.platform`, which shows only that no branch reads it.

Modelpass exposes this as an account profile: `name` is the stable ID used by clients,
`nickname` is the human label, `vendor` is derived from the runtime, and `configDir`
is the optional isolation boundary. `program` (2026-11-30, advanced) locks a
subscription account to one installed vendor program instead of the desktop app's
own; it chooses which program runs, not which account, so it is not part of a
conversation's account binding. `Account` aliases `Connection`, so older callers
and files remain source-compatible; `Bridge.accounts()` and `Bridge.account(id)` expose
the higher-level terminology directly.

**Account identity (setup time only, owner decision 2026-10-01).** `Bridge.preflight(
connection, verify_identity=True)` — what `modelpass connect`, `verify`, `check` and the
Bench use, through `Adapter.identity_preflight` — runs the documented, token-free `claude
auth status` JSON command inside the selected `CLAUDE_CONFIG_DIR` and compares it with the
pin. Every run path (`chat`, `achat`, sessions, failover, and `preflight()` by default)
uses `Adapter.preflight`, which makes no comparison and reports no account: the receipt's
`account` reads `<pinned account> (recorded at verify, not re-checked at run time)` and
its `account_profile` is empty. **Changed 2026-11-13:** a run used to read the credential
file and start no subprocess. It now asks the same `claude auth status` probe whether a
login is there, through the 60-second cache described below, so a batch of runs pays for
one probe a minute per config directory. The 2026-10-01 failure — one empty probe
refusing a whole batch — is met three ways: an unreadable answer is asked for twice more
(0.5 s, then 1 s), an empty answer is never cached, and a run whose probe still returns
nothing goes on the last good answer if it is under 15 minutes old, with a receipt note
giving its age. With no earlier answer the run is refused. Setup-time checks never use
an old answer. At setup the probe's non-secret identity fields
become `Receipt.account_profile`: login state and method, API provider, email,
organization ID/name, and subscription type. The adapter normalizes an explicit
allow-list rather than retaining the vendor payload, so tokens and future unknown fields
cannot enter a receipt, CLI rendering, run log, or Bench page.

The probe is a subprocess costing seconds, so each adapter caches a *successful* answer for
60 seconds (an empty or failed answer is never cached) keyed
by *(binary, config directory)* — never by binary alone, since two profiles on one binary
are two different accounts — with probes serialized per key so concurrent callers share
one answer. The same applies to Codex's `account/read`, whose probe
starts a whole app-server. `Bridge.refresh_identity(connection)` drops that cache;
`modelpass verify` and the Bench's Verify button call it first, because re-reading the live
identity is their entire job. `Adapter.invalidate_identity_cache()` is the adapter-side
hook, a no-op by default.

One install trap, from the README: `claude-agent-sdk` ships a bundled `claude`
binary and resolves it **ahead of anything on `PATH`**, so
`npm install -g @anthropic-ai/claude-code@latest` updates the CLI you type and
leaves modelpass's untouched. To move modelpass's, `pip install -U claude-agent-sdk`.
The receipt names the binary actually resolved, which is the only reliable way to
know which one a version verdict is about.

The legal position, hedged and dated 2026-08-16, is
[legal/anthropic.md](legal/anthropic.md): the prohibition targets a developer
mediating access through *other people's* consumer credentials, while the
Help Center article on using the Agent SDK with your Claude plan explicitly
lists third-party apps authenticating with your own subscription through the
Agent SDK as covered. This is the strongest footing of any vendor here — the
permitted shape is written down affirmatively, not merely un-prohibited. One
caveat for anyone *distributing* a tool: the Agent SDK overview says third-party
developers may not offer claude.ai login or rate limits in their products unless
Anthropic has approved it, so a distributed tool should default to API keys (see
the README's "Boundary and compliance").

**Design of the integration.** modelpass drives the Python `claude-agent-sdk`,
which owns its own subprocess. Three things are load-bearing:

* **The scrub cannot go through `ClaudeAgentOptions.env`.** The SDK builds the
  child environment as `{**os.environ, ..., **options.env}`, so `env` can only
  *add* — it can never remove. An ambient `ANTHROPIC_API_KEY` would survive and,
  because subscription OAuth resolves *last* in Claude Code's precedence, would
  silently win and move the run onto metered billing. modelpass therefore removes
  the planned names from `os.environ` for the duration of the spawn, under a
  lock, and restores them afterwards.
  **The spawn only** (2026-11-13). The client is handed the SDK's own
  `SubprocessCLITransport` with its `connect()` wrapped in the scrub, so the
  names are back before the initialize handshake. modelpass's own readers do not
  see the gap either: `adapters.anthropic.process_env()` answers with the removed
  names put back, and `Bridge.env` reads through it, so an `anthropic-api` call
  resolving `env:ANTHROPIC_API_KEY` during a spawn still finds its key. The scrub
  across the whole `connect()` remains as the fallback, for options the client
  applies only to a transport it builds itself (`can_use_tool`,
  `session_store`) and for an SDK without the class or the parameter. Still
  exposed: code that is not modelpass reading `os.environ`, or starting a child,
  during the spawn itself, which is the transport's version probe (bounded at
  2 seconds by the SDK) plus process creation.
  `tests/test_anthropic_sdk_seams.py` holds the SDK facts this rests on against
  the installed package. Not driven live.
  `CLAUDE_CONFIG_DIR` is included in the same enforcement: scrub ambient selection,
  then add the connection's explicit directory through `options.env`, whose value wins
  in the SDK's child-environment merge.
* **Built-in tools are off by construction, not by list.** `tools=[]` is the
  SDK's documented "remove every built-in" switch; an explicit `disallowed_tools`
  list is kept as a second lock, but `tools=[]` is what survives Claude Code
  growing a tool nobody here has heard of.
* **Money never enters the normalized stream.** `total_cost_usd` rides in a
  `vendor_event` and nowhere else (D7).

A **session** here is one live `ClaudeSDKClient` held across turns, with its own
event loop on its own thread for the object's life, calling `query()` once per
turn. That is what makes history the runtime's rather than something modelpass
flattens back into a prompt. `persist=False` is a real mode, and the env var
`CLAUDE_CODE_SKIP_PROMPT_HISTORY=1` is what makes it one — proven 2026-08-30 by a
control run *without* the variable, which did write a transcript file.

### 3.2 OpenAI (`openai-sdk`), and its two transports

**Install and auth.** `pip install modelpass[openai]` brings `openai-codex`; the
native CLI comes from `npm install -g @openai/codex` and you log in with
`codex login` ("Sign in with ChatGPT"), landing a credential in
`~/.codex/auth.json`. Runs draw the Codex allowance included with the ChatGPT
plan. modelpass actively **scrubs** ambient `OPENAI_API_KEY` / `CODEX_API_KEY` from
every launch so a run can never silently land on metered billing.

**Multiple accounts.** Codex documents `CODEX_HOME` as the root for its state,
including `config.toml` and `auth.json`. A profile's `configDir` becomes `CODEX_HOME`
for preflight and for every exec or app-server child; an ambient `CODEX_HOME` is
scrubbed when the selected profile does not explicitly name one. A per-call
`options={"codex_home": ...}`, or the adapter's own `codex_home=`, is written into the
child's environment as `CODEX_HOME` too (2026-11-13). Until then the override chose the
home the preflight read and the child ran in the plan's, so the receipt could describe
one login and the run use another. No credential-store
setting is required: `cli_auth_credentials_store` defaults to `file`, `auto` falls back
to `auth.json` when no keyring is available, and the keyring entry is itself keyed by
`CODEX_HOME` — service `Codex Auth`, account key the SHA-256 of the canonicalized codex
home (`codex-rs/login/src/auth/storage.rs`, `compute_store_key` /
`compute_keyring_account`). A different directory therefore reads a different entry under
either store. Modelpass reports which one is in play as a receipt note
(`credential store: ...`) and refuses none of them; an earlier version refused `keyring`
and unresolved `auto` on the mistaken belief that only `auth.json` moved with the
directory. See OpenAI's [authentication storage documentation](https://learn.chatgpt.com/docs/auth)
and [advanced configuration documentation](https://learn.chatgpt.com/docs/config-file/config-advanced).

**Run-time login check.** A run reads `<CODEX_HOME>/auth.json` and nothing else: a ChatGPT
`tokens.access_token` is a subscription login, an `OPENAI_API_KEY` entry is an API-key
login, an expired access token with a refresh token proceeds (Codex refreshes on first use),
and one without a refresh token is refused with the `codex login` command. No subprocess.
`codex login status` is asked only when the file cannot answer (login in the OS keyring, or
no file); there a silent answer is a receipt note on a run and a refusal at setup.

**Account identity (setup time only).** After the billing mode is established, the setup-time `identity_preflight` (never a run) uses the supported app-server
`account/read` request inside the selected `CODEX_HOME`.
Codex reports account type, email, and ChatGPT plan type; those fields become the
normalized `Receipt.account_profile`. Tokens and the rest of the app-server payload are
not retained. `account/rateLimits/read` is a separate surface and is not presented as
identity metadata.

The legal position, dated 2026-08-16, is [legal/openai.md](legal/openai.md), and
it is honest that the footing here is **weaker than Anthropic's**: OpenAI
documents ChatGPT-authenticated Codex use and sells plans on it, and the
2026-08-15 verification found no prohibition on personal programmatic use — but
found no affirmative statement blessing third-party software that wraps the CLI
either. Silence is not permission; it is silence.

**Which program runs — the Codex desktop app's, by default** (owner decision,
2026-11-30, reversing D2's "`PATH` only"). Two Codex installs can coexist, and
they do not accept the same models: on 2026-11-30 a live run launched the npm
0.151 Codex first on `PATH`, and OpenAI refused `gpt-6.2-sol`, a model the Codex
app's 0.171 had put in the very catalogue modelpass offers
(`model_not_in_accessible_catalog`). The order now:

1. the connection's own `program` (config key `program`, `--program PATH` at
   `modelpass connect`) — the one override, for locking a connection to another
   install; a path that does not exist refuses the run;
2. the Codex desktop app's `codex.exe`: the app is an MSIX package
   (`OpenAI.Codex`, publisher id `2p2nqsd0c76g0`); its install folder is read
   from the per-user package repository in the registry (`PackageRootFolder`,
   the same answer as `Get-AppxPackage OpenAI.Codex`), newest version first, and
   the program is `app\resources\codex.exe` inside it — Windows only for now;
3. `codex` on `PATH`, with the receipt saying the app was not found.

Not used: `AppData\Local\OpenAI\Codex\bin\<hash>\codex.exe`, a copy an earlier app
build left behind (0.167 there against 0.171 in the package, 2026-11-30), and
`CODEX_CLI_PATH` in `config.toml`, which names one version-specific package folder
and goes stale at the next app update (still reported on a `PATH` fallback). The
receipt's `codex binary:` line names the program, its version and why it was
chosen. `options={"codex_bin": ...}` is refused: a client app does not choose the
program. The full lookup is in `src/modelpass/programs.py`.

**Two transports, one runtime identity, and `app-server` is what you get
without asking.** The default flipped on 2026-08-31 (S7). `exec` is fully
reachable, unchanged, and not on a removal path — see
[../README.md](../README.md) for the two behaviour changes the flip makes for
existing callers (`system_prompt` replaces instead of layering; `mcp_servers=`
needs the opt-out) and the one line that reverses both.

| | `exec` (opt-out) | `app-server` (**default** since 2026-08-31) |
| --- | --- | --- |
| How | `codex exec --json`, one process per turn, JSON Lines out | `codex app-server --listen stdio://`, JSON-RPC over one long-lived child |
| Selected by | `options={"transport": "exec"}` | nothing — it is the default |
| System prompt | a `System: ` line glued to the front of the prompt, **layered on** the vendor persona | `ThreadStartParams.baseInstructions`, which **replaces** the vendor persona |
| A conversation | flattened into one prompt string with a transcript preamble | prior turns injected as real role-bearing items (`thread/inject_items`); the flattened form is the announced fallback |
| Output schema | a temp file passed to `--output-schema` | a per-turn `outputSchema` field |
| Sessions | yes (the rollout file), one process per turn | yes (S5) — one long-lived child holding one thread: `thread/start`, `turn/start` per turn, `thread/resume` to pick one back up |
| `get_history()` on a session | `()` — the transport cannot read a thread back | the conversation, paged from `thread/items/list` |
| `list_sessions()` | refused — no scriptable listing exists | `thread/list`, token-free, account-wide |
| `ChatSession(system_prompt=...)` | refused — exec can only append | opens; `baseInstructions` replaces |
| `tools=` | refused — MCP over a command line is the only tool channel | `dynamicTools` registered natively, on `chat()` and on a session |
| `mcp_servers=` | `-c mcp_servers.<name>={...}`, exclusive by enumerate-and-disable | **refused** — no driven equivalent, which is the one capability the default gives up |
| Usage | once, at `turn.completed` — a token guard reports rather than interrupts | `thread/tokenUsage/updated` after **each** model response, so a guard can stop the run |
| Text | the whole answer in one `item.completed` | `item/agentMessage/delta`, token by token |
| Reasoning | undriven either way — `unverified` | the reasoning **summary** stream; raw `textDelta` never fired |

An unrecognized `transport` value is **refused rather than defaulted**. Silently
running the default for a caller who typed `"appserver"` would change what the
run does and say nothing. The receipt names the transport that actually ran, and
on an exec run it says in as many words that the capability rows describe a
default this call opted out of.

**Why modelpass speaks the app-server protocol itself rather than depending on the
`openai-codex` SDK** (decided 2026-08-31):

* Its `CodexClient.start()` builds the child environment from `os.environ.copy()`
  and merges the caller's overrides into it. modelpass hands a runtime a
  **scrubbed** environment and promises the receipt describes what the child
  actually got (D2); a client that re-adds the ambient environment underneath
  breaks that promise silently — the exact failure shape this library exists to
  prevent.
* Its typed parameter objects already lag the wire: `ThreadStartParams` has no
  `dynamicTools` field although the server accepts one, so modelpass would be
  passing raw dicts through a typed API anyway.
* Owning the transport is how every other adapter path stays offline-testable —
  one injectable spawn seam, and the whole protocol is exercisable from a
  scripted fake with no vendor package, no subprocess and no credential.

The SDK remains a perfectly good **binary source** through its pinned CLI,
exactly as it is for `codex exec` today.

**Process lifetime** (2026-11-13). On Windows the `codex` that resolves is
`codex.cmd`, so the process modelpass holds is `cmd.exe` and the turn runs two
levels below it. Killing that one process left the turn running and spending.
Every Codex child, on both transports, is now started and killed as a tree:

* **Windows**: the child is put in a kill-on-close Job Object as it is launched,
  so the tree also dies if this process dies without running a `finally`. A kill
  runs `taskkill /T` first, then ends the job. Run here against a real
  `.cmd` → python → python chain.
* **Elsewhere**: the child leads its own session and the kill is SIGKILL to its
  process group. **Not run**; held by tests with a faked `os`.
* A child that exited on its own is released without killing what it left
  running. A process modelpass did not launch (an injected spawn) is killed
  through its own `kill()`.
* Closing an app-server child on Windows gives it 2 seconds to leave on a closed
  stdin and then kills the tree.
* A run cancelled before it starts launches nothing and ends `cancelled`.
* A stateless run removes the temporary working directory it made, after the
  child is stopped. A directory the caller named is never touched.

**Cancelling a session turn** on the app-server transport tries `turn/interrupt`
first, since a server that honours it keeps the child and the thread. If the
interrupt cannot be sent, is not answered within 2 seconds, or is answered and
the turn has not ended 3 seconds later, the child is closed and the turn ends
`cancelled` (`timed_out` where a bound fired). The next turn starts a new child
and resumes the thread (§3.4). Assumed, not driven: that a real server's
interrupted turn ends inside the 3 seconds and leaves the thread usable.

One defect worth knowing about the exec transport, since it silently corrupted
runs before 2026-08-31: **a multi-line argv element does not survive the Windows
`.cmd` shim** — `cmd.exe` terminates its command line at the first newline, so
every line of a prompt after the first was dropped while the run reported `ok`.
The prompt now rides **stdin** with `-` in the argv slot. The run log from before
that fix cannot say which runs were truncated; Windows + `openai-sdk` +
multi-line prompt means affected.

### 3.3 What happens to your history on `chat()`

You pass history; modelpass assembles instructions → history → message (§1.2); then
each runtime renders that list its own way. **All three renderings flatten a real
conversation into labelled text.** Only the system prompt reliably becomes a
parameter, and only on two of the three paths.

**`anthropic-sdk`** — `split_messages()` in `src/modelpass/adapters/anthropic.py`:

* System messages are joined and become `ClaudeAgentOptions.system_prompt`, a
  real launch parameter.
* A lone user turn passes through **verbatim**. Wrapping "Reply with exactly OK"
  in a transcript envelope changes what the model is asked, so modelpass does not.
* Anything richer becomes a `Human: ` / `Assistant: ` transcript with a trailing
  `Assistant:` cue. This is the stateless path only — a **session** on this
  runtime sends structured turns, which is precisely the fidelity argument for
  reusing a `ChatSession` here.

**`openai-sdk` / exec** — `render_prompt()` in `src/modelpass/adapters/openai.py`:

* A lone user message passes through verbatim, and so does a system-plus-user
  pair — that is a *single shot with instructions*, not a conversation.
* Anything richer becomes a labelled transcript (`System: ` / `User: ` /
  `Assistant: `) prefixed with an explicit continuation instruction, because
  exec takes one prompt string and a real conversation has nowhere else to live.

**`openai-sdk` / app-server** — `app_server_base_instructions()` and
`app_server_input_items()`:

* System messages become `ThreadStartParams.baseInstructions` (joined, not
  last-wins — modelpass did not decide you meant only one of them).
* **Prior turns are injected with real roles.** After `thread/start`, one
  `thread/inject_items` call appends your `history` to the thread's model-visible
  history as *raw Responses API items* — `{"type": "message", "role":
  "assistant", "content": [{"type": "output_text", ...}]}` and the `input_text`
  counterpart for user turns. (The `input_text` / `output_text` asymmetry is the
  Responses API's own, not a typo.) The **current** message is not injected; it
  goes as the `turn/start` input, unlabelled. No history means no call at all.
  Driven live 2026-08-31: an injected exchange was answered from correctly, with
  no labels anywhere.
* **This is the one place a stateless call gets real roles on either vendor.**
  `chat()` on `anthropic-sdk` flattens into a `Human: ` / `Assistant: `
  transcript, and so does Codex on exec — see §3.3 above. The app-server
  transport is the exception.
* **The labels are the fallback, and it is announced.** If the server refuses
  `thread/inject_items`, modelpass falls back to the S4 labelled transcript rather
  than losing the conversation, and emits a `vendor_event` named
  `history/inject_items_refused` carrying the code, the detail and what the
  fallback costs — a silent downgrade is the thing this library exists to
  prevent. The fallback is not hypothetical: builds differ. Two traps found by
  driving it — the method is spelled **`thread/inject_items` (snake_case)** on
  the wire while the SDK's generated types imply `thread/injectItems` (the
  camelCase name is rejected as an unknown variant), and the response is `{}`,
  so success is the absence of an error rather than a payload.
* The labelled fallback exists because an input item carries **no role**. Every
  variant of the protocol's enum (`text`, `image`, `localImage`, `audio`,
  `localAudio`, `skill`, `mention`) is user-authored content, so without
  injection a previous assistant turn has nowhere role-shaped to live. Exec is
  untouched throughout; it has no such seam.

### 3.4 What happens to your history in a session

Here the **runtime owns the history** and modelpass holds no shadow copy.

* **`anthropic-sdk`**: the Agent SDK's own session, stored at
  `~/.claude/projects/<encoded-cwd>/<id>.jsonl`. The working directory *is* the
  storage key, which is why a session always sets one and why `list_sessions()`
  is directory-scoped. `get_history()` reads the transcript back via the SDK's
  `get_session_messages()` — and returns **empty for a `persist=False` session**,
  which is not a gap in the mapping: no transcript was written, and the SDK
  offers no way to read the live client's context back out.
* **`openai-sdk` / exec**: Codex's rollout file. The first `send` is a plain
  `codex exec`; every turn after it is `codex exec resume <id>`. `id` stays
  `None` until a first turn has **succeeded**, because `thread.started` arrives
  at the *start* of a turn while the rollout that makes the thread resumable is
  written at the end — publishing an id in between would hand a caller something
  a later resume rejects.
* **`openai-sdk` / app-server**: the same rollout, reached through a thread on a
  long-lived child. `thread/start` once, `turn/start` per turn — so turn two
  sends the new message and nothing else — and `thread/resume` picks a stored
  thread back up, which is also where "that thread is gone" is answered *before*
  anything is spent rather than by a turn that failed. **If the child dies, or
  is closed by a cancel, the next turn resumes the thread by id on a new child**
  (2026-11-13); before, the new child was sent a turn for a thread it had never
  loaded. A thread no turn finished on has no rollout, so the next turn starts
  one the way a first turn does. `SessionNotFound` now means exactly Codex's
  `no rollout found for thread id`; any other `thread/resume` refusal surfaces
  as itself, where every one used to read as a missing conversation. That a
  second child continues a thread the first wrote is read from the schema and
  has not been driven against a real Codex.

**`get_history()` returns empty on the Codex exec opt-out**, and honestly so:
that transport has no counterpart to `get_session_messages()`, and the rollout file under
`~/.codex/sessions/YYYY/MM/DD/` is a private on-disk format the CLI is actively
migrating. Reassembling a transcript from either that format or from the events
the adapter happened to see would produce a second history that drifts from the
one the model is actually being sent — and only one of the two is real.

**On app-server -- the default since 2026-08-31 -- it answers** (S5), which is
the headline difference between the two transports. The read is `thread/items/list`, paged in
conversation order until the cursor runs out — *not*
`thread/read(includeTurns=true)`, for two reasons worth stating because the
second one is a trap: the vendor's own schema calls full-history hydration
*deprecated for paginated threads* and every Codex thread is paginated, and the
turn summary that route returns carries only the assistant's final message. A
history read that way would have quietly lost the user's own turn.

Codex threads hold nineteen kinds of item and only two of them are messages, so
the mapping is explicit about the rest:

| Thread item | `get_history()` |
| --- | --- |
| `userMessage` | `Message(role="user", ...)`, content blocks flattened |
| `agentMessage` | `Message(role="assistant", ...)` |
| `commandExecution`, `dynamicToolCall`, `mcpToolCall`, `webSearch`, … | an assistant-role **marker**: `[commandExecution ls -la]` |
| `contextCompaction`, and every other variant | an assistant-role marker naming the type |
| `reasoning` with nothing in it | dropped — an artifact of the item stream, not a turn |

Marked rather than dropped, because a history that silently kept only the two
message types would tell a caller their conversation was three turns long when
the model ran four commands inside it — the same drift the exec answer refuses to
manufacture, arriving by a different route. It is the convention the Anthropic
adapter already uses, where a replayed tool result reads as `[tool_result]`, so
the two runtimes produce the same shape of transcript.

The method itself is **schema-sourced and undriven**: its params and response
come from the shipped binary's own generator (`codex app-server
generate-json-schema`, token-free), and no session has yet read a real thread
back. A build that refuses it raises the vendor's own error rather than answering
`()` — an empty history means *this conversation is empty*, and saying that about
a thread modelpass could not read would be exactly the lie the exec answer avoids.

### 3.5 The system-prompt asymmetry

This is the single fact that explains most of the Anthropic/Codex compatibility
story.

* **`anthropic-sdk` can replace.** `ClaudeAgentOptions.system_prompt` accepts a
  custom string that replaces the preset entirely — tools remain, but their
  guidance, the safety rules and the environment context are gone, which is
  exactly what a `ChatSession` wants. The preset object form
  (`{"type": "preset", "preset": "claude_code"}`, optionally with `append`) is
  the `WorkerSession` mapping. **The trap worth recording next to the yes**:
  omitting `system_prompt` does not give you Claude Code's prompt, it gives the
  *minimal* tool-calling one — a full toolbelt with no guidance for it. So a
  worker with no prompt maps to the preset and never to omission.
* **`openai-sdk` replaces by default since 2026-08-31.** A chat's system prompt
  is `ThreadStartParams.baseInstructions`, which goes in *instead of* the
  hardcoded "You are a deployed coding agent". So `new_chat(system_prompt=...)`
  opens on a Codex connection with no options at all — the first `ChatSession`
  this runtime has been able to hold.
* **On the exec opt-out it can only append**, and there
  `ChatSession(system_prompt=...)` still raises rather than degrading, with
  `Session.help()` leading on the reason. A `WorkerSession` keeps exec's layering
  on **both** transports — the prompt above the first turn's task — because
  append is the semantics a worker asked for and `baseInstructions` would delete
  the persona it chose to keep. `developerInstructions` is the vendor's undriven
  candidate for a native layered-above channel; nothing sends it yet.
* **This is the behaviour change the flip makes for existing callers**, and it is
  announced rather than buried: the same `system_prompt` on the same connection
  produced a layered run before 2026-08-31 and produces a replaced one after.
  Replacing is the better outcome for a caller who brought their own persona — it
  drops several thousand tokens of vendor framing — but it is a change, not a
  fix. `options={"transport": "exec"}` restores the old behaviour in one line.
* **The caveat that belongs next to the yes.** Replacing the instructions does
  *not* by itself erase the coding-agent character. `baseInstructions` names the
  base instructions and nothing else — tool definitions, environment context and
  `AGENTS.md` are untouched, which is why ~12.4k input tokens survive a
  replacement that removed ~3,543 — and a model infers its identity from its
  toolbelt as much as from its prompt. The toolbelt is a **separate switch**, and
  since D23 **every chat-shaped call throws both** — a `ChatSession` and a
  stateless `chat()` alike: `chat_tool_overrides()` on the command line
  alongside the replaced instructions. Driven on this transport 2026-08-31, the
  toolbelt half alone removed **5,621 prompt tokens** (15,890 → 10,269), and the
  caller's own `tools=` kept working across it. Promise "your persona instead of
  Codex's framing", not "Codex stops being a coding agent" — what modelpass
  switches off is what `-c` reaches, and `unified_exec` is the named remainder.

  A `WorkerSession` is the deliberate exception: it keeps the whole belt,
  because iterating with `exec` is what a worker is *for*. `options={"native_
  tools": True}` is the same opt-in on a stateless call.

`system_prompt` is applied on the **first** turn only in a session. The thread
carries it from then on, so restating it every turn would move a stable prefix
and pay for it twice.

### 3.6 Prompt caching, per vendor

The two vendors' caching models differ in the one way that matters to a caller
writing a loop: whether you can steer it, and whether writes cost anything.

**Codex: automatic, exact-prefix, no opt-in, no TTL lever, and no write fee.**
Caching engages at 1,024 tokens or more, whatever the model — the floor does not
vary — and there is no configuration surface at all. `-c` is a fully generic
config override, but there is no key here to override. That is a *checked
absence*, not an unchecked question (`ttl_control: unsupported`). Idle life is
roughly five to ten minutes against a one-hour ceiling.

Measured across one captured thread on 2026-08-31 (`last` breakdowns, in order;
fixture `tests/fixtures/appserver/live-capture-2026-08-31.jsonl`):

| model response | inputTokens | cached | cacheWrite | hit |
| --- | --- | --- | --- | --- |
| #1 (cold) | 13,038 | 0 | 0 | 0% |
| #2 | 13,123 | 12,032 | 0 | 91.7% |
| #3 | 13,165 | 12,032 | 0 | 91.4% |

Two things to read off that table:

* **`cacheWriteInputTokens` is always 0 on Codex. There is no write fee.**
* **The cached figure stays flat at 12,032 while input grows.** What caches is
  the stable *front* — base instructions plus tool definitions — and the growing
  conversation tail does not. That is `cache_eligibility`'s `preset_prefix=True`
  showing up as a number.

So **prefix stability is the only lever on Codex**, and that is what makes D17's
immutable `tools` and `system_prompt` load-bearing rather than merely tidy. For a
caller structuring a loop it means: put everything stable at the front and never
move it. Fix the rubric, the tool set and the persona at construction, vary only
the message, and reuse one session (or one byte-identical `system_prompt` across
`chat()` calls) rather than rebuilding the instructions per item. Anything that
edits the front — a timestamp in the system prompt, a tool list that grows,
instructions concatenated into the message — recomputes everything after it, on
every call.

One open question, honestly flagged: on exec the cached prefix includes Codex's
own coding-agent persona and toolbelt; with `baseInstructions` *replacing* the
persona and the toolbelt off, that prefix is a different and likely smaller
thing. These runs clear the 1,024-token floor comfortably, but the arithmetic
behind `cache_eligibility` on the app-server transport was re-derived in S7
(2026-08-31) and now branches by transport. On exec the cached prefix is the
persona, the tool definitions and the environment context. On app-server
`baseInstructions` replaces the persona, so the prefix is a **different and
smaller** thing: an identical turn cost 15,940 input tokens with no
`baseInstructions` and 12,397 with a ~10-token one, leaving ~12.4k of tool
definitions and environment context that the parameter does not name and does
not touch. The cached figure held flat at 12,032 across three responses while
input grew, which is the direct measurement that only the stable front caches.
`preset_prefix` stays `True` on both, and against a 1,024-token floor that is
roughly twelve times over — for a different reason and by a different margin
than on exec.

Those three figures were all taken with the runtime's toolbelt **on**, which
since D23 is no longer what a chat-shaped call runs. The toolbelt-off case was
measured on 2026-08-31: the same bare call fell from **15,890 to 10,269** prompt
tokens, 5,621 of tool definitions leaving the prefix. The floor survives that
comfortably — 10,269 against 1,024 is still an order of magnitude — but the
cached figure specifically has not been re-measured under the new launch, so the
receipt reports the floor as cleared rather than restating 12,032 as though it
were still the number.

**One-shot calls are another matter (measured 2026-12-21, `openai-sub`).** Each
`chat()` is a thread of its own. An ~8,000-token document shared by one-shot calls
read back 0 tokens on four calls in a row, whether it stood in the message or in the
system prompt, and on eight in another run; other runs hit on the third call, and on the sixth. The same document
in one conversation read 99% or more on every later turn. Why the one-shot calls miss
was not established. `tests/cache_reuse.py` is the measurement and
`docs/cache-reuse.md` the record.

**Anthropic: the opposite — you pay to write, and there is a TTL lever.** A live
copilot turn read `cache_write 7039`. modelpass models this explicitly:
`TokenUsage.cache_write_tokens` is its own field precisely so a cold prefix and
genuinely new content are distinguishable, and `billable_input_tokens` is
`input + cache_write`, because a guard watching `input_tokens` alone would
silently stop counting writes.

`ttl_control` is `supported`, via `CLAUDE_CODE_PROMPT_CACHE_TTL` (`'5m'` | `'1h'`)
— but **version-gated: it needs Claude Code v2.1.242 or later**, and the version
that decides it is the *SDK's* bundled CLI, which moves with pip rather than npm.
modelpass checks and falls back to the runtime default rather than exporting a
variable that is silently ignored. Never switch TTL on a live prefix: a change is
a new cache write at the new tier, not a timer update.

Practical guidance for `chat()` on Anthropic, measured on `claude-sub` / Sonnet,
2026-08-30, nine calls on one machine and one model:

* A 33-token system prompt with items differing by 10–25 tokens paid a fresh
  ~1,850-token write on **every** call and never read.
* The same prompt with a **byte-identical** message read 1,846 and wrote nothing,
  three calls running.
* Once the system block cleared the floor — 1,709 tokens — reads of 2,790 appeared
  on later calls against *different* messages, which is the behaviour a scoring
  loop wants.

The practical rule: **a rubric materially below the floor buys nothing from being
held stable**, because the reusable unit is larger than the rubric. Growing it
past the floor is what turns a stable prefix into a reused one — and is usually
something a judge prompt wants anyway. The segment arithmetic does not fully
reconcile across those arms, so treat "a breakpoint forms at the system block
once it clears the floor" as the shape the data supports rather than a mechanism
anyone has proven.

**A shared document belongs in the system prompt on `anthropic-sdk` (2026-11-09).**
The same shape at scale: a consumer sent a whole document, then one of its chunks,
in one user message, several calls per document. 800 calls wrote 7.46M cache tokens
and read 51k, because the document sat after the CLI's system-prompt breakpoint
and the varying chunk followed it in the same flattened string. modelpass now moves
the text up to a caller's breakpoint in the first user message into the system
prompt (§1.9a), which is the arm above that was read back against different
messages. The live check is
`test_live_anthropic.py::test_a_shared_document_is_read_from_cache_on_the_next_call`.

**Read the reads, not the writes.** `cached_input_tokens` at zero across calls
that should share a prefix means nothing is being reused, whatever the writes
say. `cache_write_tokens` alone is ambiguous: it is zero when the whole prompt
repeats byte-for-byte and large when it does not, so both a perfect hit and a
total miss can show a number a reader might take for health.

### 3.7 Token accounting differs between the vendors, and it is load-bearing

If you do your own arithmetic on `TokenUsage`, read this section.

**modelpass's convention** (`src/modelpass/types.py`): `cached_input_tokens` is
counted **separately from** `input_tokens`, not inside it. `cache_write_tokens`
is separate again. `total_tokens` is the sum of all four fields.

**`cache_writes_by_ttl` splits `cache_write_tokens` by lifetime** (2026-12-30), as
`(lifetime, tokens)` pairs, and an object in `to_dict()`. It is a breakdown, so it is
in no total. `None` means the vendor reported no split.

| runtime | fields | evidence |
| --- | --- | --- |
| `anthropic-sdk` | `usage.cache_creation.ephemeral_5m_input_tokens` / `ephemeral_1h_input_tokens` | the live capture of 2026-08-17 in `tests/fixtures/structured_output` |
| `anthropic-api` | the same two | typed by `anthropic` 2.24.0 as `CacheCreation` |
| `openai-api` | `input_tokens_details.cache_write_tokens_details.ttl_30m_tokens` / `ttl_12h_tokens` | the vendor's prompt-caching guide, read 2026-12-30; `openai` 2.32.0 does not type them, and no live response has been read |

**`reasoning_output_tokens` is the exception to that sentence, and the exception
is deliberate** (2026-09-22). It is a **subset of `output_tokens`**, not a fifth
peer, and it is therefore **excluded from `total_tokens`**. Adding it would bill
the same tokens twice. The relation was checked on every runtime that reports
one rather than assumed from the field names:

| runtime | field | checked |
| --- | --- | --- |
| `anthropic-sdk` | `usage.output_tokens_details.thinking_tokens` | live, claude-code 2.1.278: `output_tokens 996` of which `thinking_tokens 993`, answer text `5` |
| `openai-sdk` | `reasoningOutputTokens` (app-server), `reasoning_output_tokens` (exec) | 66,406 real `token_count` records: no row where reasoning exceeded output, and `input + output == total` throughout |
| `openai-api` | `output_tokens_details.reasoning_tokens` | typed as a member of the output-token details object |
| `openai-compatible` | `completion_tokens_details.reasoning_tokens` | same, optional — most servers omit it |
| `google-api` | `thoughts_token_count` | **a peer on the wire**: the vendor's own total sums it beside `candidates_token_count`. The adapter folds it into `output_tokens`, so by the time it reaches `TokenUsage` the subset relation holds here too |
| `anthropic-api` | — | **no such field.** `anthropic` 0.97.0's `Usage` has no details object, so a 996-token answer that thought for 993 cannot be told from 996 tokens of prose |

**`None` is not `0`.** A `None` means the runtime reported no count; a `0` means
it reported that the model did not think. `TokenUsage.__add__` folds two `None`s
to `None` rather than to zero, and `at_least` lets a number beat a silence in
either direction. If you sum this field yourself, do the same: a zero you
invented is a measurement you did not take.

**Which kind of nothing a `None` is** is answered by `reasoning_metric`, carried
on the terminal event, on `Answer`, and in the run log: `reported`, `unreported`
(this runtime has the field, this run carried no value) or `unavailable` (no
such field exists here, so retrying will not produce one).

**What was asked and what the vendor said.** `reasoning_value` is the level
modelpass sent, in the runtime's own spelling. `reasoning_echo` is the level the
vendor said it used — and only `openai-sdk` says: `thread/start` answers with
the thread's own `reasoningEffort`, and modelpass compares the two. Anthropic
echoes nothing on either runtime, which was driven rather than inferred
(2026-09-22): across six `claude -p --output-format stream-json --effort <level>`
runs the string `effort` appears in the transcript once, as a slash-command
name. So on a Claude connection the receipt is the only record of what was sent,
and `reasoning_output_tokens` is the only evidence it did anything.

That convention is **correct for Anthropic natively** — a live row reads
`in 2, cached 1901`, which is impossible unless the two are parallel.

**It is wrong for Codex, which reports `input_tokens` INCLUSIVE of
`cached_input_tokens`.** Driven on both transports 2026-08-31:

* app-server `last`: `{inputTokens 13123, cachedInputTokens 12032, outputTokens 21,
  totalTokens 13144}` — the vendor's own total is `input + output`, so cached is
  demonstrably a **subset** of input.
* exec `turn.completed`: `{input_tokens 14228, cached_input_tokens 9984,
  output_tokens 5}` — same nesting.

Naively folding those into modelpass's parallel convention double-counts the cached
tokens. Measured on a real `~/.modelpass/runs.jsonl`, **every** Codex run was
inflated by roughly 65% — 22,655 reported against 13,695 true. That was live: it
corrupted the run log and fed `stop_at_tokens`, so guards fired early on Codex.

**The fix, and what it means for you:** both Codex mappers now subtract `cached`
out of `input`, clamped at zero, and `TokenUsage` keeps its parallel convention
untouched. A test in the Anthropic suite asserts that mapper is *not* "fixed" the
same way. So the numbers you read off `TokenUsage` follow one convention on both
runtimes — but if you are reading vendor payloads directly, or comparing a
modelpass figure against a vendor dashboard, the nesting difference is the thing
that will not reconcile. The related gap found at the same time: the exec mapper
had never read `cache_write_input_tokens` although the wire carries it; it does
now.

### 3.8 Changing reasoning effort mid-conversation, and what it does to the cache

Three questions, three answers, and modelpass keeps them apart because merging
any two of them produces a claim nobody can back:

| question | where it is answered | when it is knowable |
| --- | --- | --- |
| does this runtime take an effort setting? | `reasoning_effort` capability cell, `RUNTIME_EFFORTS` | before the run |
| could *changing* it mid-conversation keep the cached prefix? | `prompt_cache.effort_cache_continuity(runtime, model)` | before the run |
| did *this turn* actually reuse the prefix? | `terminal.effort_change_cache_preserved` | only afterwards |

This is the same *can* / *did* split `CacheEligibility` already draws, for the
same reason: no honest answer to "did it hit" exists before the bytes are sent.

**The capability is model-specific, not runtime-specific.** One vendor, one API,
three different answers — `claude-opus-5` is `supported`, `claude-sonnet-4-6` is
`unsupported`, `claude-haiku-4-5` is `unknown`. A runtime-level cell would be
wrong for most pairs it covered.

| runtime + model | verdict | mechanism | evidence (read 2026-09-22; the Anthropic rows 2026-11-10, Opus 5.6 and Sonnet 5.6 2026-12-21) |
| --- | --- | --- | --- |
| `anthropic-api` + Fable 5.2, Mythos 5.2, Fable 5.1, Mythos 5.1, Opus 5.6, Opus 5.5, Opus 5, Sonnet 5.6, Sonnet 5.5, Haiku 5.5 | `supported` | `anthropic_per_message_effort` | *"On Claude Fable 5.2, Claude Mythos 5.2, Claude Fable 5.1, Claude Mythos 5.1, Claude Opus 5.5, Claude Opus 5, Claude Sonnet 5.5, and Claude Haiku 5.5, use a per-message effort change, which keeps the prompt cache"*. Opus 5.6 and Sonnet 5.6 are on the per-message effort page's `supportedModels` list. Not on Sonnet 5.5 with `between_tools`, or on Haiku 5.5 with thinking disabled — a `role: "system"` message with empty `content` carrying `output_config.effort`, beta header `mid-conversation-output-config-2026-07-01` |
| `anthropic-api` + the other effort-capable models | `unsupported` | — | *"Changing the `output_config.effort` value always invalidates message blocks"*, and models without per-message effort return 400 `output_config.effort requires a model that supports per-turn effort` (Claude Fable 5 named) |
| `openai-api` + `gpt-6-astra` | `supported` | `openai_configuration_update` | a `{"type": "configuration_update", "reasoning": {"effort": …}}` input item with the request-level `reasoning.effort` left unchanged — *"this preserves the original prompt prefix for prompt caching"*. Astra only, single-agent mode, no adjacent updates, not with automatic compaction |
| `openai-sdk` + `gpt-6-astra` | `experimental` | `codex_configuration_update` | `openai-codex` 0.154.0 types `ConfigurationUpdateResponseItem`; no vendor statement about the cache; `model/list` carries no `supports_reasoning_effort_updates` |
| `anthropic-sdk` | `unknown` | — | no mid-session change exists to characterize: effort is set on `ClaudeAgentOptions` at session start and `ClaudeSDKClient` has no `set_effort` |
| everything else | `unknown` | — | nothing established |

**A pair absent from the table is `unknown`, and an `unsupported` needs a
citation exactly as much as a `supported` does.** An unreleased
`claude-opus-5-1` gets `unknown`, not the guarantee its name would inherit under
a family matcher and not a negative written about today's models.

**The vendor's capability and modelpass's reach are separate fields.**
`effort_cache_reachable` is `False` on every row above, including the
`supported` ones: `anthropic` 0.97.0 types message roles as `user|assistant`
with no per-message `output_config`, and `openai` 2.32.0's input union has no
`configuration_update` member. The vendors ship these mechanisms; modelpass
cannot send them yet. Reporting only the vendor's half would be the
2026-09-22 stale-string failure inverted — a consumer designing a long cached
session around an effort change that never happens.

`reasoning_effort_per_turn` is the capability cell for this, separate from
`reasoning_effort`: most runtimes take a level and fix it when the session
opens. It is answered per *transport* rather than per runtime, through the
adapter's `support_for` hook — `openai-sdk` supports it on the app-server and
not on `exec`.

**Changing effort mid-session: `session.send(message, reasoning="high")`.**
Available on `openai-sdk` over the app-server transport, which is the only
runtime where a vendor types a per-turn effort field —
`TurnStartParams.effort`, *"Override the reasoning effort for this turn and
subsequent turns"*. modelpass uses that field rather than synthesizing a
`configuration_update` item, because the installed `codex.exe` 0.151.0 contains
that string zero times (against four for `supportedReasoningEfforts`) and would
not understand one.

It is **refused, not ignored**, everywhere else: `anthropic-sdk` reads effort off
`ClaudeAgentOptions` when the session opens and has no `set_effort`, and the
`exec` transport runs one process per turn with no `TurnStartParams` to carry an
override. A turn a caller believes ran at a new level and did not is the failure
this refusal exists to prevent.

Two things follow, and they are deliberately not the same thing:

* The turn that *changes* the level emits a `reasoning_effort_changed` vendor
  event. The fold observes it the way it observes the allowance, and the
  terminal reports `effort_change_cache_preserved` from that turn's own token
  counts. Passing the level already in force is not a change: no event, no
  measurement, because nothing was asked to survive anything.
* **`send(reasoning=…)` existing is not a promise that the cache survives.** The
  capability cell above still reads `experimental` on Codex, and the receipt
  carries it on the same run that performs the change. Capability says what may
  happen; telemetry says what did.

A related gap closed with it: `_session_turn_start_params` never sent `effort`
at all, so a session ran at the server's default while its receipts reported the
level the connection stated. The stateless path had carried it since the day
effort was wired; the session path never had.

---

## 4. Post-MVP candidate: evaluate the rest of each vendor SDK's surface

**A candidate to evaluate, not a commitment.** Both vendors expose capabilities
modelpass does not model, and some of them may be worth exposing. What follows is
grounded in what has actually been observed, not in a survey of the docs.

**The observation, on the OpenAI side.** Enumerating the installed build's
supported methods (codex 0.151.0-alpha.7.1) turned up a substantial surface
modelpass drives none of:

| Method / family | What it appears to be |
| --- | --- |
| `thread/compact/start` | server-side history compaction |
| `turn/steer` | redirecting a turn while it is running |
| `thread/revert`, `thread/rollback` | undoing turns |
| `thread/items/list`, `thread/turns/list`, `thread/timeline/list` | reading a thread's contents back — directly relevant to `get_history()` on Codex (§3.4) |
| `thread/search` | search across threads |
| `thread/queue/*` | a queueing family |
| `thread/realtime/*` | an audio family |
| `account/rateLimits/updated` | a **native allowance figure**, arriving unprompted — modelpass currently infers allowance from quota markers |

Each is a candidate to *evaluate*: what it does, whether it survives a vendor
release, whether it maps onto anything in the normalized event vocabulary, and
whether a consumer wants it. Several would need capability cells of their own,
and the standing caution applies — this is experimental vendor surface behind
`capabilities.experimentalApi`, and the 0.117 → 0.151 move falsified three facts
in hours.

**The technique is worth keeping regardless: enumerating a build's methods is
token-free.** Send an unknown JSON-RPC method and the error lists every method
the build supports. That is a free capability probe for any future build, and it
is how the two `thread/inject_items` traps in §3.3 were found. Any re-verification
pass should start there rather than with the docs.

**The Anthropic side deserves the same audit, and nobody has done it.** modelpass
drives a deliberately narrow slice of `claude-agent-sdk` — the options it needs
for chat, sessions, tools, MCP and structured output. What else that SDK exposes,
and which of it maps onto something a modelpass caller could use, is an open
question that has not been investigated. Two already-visible loose threads sit in
the registry rather than in anyone's plan: `sessions_fork` is `supported` on
Anthropic (`ClaudeAgentOptions.fork_session`) and `unverified` on Codex, where
`codex exec fork <SESSION_ID>` shipped in 0.151.0 and only the subcommand's
*existence* has been checked — a cheap experiment, and the cell should move the
moment someone runs it. And on Anthropic, finer usage signals exist in the raw
`StreamEvent` payloads (`message_start` / `message_delta` usage) which modelpass
deliberately does not use yet because they are unverified against a live run.

The bar for anything in this section is the project's usual one: driven live,
dated, and recorded as a capability cell with its evidence — or left alone and
marked `unverified`, which is a real answer.

---

## See also

* [../README.md](../README.md) — what modelpass is, install, the preflight receipt,
  the scrubbed launch, the bench
* [legal/anthropic.md](legal/anthropic.md) · [legal/openai.md](legal/openai.md) ·
  [legal/google.md](legal/google.md) — the per-vendor positions, dated, not legal
  advice
* [guards.md](guards.md) — bounding what a run can spend
* the 2026-08-31 app-server transport migration record (internal)
  — the live-verified transport facts this document draws on, and the slice plan
* [§2.2a](#22a-where-the-cells-came-from-the-verification-record) above — the dated verification record behind the capability cells
* the decision log (D1–D23) and the per-phase verification write-ups are kept
  beside the code and not published: they cite private consumer repositories and
  work nobody outside can check. The reasoning they carry that a caller can act
  on is stated in this document and in the README.


## Managed conversations

`Bridge.conversations(root, *, application, application_name=None, keep_alive=False) -> ConversationStore`
is an opt-in app-owned persistence layer, separate from native runtime sessions.
The root is explicit; no default global prompt store is created. SQLite and OS locks
use the standard library only. The schema version is checked before existing data is
changed. A future schema is refused, never reset.

`ConversationStore.create(*, connection, model=None, title="New conversation", scope=None,
scope_name=None, system_prompt=None, mode="history", seed_history=()) -> Conversation`
creates a stable local id without preflight, vendor startup or spend. `model` must be
explicit or present on the connection; an unset ambient runtime default is not a
stable selection. `application` is mandatory on the store, recorded with its display
name on every conversation, and enforced on every lookup/mutation. `scope` is an
optional app-defined project/workspace id. Origin labels are metadata, not hidden
model instructions.

`store.open(id)` reopens locally. `store.list(scope=None, connection=None, model=None,
include_archived=False, limit=50, offset=0)` lists only that store's application;
omitted/None filters are unrestricted within that application. Ordering is most
recently updated first. These operations never enumerate the vendor's account-wide
sessions. Guessing another application's id yields `ConversationNotFound`.

`conversation.info` returns an immutable `ConversationInfo`; `to_dict()` is JSON-safe.
It contains id, application/application_name, scope/scope_name, title, connection,
requested model, runtime, auth mode, mode, timestamps, archive state and optional
native session id. No credentials are stored. Native ids remain None until a turn
finishes durably. Rename/archive mutate only title/archive metadata and update time;
connection/model/origin are immutable. Disabled or removed connections retain their
usual bridge refusal at send time. Runtime/auth/credential-pointer/endpoint/account
identity drift is detected before a run; default-model changes do not rebind chats.

`conversation.send(message, **controls)` / `asend(...)` stream existing `AgentEvent`s.
History mode supplies the saved instructions and successful user/assistant text to
`Bridge.chat` / `achat`, disables cross-connection failover, and permits other bridge
controls. The message and system prompt are text; text-block seed history preserves
its cache markers. Connection/model/history/instructions/auth/failover overrides on
send are refused. Native mode uses a durable vendor session. With the default
`keep_alive=False` it closes the local handle after each turn; `keep_alive=True`
retains up to four native handles in this store for subsequent sends. Retain the
store across requests and call `store.close()` on shutdown. Close refuses active
retained turns; idle handles are evicted when capacity is reached, never active ones.
No handle or callable is persisted. External native progress invalidates an older
local handle; the next turn resumes the stored vendor id instead of using stale state.

Native sends accept `timeout`, `reasoning`, `tools`, `stop_at_tokens` and
`warn_at_tokens`. Tool definitions (name/description/schema) and guard overrides are
recorded on first send and must match thereafter. Handlers are rebound for the active
turn only, so a page-reading tool can access fresh context without changing the tool
prefix or retaining another turn's closure. Async handlers are supported. Guards
remain underlying-session budgets. Cancellation/failure closes the handle and keeps
the existing uncertain-native-state refusal; there is no silent history replay.
`resume_chat(tools=...)` restores explicit in-process handlers; raw callers are
responsible for supplying the original definitions, while managed native chats compare
them before resume. Schema sessions remain the existing `Session` API. Unsupported
native runtimes are refused instead of converted to history replay. Existing history
mode chats are not migrated into native mode automatically.
Existing native session capability cells have not changed.

`conversation.turns()` returns `ConversationTurn`s with message, partial/final text,
status, timestamps, serialized observed events and optional exception type. The
journal is a UI/audit record, not a claim of the vendor's full internal transcript.
`history()` returns replayable successful messages in history mode and the runtime's
own `get_history()` in native mode. It never reconstructs native history from the
observation journal. Storage is required for this layer: a storage failure propagates
rather than silently turning a durable chat into an unrecorded one.

The per-conversation nonblocking OS lock covers sending, history reads requiring a
stable snapshot, rename and archive. A second operation raises `ConversationBusy`;
other conversations remain independent. Terminal records and lock release precede
terminal delivery, so a UI can begin its next operation immediately. `close()` on a
sync stream or `aclose()` on an async stream cancels that run and archives partial
output. Failed/interrupted turns stay in the journal but are not automatically replayed.
After a history-mode process crash the next lock holder marks running records
interrupted. A native turn with observed events but no successful completion refuses
further sends because runtime state is uncertain; it never starts a replacement native
thread under the old managed id. A native preflight failure with no observed events
can be retried. There are no automatic retries or automatic conversation migrations.
Each send inherits bridge run guards/timeouts; this layer has no additional cumulative
conversation token guard.

Offline evidence: `tests/test_conversations.py` drives real Bridge calls through
scripted stateless/session adapters, including app-origin isolation, real subprocess
locking/crash recovery, sync/async persistence, cancellation, terminal ordering and
binding drift. No live vendor call is part of this feature's verification.

Verification on 2026-11-01: the complete offline suite in the development Python
passed **2,616 tests**, with 2 skipped and 23 live tests deselected (64.38 s);
`ruff check src tests` passed. An earlier run in a consumer environment lacking
the optional Anthropic SDK failed one existing sampling test; that test passed
in isolation and in the complete development-environment run. No live model call
was made and no native runtime capability cell changed. Nine pre-existing
line-length lint findings were resolved by wrapping comments/test expressions,
with no adapter behavior or test assertion changes.


## Connection-scoped model discovery (2026-11-01)

`Bridge.models(connection: str | Connection, *, refresh=False, timeout=15)`
returns `modelpass.models.ModelCatalogue`. A group is refused: discovery names
one account, never a dynamically chosen route or a failover account.

- Default calls are offline. Subscription suggestions use the selected
  connection's `config_dir` for the Codex cache (Claude aliases remain labelled
  as aliases). API results come only from successful refreshes cached in that
  same Bridge instance; configuration changes produce a separate cache key.
- `refresh=True` for an API connection calls its explicitly authenticated SDK
  model-list endpoint. Anthropic Messages, OpenAI Responses, Gemini and
  OpenAI-compatible adapters support it. Disabled API connections cannot be
  refreshed. Subscription refresh still reads local state and launches nothing.
- Timeout is greater than zero and at most 120 seconds. Discovery disables SDK
  retries, bounds page count and model count, follows Anthropic/Gemini cursors,
  and marks partial lists as such. Vendor failures are sanitized into a
  catalogue `problem`; configuration, credential and missing-extra failures
  retain their existing typed exceptions. Clients are closed after discovery.
- Results carry vendor IDs/labels and provenance, never keys. No generation,
  inference receipt, guard consumption, failover, run log or disk cache is
  created. `exact` describes vendor provenance, not workload compatibility:
  catalogues can include embeddings, media or otherwise unsuitable chat models.

Evidence: installed SDK model-list signatures and fields inspected on
2026-11-01 (OpenAI 2.x, Anthropic 0.x and google-genai 1.x); offline adapter tests
in `tests/test_model_discovery.py` cover account/endpoint binding, pagination,
timeouts, closure, cache isolation, disabled accounts and sanitized failure.
No live account calls were made for this change.


### Latest version per series, and picking a model by name (2026-11-18)

`Bridge.models(..., versions="latest")` is now the default and returns one
entry per series, the newest; `versions="all"` returns the whole list, which is
what the call returned before this date. Any other word raises `ValueError`.

- **A series is a reading of the id string, not vendor metadata.** No models
  endpoint says which id supersedes which. `modelpass.models.parse_model_id`
  reads `gpt-6.2-sol` as series `gpt-sol`, version `6.2`, and
  `claude-opus-4-5-20251101` as series `claude-opus`, version `4.5`, snapshot
  `20251101`. A version token is one or two digits, optionally dotted; a
  trailing `YYYYMMDD` or `YYYY-MM-DD` is a snapshot.
- **An id that does not read as a series is never hidden.** `gpt-4o`,
  `o4-mini`, `llama3.1` and the Claude aliases appear under both settings. A
  longer digit run (`gpt-4-0613`, `gemini-2.0-flash-001`) is a build tag and
  stays in the series name, so a tagged build is its own series.
- Within one series the highest version wins; at one version the undated id
  wins over a dated snapshot, then the newest snapshot. The vendor's order is
  kept. The filtered catalogue keeps `source`, `exact` and `problem`, and adds a
  note counting what was left out.
- `ModelCatalogue.latest()`, `.series()`, `.versions(name)` and
  `.resolve(name, version=None)` are public. A name is a series (`gpt-sol`), its
  short form (`sol`), or an exact id. A version is matched exactly: `6` is the
  model called 6, not the newest 6.x. A miss raises `NoSuchModel` (a
  `SubpassError` and a `ValueError`) naming what the list offers.
- When a catalogue is not the vendor's complete list (`exact` false, or a
  `problem`), an unknown name with no version passes through as typed, and a
  name with a version is refused: modelpass does not assemble an id it has not
  seen. This is the Claude subscription case, where the list is four aliases.
- `Bridge.with_model(connection, name, *, version=None, reasoning=<medium>,
  timeout=15)` returns a copy of the connection with `model` and `reasoning`
  set. It is not saved. Reasoning left unsaid is `medium` where
  `reasoning_effort` reads `supported` for the runtime and nothing where it
  does not; a stated level goes through the connection's existing validation,
  and `None` states nothing. An API connection whose list this Bridge has not
  fetched is fetched once, metadata only, as `models(refresh=True)` does. A
  group is refused.
- The bench playground picker shows the latest per series; `?versions=all`
  shows the whole list.
- `modelpass models NAME [--all] [--series NAME] [--timeout SECONDS]` prints
  the same lists. Because a CLI run is one Bridge with an empty cache, an API
  connection is always asked for its list, as `models(refresh=True)` does; a
  subscription still reads local state only. Exit status is non-zero only when
  there is a `problem` and nothing to show. Held by `tests/test_cli.py`.

Evidence: ids read on 2026-11-18 from the Codex model cache (written by codex
0.169.0: ten visible GPT ids across 6.2, 6.1, 6 and 5.6) and from the
`anthropic-api` models endpoint (15 ids), both metadata only. Offline tests in
`tests/test_model_versions.py` hold the parsing, the filter, name and version
resolution and `with_model`. No generation was requested. No capability cell
changed. The OpenAI API and Gemini lists were not read; their ids are covered
by parser cases only.

### Short model names as model ids (2026-11-25)

A short series name is accepted wherever a model id goes: `model=` on a call, a
session, `preflight`, `input_support` or `start_research`, and a connection's
`model` key.

| Runtime | Names | What is sent |
|---|---|---|
| `openai-sdk`, `openai-api` | `sol`, `astra`, `terra`, `luna` (also `gpt-sol`) | the newest id of the series in the connection's list |
| `anthropic-api` | `haiku`, `sonnet`, `opus`, `fable` (also `claude-opus`) | the newest id of the series in the connection's list |
| `anthropic-sdk` | the same four | the bare lower-case alias; the runtime picks the model |

- Case and surrounding space are ignored. A versioned id of one of these series
  (`GPT-6.1-Sol`, `Claude-Opus-5-5`) is lower-cased and keeps its version. A
  name from the other vendor, every other string, and every other runtime is
  sent as written.
- "Newest" is by the reading of ids described above. `openai-sdk` reads the
  Codex cache file. An API runtime uses the list this Bridge holds and requests
  it once, metadata only, if it holds none; `achat` and `aask` make that request
  off the event loop. A disabled connection is asked nothing and keeps the name.
- The request, its receipt and its run log line carry what was sent. When that
  differs from what was written, the receipt adds a note such as `model 'Sol'
  was read as 'gpt-6.2-sol', the newest in its series`. On `anthropic-sdk` the
  note stops after the alias, because modelpass chose no model. The stored
  connection keeps the name.
- A managed conversation reads the name once, when it is created, and stores
  the result: an id, or on `anthropic-sdk` the alias, which that runtime may
  later resolve to a newer model.
- A failover on the same runtime reads a name given on the call against the
  target's own list.
- When a list is missing, unreadable or has no such series, the call raises
  `NoSuchModel` before the preflight. `input_support` reports it in `detail`,
  and a failover reports it on the first leg's terminal.

Evidence: offline tests in `tests/test_model_names.py`. The `openai-sdk` list
was also read on 2026-11-25 from a cache written by codex 0.171.0. Neither API
list was read live for this change. No generation was requested, so nothing was
shown to be accepted by a vendor, and no capability cell changed.


### Subscription desktop-chat verification (2026-11-01)

`tests/test_background.py` checks Windows flags at the private loop boundary and
unchanged non-Windows options. `tests/test_conversations.py` checks native reuse,
per-turn handler refresh, fixed definitions, isolation, async sends, external
progress, bounded retention, cancellation and explicit shutdown through real Bridge
and Session objects with fake vendor adapters. `tests/test_sessions.py` verifies
handler reattachment through resume. The installed Claude Agent SDK's
`SubprocessCLITransport.connect` uses AnyIO/asyncio; its client supports retained
streaming queries and launch-time MCP tools. No live model calls or allowance were
used. Vendor latency and the user's visual desktop check remain separate validation.

Completed offline sweep for this batch: **2,594 passed, 40 skipped, 23 live tests
deselected** (pytest exit 0). `ruff check src tests` passed. The offline sampling
fixture now explicitly marks its already-injected fake API transport available,
so the run-log test does not depend on an optional installed vendor SDK. Its
sampling/run-log assertions remain unchanged. No live vendor requests were made.

## Native web search and hosted research (2026-11-17)

`Bridge.chat`, `ask`, `achat`, `aask` and `preflight` accept
`web=WebOptions(...)` or a mapping with the same keys. This is an explicit
request to enable the runtime's own web tools. modelpass itself fetches
nothing. On the API runtimes and Codex the tools run on the vendor's side. On
`anthropic-sdk` they are Claude Code's `WebSearch` and `WebFetch`, and
**`WebFetch` runs in the local Claude Code process**: it is permitted only for
the hosts of the URLs in `fetch_urls` (`WebFetch(domain:<host>)` rules), and
`fetch_urls` refuses `localhost`, single-label and `.local`/`.internal` names,
and private, loopback or link-local addresses on every runtime.

```python
from modelpass import Bridge, WebOptions

bridge = Bridge()
answer = bridge.ask(
    "claude-api",
    "Research the latest Python release using official sources.",
    model="claude-haiku-4-5",
    web=WebOptions(require_search=True, require_citations=True),
    allow_failover=False,
    timeout=120,
)
print(answer.text)
for citation in answer.citations or ():
    print(citation.url, citation.title)
```

`WebOptions` has `search` (`provider_default`, `live`, `cached`, `off`),
`fetch_urls`, `search_allowed_domains`, `search_blocked_domains`,
`require_search` and `require_citations`. Sequences become immutable tuples.
Malformed values raise locally. A fetch URL is appended to the current user
message and enables the runtime's native URL-reading tool. Offering a URL
does not guarantee that the model reads it. `live` permits external access
without promising cache bypass or freshness.

| Runtime | Search | Cache-only | URL tool | Search domains | Native answer citations | Hosted jobs |
| --- | --- | --- | --- | --- | --- | --- |
| `anthropic-sdk` | Yes | Refused | WebFetch | Refused | Refused | Refused |
| `openai-sdk` | Yes, app-server | Yes | Refused as a separate option | Allowlist, search results only | Refused | Refused |
| `anthropic-api` | Yes | Refused | Web fetch | Allowlist or blocklist | Yes | Refused |
| `openai-api` | Yes | Yes | Refused as a separate option | Allowlist or blocklist | Yes | Unimplemented (Responses background) |
| `google-api` | Yes | Refused | URL Context | Refused | Yes | Unimplemented (Interactions) |
| `openai-compatible` | Refused | Refused | Refused | Refused | Refused | Refused |

This table describes implemented mappings held by offline tests. **The
`anthropic-sdk`, `openai-sdk` and `anthropic-api` rows were driven against the
vendors on 2026-11-18** (record below). The `openai-api` and `google-api` rows,
and both hosted-job backends, remain **live-unverified**. The capability cells
report adapter implementation with dated SDK evidence, and each says whether it
has met a vendor. `receipt.web` includes requested options, effective search
mode and that runtime's live-verification status (`verified 2026-11-18` or
`untested`).

A search domain list restricts **search results**, as the option's name says.
It is not a network boundary. On `openai-sdk` the model can also open pages, and
an opened page is not checked against the list: in the live drive an allowlist
of `python.org` returned only `python.org` search results, and the same run then
opened pages on two other hosts. Opened pages are reported in `Answer.sources`
and as `open_page` activity, so a caller can see it happen.
Support still depends on the chosen model, account policy and installed runtime.
Unknown vendor restrictions become the existing error terminal when discovered.

Explicit unsupported controls raise `CapabilityNotSupported` before preflight.
Codex `transport="exec"`, session web options, and web combined with caller
functions, MCP or schemas are outside this initial contract. Other built-in
tools remain disabled on the isolated subscription call paths. A configured
failover target must accept the same web options before the primary starts.

`require_search=True` requires an observed completed native search. A model
answering without invoking the tool ends with an error terminal. Search
completion can have zero useful results and proves no answer's correctness.
`require_citations=True` requires native answer citation evidence. Tool result
URLs and model-written Markdown links alone cannot satisfy it. Non-OK outcomes
keep their original status. `ask` and `aask` raise on a failed requirement.

`WebActivityEvent` reports native search/fetch/open/find observations where
available. `WebEvidenceEvent` carries sources, citations, errors and provider
presentation data. `Answer.sources` and `Answer.citations` deduplicate these
records, with `None` meaning unavailable and `()` meaning a supported collection
was empty. Sources carry a URL and optional title. Citations also carry cited
text when supplied. Offsets are deliberately absent from the initial shape.
Gemini search suggestions remain in `web_presentation`. Preserve the provider's
links and presentation requirements when rendering a grounded answer.

Anthropic Messages uses `web_search_20250305` and `web_fetch_20250910`, which
avoid introducing code execution. Server `pause_turn` continues with the
assistant content intact. Tool errors remain available in web evidence. Fetch
document citations resolve through the native document index, accounting for
input documents. A completed search observation is distinct from a billable
query count. Existing token guards retain their existing scope and cannot cap
remote search fees.

### Research options and their status (2026-11-18)

**Hosted research jobs are unimplemented.** `start_research`, `get_research`
and `cancel_research` exist and have offline tests, but neither backend has
ever completed a real job: there is no OpenAI API credit and no Gemini key to
drive them with, and this was the part of the web work where review found the
most defects. Until one has been driven, treat the three methods as a draft,
not as a feature. Their `research_jobs` capability cells read `unverified`,
not `supported`, and nothing else in the library depends on them.

| Research option | Status |
| --- | --- |
| A research-style question on an ordinary web search call (`ask(..., web=WebOptions(...))`) | **Supported** on `anthropic-sdk`, `openai-sdk` and `anthropic-api`, live-verified 2026-11-18. The model runs several searches and opens pages in one blocking call. |
| The same on `openai-api` and `google-api` | Offline-tested, live-untested. |
| Hosted research jobs on `openai-api` (Responses background mode) | **Unimplemented.** Code exists and is offline-tested; it has never run against the vendor. |
| Hosted research jobs on `google-api` (Interactions Deep Research agents) | **Unimplemented.** As above. |
| Hosted research jobs on `anthropic-sdk`, `openai-sdk`, `anthropic-api` | **Not supported.** Refused before anything is sent. No hosted job surface is wired for them. |
| Anything on `openai-compatible`, `google-cli`, `google-sdk` | **Not supported.** Refused. |
| The vendors' consumer research products (Claude Research, ChatGPT Deep Research) | **Not supported.** Neither is reachable through a subscription runtime or an API modelpass drives. |

What works today for research is the first row: an ordinary web search call.
In the live drive the Claude subscription ran two searches and Codex ran three
searches and opened two pages before answering, with no job interface involved.
It blocks until the answer is ready, so give it a generous `timeout=`.

The rest of this subsection describes the draft job interface as written.

Hosted jobs use a separate lifecycle, on the two API connections shown in the
table. These backends are **unimplemented in the sense above**: written,
offline-tested, never run.

```python
from modelpass import ResearchJob

job = bridge.start_research(
    "gemini-api",
    "Research the current distribution options for an independent musician.",
    agent="deep-research-preview-04-2026",
)
saved = job.to_dict()  # Persist this in the application's own storage.
snapshot = bridge.get_research(ResearchJob.from_dict(saved))
if snapshot.status == "completed":
    print(snapshot.result.text)
# bridge.cancel_research(job) explicitly requests remote cancellation.
```

`start_research` returns `ResearchJob`, with an initial receipt, and requires an
OpenAI `model=` (or a configured model) or an explicit Gemini `agent=`.
`get_research` and `cancel_research` return `ResearchSnapshot`, with normalized
and original statuses, receipt, available partial result and usage metadata.
Each method's positive finite `timeout=` bounds that API operation. Polling
timeout leaves the remote job running. There is no automatic polling loop.

Job handles serialize without credentials or receipts. Retrieval and cancellation
stay on the original named connection and verify the runtime, endpoint and
credential fingerprint. Renaming or materially changing that connection can
prevent retrieval. Jobs never fail over or retry. A failed submission without a
returned ID reports an unknown remote outcome. Local token guards are refused
for detached jobs. Provider retention controls how long a job is retrievable.
Gemini gets an explicit search/URL Context tool list. Both backends use provider
storage for background work. Gemini's secondary Interactions client's retries
are explicitly disabled because google-genai 1.73.1 maps its one-attempt
GenerateContent setting to a one-retry Interactions setting.

Verification record dated 2026-11-17 follows.

| Surface | Evidence and result |
| --- | --- |
| Offline web and job contracts | `tests/test_web.py`, `tests/test_research.py` and serialization tests. Fake transports verify native tool wire mappings, required evidence, fetch citation indices, refusals, job identity binding, polling, cancellation and submission ambiguity. |
| SDK surfaces read | Claude Agent SDK 0.2.180 tool options and result blocks, Anthropic 0.97.0 search/fetch parameter types, OpenAI 2.32.0 Responses methods, google-genai 1.73.1 grounding/URL types and Interactions methods. Codex's documented app-server webSearch items and configuration are linked in `web-research-design.md`. |
| Anthropic subscription, Haiku | Attempted on 2026-11-17 and blocked by that workspace before a run. **Driven 2026-11-18**, below. |
| OpenAI subscription, Luna | Attempted on 2026-11-17 and blocked by that workspace before a run. **Driven 2026-11-18**, below. |
| Anthropic API, Haiku | Attempted on 2026-11-17 and blocked by that workspace before a request. **Driven 2026-11-18**, below. |
| OpenAI API and Gemini | Left live-untested at the owner's request, again on 2026-11-18: no OpenAI API credit and no Gemini key. Offline coverage only, including their hosted job lifecycles. |
| Full test suite | Hung in the 2026-11-17 workspace. Run to completion on 2026-11-18. |

### Live verification record (2026-11-18)

Driven at the owner's instruction, one stateless call per row, through
`Bridge.chat` with `allow_failover=False`. Models: `claude-haiku-4-5` on
`anthropic-api`, the `haiku` alias on `anthropic-sdk`, `gpt-5.6-luna` on
`openai-sdk` through codex-cli 0.151.0. Every row ended with an `ok` terminal
unless it says otherwise.

| Runtime | What was asked | What came back |
| --- | --- | --- |
| `anthropic-api` | search, `require_search` and `require_citations` | One search, 9 sources, 1 native citation with title and cited text. 10,782 tokens, 5 s. |
| `anthropic-api` | search with `search_allowed_domains=("python.org",)` | On-topic query: 10 sources, all `python.org` hosts. Unrelated query (Olympic history): 3 searches, the only source was `mail.python.org`, and the model said it could not answer. The list is enforced. |
| `anthropic-api` | search with `search_blocked_domains=("wikipedia.org",)` | 9 sources, none from `wikipedia.org`. |
| `anthropic-api` | `search="off"`, one `fetch_urls` entry, `require_citations` | Fetch started and completed, 1 source, 1 citation carrying the document title. **39,275 tokens for one page**: a fetched page is billed as input, and no token guard caps it before it is spent. |
| `anthropic-sdk` | search, `require_search` | 2 searches, 22 sources. The result arrived as `Web search results for query: "..."` then `Links: [...]`, the form the reader parses. |
| `anthropic-sdk` | `search="off"`, one `fetch_urls` entry | Fetch started and completed; the fetched URL is the source. |
| `anthropic-sdk` | the same, with the prompt asking for a fetch of `example.com` instead | The tool result was an error, "Claude requested permissions to use WebFetch, but you haven't granted it yet", and the activity read `failed`. The per-host rule holds. |
| `openai-sdk` | search, `require_search` (default mode, `cached`) | 1 search, 16 sources from the item's `results`. The `webSearch` item matched the schema it is read by. |
| `openai-sdk` | `search="live"` | 1 search, 16 sources; `receipt.web` reported `live`. |
| `openai-sdk` | search with `search_allowed_domains=("python.org",)` on an unrelated query | 3 searches whose results were `python.org` hosts only, one of them empty; then 2 `open_page` actions on `olympics.com` and `en.wikipedia.org`. Search results are restricted; opened pages are not. |
| `openai-sdk` | search with `model="gpt-6-luna"` | Error terminal carrying the vendor's 400: "The 'gpt-6-luna' model is not supported when using Codex with a ChatGPT account". Nothing was spent. The same connection ran `gpt-5.6-luna`. |

What the drive changed in the code, each held by a test in `tests/test_web.py`:

- A completed Claude Code `WebFetch` now names its URL as a source. It returned
  the page text and no source record, so `Answer.sources` was empty.
- Reading an Anthropic response no longer prints a
  `PydanticSerializationUnexpectedValue` warning per block to stderr.
- `receipt.web` reports each runtime's own live status in place of a fixed
  `untested`.
- The capability notes say `live-verified 2026-11-18` on the cells above and
  `live-untested` on the rest.

Not exercised, and still unverified on the driven runtimes: that `cached` mode
on Codex makes no live request (it cannot be observed from the client); whether
Claude Code follows a redirect off an allowed fetch host; `require_search`
failing against a model that declines to search; and async calls, which share
the adapters' code paths but were not driven.

### Review fixes (2026-11-18)

A review of this section's code against the installed SDKs found the offline
fixtures had mirrored the implementation rather than the vendors' shapes. Fixed,
each with a test in `tests/test_web.py` or `tests/test_research.py` that failed
before:

- **Gemini research snapshots.** A text output with no citations raised
  `TypeError` (the SDK dumps `"annotations": None`). Search queries were read
  from `queries` instead of `arguments.queries`, so the search count was always
  zero and every `require_search=True` job read as failed. Search suggestions
  were read from the wrong level and are now kept from each `result` entry.
  Shapes read from google-genai 1.73.1.
- **Gemini GenerateContent evidence.** A grounding chunk that is not a web
  chunk, or a support without a segment, raised `AttributeError` and ended the
  run as a failure. A chunk with no web metadata now emits no evidence event,
  where it emitted an empty one per streamed chunk.
- **OpenAI Responses.** `external_web_access` is sent only when the caller
  states `live` or `cached`; `provider_default` sends a bare `web_search` tool.
  That field and `filters.blocked_domains` are in the vendor's web search guide
  (read 2026-11-18) and absent from openai 2.32.0's `WebSearchToolParam`, which
  passes them through untyped. Server acceptance is live-unverified.
- **Anthropic Messages.** A fetched document's citation keeps its
  `document_title`. A failed or empty fetch result is an error entry, not a
  crash.
- **Claude Agent SDK.** WebSearch results arrive as prose with a JSON list
  after `Links:`; that list is now read, so `Answer.sources` is populated where
  it was always `None`. Format read from the CLI bundled with claude-agent-sdk
  0.2.180. `WebFetch` is allowed per supplied host instead of unrestricted.
- **`WebOptions`.** `search="off"` with no `fetch_urls` is refused; it used to
  reach the API runtimes as an empty tool list. Non-public fetch hosts are
  refused.
- **Research submission.** A client with no job interface reports that nothing
  was submitted, where it reported an unknown remote outcome.

### What a failure looks like (2026-11-18)

These paths have not met a live vendor, so the contract for failure matters
more than usual. Every failure on them is one of the following, and none is a
bare `TypeError`, `AttributeError` or `KeyError`:

| What went wrong | What is raised or returned |
| --- | --- |
| A malformed `WebOptions` value, an unknown option key, a non-public fetch host, a malformed saved `ResearchJob` | `ValueError`, naming the field or key, before anything is sent |
| An option this runtime cannot honour, or web combined with caller tools, MCP or a schema | `CapabilityNotSupported`, before anything is sent |
| The vendor rejects the request or the run fails | the existing error terminal; `ask`/`aask` raise `VendorRunFailed` |
| `require_search` or `require_citations` not met | the same error terminal, with the reason |
| **The vendor's response has a shape modelpass cannot read** | **`WebEvidenceUnreadable`** |
| Research submission fails after the request left | `VendorRunFailed`, "remote submission outcome may be unknown" |
| Research submission fails before anything left | `VendorRunFailed`, "nothing was submitted" |
| A job's connection was removed, or its endpoint or credential changed | `NoSuchConnection`, `InvalidConnection` |

`WebEvidenceUnreadable` is new. It is an `AdapterFailed`, and so a
`SubpassError`: it means modelpass misread a vendor, which is a bug to report.
Its message names the runtime, the part of the response, the underlying error
and the response's top-level keys. It never includes a query, a URL or any text
from the response. **The run or job may have completed and been billed**: only
reading its web evidence failed. It carries `runtime`, `what` and `shape`.

It is raised by one boundary around each reader rather than by guards on each
field, so a shape nobody anticipated is still covered. A sweep of malformed
shapes through every reader, the fold-side observer and the job snapshot found
raw errors at 23 sites before this change and none after;
`tests/test_web.py::test_a_malformed_vendor_response_is_never_a_bare_python_error`
and `tests/test_research.py::test_an_unreadable_job_response_names_the_job_and_is_not_a_bare_error`
hold a part of that sweep.

Also settled on 2026-11-18:

- **The refusals and the capability table agree, and a test holds it.**
  `validate_web` still gives the specific reason where one is known, and now
  ends by refusing any option whose capability cell is not `supported`.
  `google-cli` and `google-sdk` read unsupported but were not refused; they are
  now. `test_the_capability_table_and_the_refusals_agree` checks every runtime
  against every option.
- **Each web capability cell has its own note**, naming the test that holds
  its wire shape and the surface it was read from, or the refusal. The first
  version wrote one sentence into all 48.
- **Codex's `webSearch` item is read as its schema defines it.** Read from
  `codex app-server generate-json-schema` (codex-cli 0.151.0), which runs
  locally: `id`, `query`, a nullable `action` of type `search`, `openPage`,
  `findInPage` or `other`, and an opaque `results` array. Action names are put
  into Responses' spelling (`open_page`, `find_in_page`) so
  `WebActivityEvent.action` is one vocabulary, and `results` now feeds
  `Answer.sources`.

Still open after the 2026-11-18 live drive, all on runtimes that were not
driven: whether the OpenAI server accepts `external_web_access` and
`filters.blocked_domains` as its guide documents them; whether a Gemini
research agent honours the explicit tool list; and both hosted-job backends end
to end. Whether Claude Code follows a redirect off an allowed fetch host is
open on a driven runtime.

The opt-in smoke tests in `tests/live/test_web_live.py` use existing configured
connections and the low-cost Haiku and Luna models (`gpt-5.6-luna` by default,
the Luna that codex-cli 0.151.0 will run). The test is excluded from
normal runs and checks actual native tool evidence. Run it from an environment
with the required account-directory and network access. Select the connection
names with the corresponding `MODELPASS_WEB_*_CONNECTION` variables when needed.

```powershell
$env:SUBPASS_LIVE_TESTS = '1'
$env:MODELPASS_WEB_ANTHROPIC_API_CONNECTION = 'claude-api'
python -m pytest -m live tests/live/test_web_live.py
```
