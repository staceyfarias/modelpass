# Changelog

Notable changes to modelpass (called `subpass` through 0.1.1). Dates are the day the
work landed.

## Unreleased

### Added

- **Cache writes by lifetime** (2026-12-30). `TokenUsage.cache_writes_by_ttl` splits
  `cache_write_tokens` as the vendor reported it: `5m` and `1h` on both Claude
  runtimes, `30m` and `12h` on `openai-api`. `None` where the vendor reports no
  split. It is in no total, and the run log is unchanged.
- **A cache lifetime on a Claude subscription** (2026-12-30). `promptCache` and
  `promptCacheTime` take `"5m"` and `"1h"` on `anthropic-sdk`, and `promptCache =
  "none"` turns its caching off; all three were refused before. The choice goes to
  Claude Code when it starts, for single calls and sessions, and beats the hour a
  session gets otherwise. The receipt says when the program is too old to read it.
  Not yet driven live.
- **`Bridge.with_prompt_cache(connection, value)`** (2026-12-30) returns an unsaved
  connection set to one cache mode or lifetime, so the lifetime can be chosen per call.
- **`CacheStatus`: when a cached prompt probably expires** (2026-12-30), on
  `TerminalEvent.cache_status`, `Answer.cache_status` and `Session.cache_status`. It has
  the tokens read and written, the lifetime and how it is known, and `expires_at`,
  counted from the start of the last request. `state()` recommends what to show, with a
  color: off (none), warm (green), uncertain (orange) or expired (red).
  `next_change_at()` says when that changes, and `after()` combines two statuses and
  says whether the last estimate held. An estimate: no vendor offers a lookup.
- **`UsageEvent.request_started_at`** (2026-12-30), the start of the vendor request a
  usage report is about, where the adapter knows it.

### Changed

- **`promptCacheTime = "auto"` on a Claude session pins nothing** (2026-12-30). It
  means the vendor's own lifetime, but the session was still given 1 hour.
- **A session's receipt no longer claims a 1-hour cache it will not get**
  (2026-12-30). Where `FORCE_PROMPT_CACHING_5M` or `DISABLE_PROMPT_CACHING` is set in
  the environment, `Receipt.cache.ttl` is `None` and `ttl_detail` names the variable.
  The launch itself is unchanged.

### Fixed

- **OpenAI cache writes are counted** (2026-12-30). `openai-api` always reported
  `cache_write_tokens` as `0` and left the writes inside `input_tokens`. They are now
  taken out of `input_tokens` and reported. Totals do not change. Read from the
  vendor's prompt-caching guide, not yet seen on a live call.

- **Cancelling an async call on a subscription runtime no longer loses a thread**
  (2026-12-26). The executor thread waiting for the next event was never woken, so
  each cancelled `aask`, `achat` or `asend` kept one, `asyncio.run` could not
  finish, and once the pool held nothing else the cancel itself hung.
- **Stopping a long Claude answer early is prompt** (2026-12-26). On
  `anthropic-sdk`, closing or timing out a run with more than 256 events unread
  took up to 40 seconds and left the run and its child process alive. A slow
  reader still holds a running answer back at 256 events; a run being stopped is
  not held.
- **An API key an endpoint repeats is taken out of what modelpass says**
  (2026-12-26). A gateway that answers `invalid key sk-...` put the key in the
  terminal's `reason`, a failed probe's receipt, `vendor_event` data and
  modelpass's own exceptions, and a `typesafe-api` key with a newline in it was
  quoted back by the standard library. On every API runtime the key now reads
  `<redacted>` there, and in the message of the vendor exception behind an error.
  The vendor's own request and response objects on that exception are not changed.
- **One failed read of `secrets.toml` no longer costs the other keys**
  (2026-12-26). Saving, removing or renaming a key read an unreadable file as "no
  secrets" and then replaced it. Only a missing file means that now; one that
  cannot be read, is not TOML, or holds something other than a table per entry
  stops the change with `ConfigError` and is left as it was.
- **Tokens on a Claude subscription were counted more than once** (2026-12-24).
  On `anthropic-sdk` one reply arrives as several messages, one per content block,
  and each repeats the whole reply's usage; modelpass added them all. A 12-turn
  conversation with tools reported 335,733 input tokens where its replies came to
  189,132. Usage is now counted once per reply, by the reply's id, in runs and in
  sessions. **`TokenUsage` on this runtime reads lower than before**, the
  terminal's included, and `stop_at_tokens` and `warn_at_tokens` no longer fire
  early; a limit raised to allow for the old counts can come down. Counts saved
  from earlier versions are too high for any run whose replies had more than one
  block. The API runtimes were not affected.

## 0.4.0 — 2026-12-21

### Added

- **A cache check on every route** (2026-12-21; tests only). `tests/cache_reuse.py`
  sends one long document with a different question each call and fails when a route
  does not read it back; it runs as a command on your own subscriptions, or as
  `tests/live/test_cache_reuse_live.py`. Against 0.3.0 it fails on the Claude
  subscription, which is the fault 0.3.1 fixed. Results: `docs/cache-reuse.md`.
- **Claude Opus 5.6 and Sonnet 5.6** (2026-12-21). On `anthropic-api`:
  `effort_cache_continuity` reads `supported` for `claude-opus-5-6` and
  `claude-sonnet-5-6`, from the vendor's per-message effort page, and Sonnet 5.6
  takes the 512-token cache floor Opus 5.6 already had. Read from the vendor's
  pages; both ids answered on `anthropic-api` the same day (see the 2.x entry
  below). Driven on `anthropic-sdk` the same day: one `claude-sub` call
  to each id answered, the receipt named the id asked for, and the runtime
  printed no `unrecognized_model` warning.

### Changed

- **`anthropic-api` moves to `anthropic` 2.x: the extra is now
  `anthropic>=2,<3`** (2026-12-21, owner decision; was `>=0.40,<1`). Run against
  2.24.0. An older install is refused with the usual install hint. What a
  caller sees:
  - **No `temperature`, `top_p` or `top_k` on any Claude model.** 2.x sends API
    version `2026-10-21`, which takes none of them, and its request has no such
    arguments. Each is dropped and named on the receipt. `max_output_tokens` and
    `reasoning_effort` go as before. The per-family rules (one of
    `temperature` / `top_p` on the 4.x models; all three removed once an effort
    was asked for) are gone. `sampling_controls` stays `supported` on this
    runtime for reasoning effort only.
  - **The wire is unchanged for the key.** 2.x sends an API key as
    `Authorization: Bearer`; modelpass keeps it in `x-api-key` and still sends
    no `Authorization` header, so a `baseUrl` gateway sees what it saw before.
  - **Nothing new comes from the environment.** Headers in
    `ANTHROPIC_CUSTOM_HEADERS` are omitted, tracing from the
    `ANTHROPIC_OPEN_TELEMETRY*` variables is off, and
    `ANTHROPIC_WEBHOOK_SIGNING_KEY` is not kept on the client.
  - **Two stop reasons are errors, not `ok`:** `schema_enforcement_failed` (a
    structured answer that did not match its schema) and
    `model_context_window_exceeded`.
  Driven live on 2.24.0 the same day, on an API-key connection: one call each
  to `claude-sonnet-5-6` and `claude-opus-5-6` with a temperature asked for
  (answered, the temperature dropped and named on the receipt), one `schema=`
  call and one `achat` call on `claude-sonnet-5-6`. All four ended `ok`.
  `tests/live/test_anthropic_api_live.py` itself has not been run on 2.x. The
  per-message effort notes still describe 0.97.0 and were not re-read.
- README and §3.6: on the ChatGPT subscription a shared document in **one-shot**
  calls is read back only sometimes (measured 2026-12-21). A conversation reads it
  on every turn.

## 0.3.1 — 2026-12-21

### Fixed

- **A shared document is now cached on a Claude subscription** (2026-11-09). On
  `anthropic-sdk`, a breakpoint in the first user message (`cache_control` or
  `PROMPT_CACHE_MARKER`) moves the text before it into the system prompt, where
  Claude Code ends its own cached prefix. Before, the breakpoint was dropped and the
  message flattened, so a document followed by a varying question was written to the
  cache on every call and never read: one consumer's 800 calls wrote 7.46M cache
  tokens and read 51k. Calls that share a document now share a system prompt. The
  receipt notes the move. `cache_breakpoints` on this runtime stays `unsupported`,
  since the SDK still has no field for a marker. See `prompt_cache.SYSTEM_PREFIX_RUNTIMES`,
  README "Prompt caching on a Claude subscription" and §1.9a. Not yet done for
  `openai-sdk`, pending a measurement.
  Measured on `haiku`, 2026-12-21, a ~9,000-token document: on 0.3.0 the second
  call read 0 tokens and wrote the document again; now it reads 8,858 and
  writes about 650. **Moved text is read as system prompt**: do not mark a
  document from a source you do not trust (README, *Prompt caching on a Claude
  subscription*).

## 0.3.0 — 2026-12-21

### Changed

- **Subscription connections run the desktop app's own program by default**
  (2026-11-30, owner decision; reverses D2's "`PATH` only" for these programs).
  `openai-sdk` runs the Codex desktop app's `codex.exe`, found through the MSIX
  package's install folder in the registry; `anthropic-sdk` runs Claude
  Desktop's own verified Claude Code. Without the app, each falls back to what
  it ran before (`PATH` for Codex; the SDK's bundled `claude`, then `PATH`).
  Windows only for now. The receipt's `codex binary:` / `claude binary:` line
  now says why that program was chosen. Found after a live run on the npm 0.151
  Codex was refused `gpt-6.2-sol`, which the app's 0.171 catalogue lists.
- **`options={"codex_bin": ...}` and `options={"cli_path": ...}` are refused**
  (2026-11-30): a client app never chooses the program. The preflight says to
  set `program` on the connection instead. The `OpenAIAdapter(codex_bin=...)`
  constructor seam stays, for tests and embedders that build their own adapter.
- `anthropic-sdk` checks the executable selected by `options={"cli_path": ...}`
  for login and version, and uses that version for cache TTL checks (2026-11-26).
- **`Bridge.models` shows the latest version of each series by default**
  (2026-11-18). `versions="all"` returns the whole list, as the call did before.
  The bench playground picker follows, with `?versions=all` for everything. A
  model whose id does not read as a series is never hidden.

### Added

- **PDFs and plain text on the Claude subscription: `document_input` on
  `anthropic-sdk` also carries `application/pdf` and `text/plain`** (2026-12-21).
  A `DocumentBlock` of either in the current user message goes out as the
  `document` block `anthropic-api` sends, `title` included, beside images and text
  in the caller's order; `schema=` still works. Refused before preflight: any other
  type, `text/plain` that is not UTF-8, and any file in `history`. The refusal
  messages now name the three kinds carried. Sessions still take text.
  Live-verified the same day on `haiku` (`tests/live/test_sdk_images_live.py`).

- **Pictures on the ChatGPT subscription: `document_input` on `openai-sdk` is
  `supported` for `image/*`** (2026-12-21). `Bridge.chat` / `Bridge.ask` write each
  image of the current user message to a temporary file the run owns and send it
  as a `localImage` item on the app-server's `turn/start`, its text beside it in
  order; `schema=` still works. Refused before preflight: any other type, an image
  in `history`, an image that is not PNG, JPEG, GIF, WebP or BMP by its first bytes
  (Codex drops one it cannot decode and still reports success), and any document
  with `options={"transport": "exec"}`. `InputSupport.carries_files` is now `True`
  on this runtime. Sessions still take text. Live-verified the same day on
  `gpt-6.2-sol` (`tests/live/test_codex_images_live.py`).

- **Pictures on the subscription: `document_input` on `anthropic-sdk` is `supported`
  for `image/*`** (2026-12-20). `Bridge.chat` / `Bridge.ask` send a `DocumentBlock`
  of `image/*` in the current user message as an `image` content block in one
  streaming-input user message, its text beside it in order; `schema=` still works.
  Other types and images in `history` stay refused before preflight (new adapter
  hook `Adapter.check_documents`). Sessions still take text. Live-verified the
  same day on `haiku`
  (`tests/live/test_sdk_images_live.py`).

- **`Bridge.decide` and the `typesafe-api` runtime** (2026-12-15). A decision
  model answers typed questions about a block of state with probabilities and
  generates no text, so it has its own door: `bridge.decide(connection, state,
  questions)` and `adecide`, returning a frozen `Decision`. The questions are
  `YesNo`, `Choice` (2 to 255 options) and `Score` (2 to 10 ordered levels); the
  answers are `YesNoAnswer` (a probability), `ChoiceAnswer` and `ScoreAnswer`,
  under the caller's own names and in the caller's order. modelpass applies no
  threshold. A decision is one run through the existing pipeline, so it has the
  receipt, the stamped terminal, the run-log line, token guards, `timeout=` and
  the retry verdict; an ending that is not `ok` raises, as on `ask`. No failover
  is followed from a decision.
  - `Runtime.TYPESAFE_API` (`typesafe-api`, vendor `typesafe`) drives TypeSafe's
    `POST /v1/systemone` (Jev), read from the vendor's OpenAPI document 0.2.0 on
    2026-12-15. It needs no extra: the request is one JSON POST made with the
    standard library, once, with no redirect followed. Proxy environment
    variables are not read on this runtime. `box` questions and image assets are
    not sent. `options={"long_context": True}` sends the vendor's long-context
    header. `modelpass connect typesafe --api-key-env NAME --model jev-latest`
    writes a connection.
  - `Capability.DECISIONS` (`decisions`) is `supported` on `typesafe-api`,
    live-verified 2026-12-15 against `jev-1.14.0`, and on `openai-api` (below);
    it is a checked `unsupported` on every other runtime, where `decide` is
    refused before anything is sent.
    Nothing emulates a decision model with a chat model. On `typesafe-api`,
    `chat` and nearly every other cell are checked absences, so `chat`, `ask`
    and the session constructors are refused there.
  - `DecisionEvent` (`type: "decision"`) is a new event, emitted once before the
    terminal of a decision run and by no chat run. `RunRequest.decision` is new
    and `None` on every chat call. `EVENT_TYPES` and the `AgentEvent` union gain
    the event; a consumer that exhausts either will see it.
  - The live half is `tests/live/test_typesafe_api_live.py`, gated on
    `SUBPASS_LIVE_TESTS=1` and `MODELPASS_LIVE_TYPESAFE_API_KEY`.
- **`Bridge.decide` on `openai-api`: OpenAI's Decisions API** (2026-12-15). The
  same call and the same `Decision`, over `POST /v1/decisions`. Live-verified
  2026-12-15 against `gpt-6-luna`.
  - A decision runs on `gpt-6-luna` unless the call passes `model=`, and not on
    the connection's chat model. The receipt and the run log name it.
  - `openai` 2.32.0 has no typed `decisions` resource, so the request goes
    through the client's generic `post`, with the connection's key, its base
    URL and no retry.
  - `RefusedAnswer` is new: the API may decline one question while answering
    the rest. That question's answer is a `RefusedAnswer`, the run is `ok`, and
    `Decision.answers` may now hold one. `typesafe-api` never returns it.
  - A `YesNo`'s `yes` / `no` descriptions have no field on this API and are
    appended to its instructions; a JSON-object state goes as an `input_json`
    part and any other array as JSON text. The receipt says each.
  - More than 400 questions in one call is a `ValueError` before the preflight.
  - `openai-compatible` does not inherit the path.
  - The live half is `tests/live/test_openai_decisions_live.py`, gated on
    `SUBPASS_LIVE_TESTS=1` and `MODELPASS_LIVE_OPENAI_API_KEY`.
- **Audio input on `openai-sdk`** (2026-12-14). `AudioBlock` is a new content
  block (raw `data`, `media_type` defaulting to `audio/wav`, `title`,
  `from_path`, `coerce`/`to_dict` with `type: "audio"`, `summary()`), user
  messages only, a sibling of `DocumentBlock` rather than a kind of one.
  `Capability.AUDIO_INPUT` (`audio_input`) is `supported` on `openai-sdk`'s
  app-server transport, where each block is written unaltered to a run-scoped
  temporary file and sent as a `localAudio` item in block order, and a checked
  `unsupported` everywhere else, refused before anything is sent. Audio in a
  history turn is refused. `AudioTooLarge` (a `CapabilityNotSupported`) refuses
  a block whose base64 data URL would pass the vendor's observed 52,428,800
  characters (`modelpass.adapters.openai.APP_SERVER_AUDIO_DATA_URL_LIMIT`).
  `Message.audio`, `RunRequest.audio`, `Receipt.audio` / `audio_bytes`,
  `InputSupport.carries_audio` and `adapters.base.refuse_audio` are new, as is
  `Adapter.check_request`, which the bridge calls after the capability gates and
  before the preflight. Managed conversations refuse audio as they refuse
  documents.
- **New keys in two serialized dicts** (2026-12-14), additive in the way
  `documents` / `document_bytes` were: `Receipt.to_dict()` now always writes
  `audio` and `audio_bytes` (both `0` on a call without audio), and
  `InputSupport.to_dict()` always writes `carries_audio`. A consumer that
  compares these dicts exactly will see the new keys.
- **Audio through `ChatSubpass`** (2026-12-14). A LangChain content part whose
  type names audio is converted to an `AudioBlock` when its spelling is exact --
  modelpass's own `AudioBlock.to_dict()`, LangChain's audio part (v1 `base64` +
  `mime_type`, v0 `source_type: "base64"` + `data` + `mime_type`), or OpenAI's
  `input_audio` (`data` + `format`, typed `audio/<format>`) -- and refused with
  a `ValueError` otherwise (a URL, a file id, `audio_url`, extra keys). An audio
  part beside a part modelpass has no block for (an image) is refused too. Before
  this fix, which landed before any release, such parts were joined away with
  the text. `AudioBlock` and `DocumentBlock` objects placed in a LangChain
  content list are carried as they are.
- **A hearing check** (2026-12-14): `modelpass.hearing` (`check_hearing`,
  `HearingResult`, `hearing_test_sound`, `grade_hearing`, `HEARING_SCHEMA`) and
  `modelpass hearing NAME [--model M]` send a 12-second non-speech test sound
  and grade the answer `passed`, `failed` or `no-audio`. Spends one call, never
  runs unless asked. `HearingResult.model` is the model the run used, read off
  its receipt.
- **`program` on a connection** (2026-11-30; config key `program`,
  `--program PATH` at `modelpass connect`, `program=` on
  `manage.plan_connection`): an advanced setting that locks an `anthropic-sdk`
  or `openai-sdk` connection to one installed program. Absolute paths only; a
  program that does not exist refuses the run rather than falling back.
  `modelpass.programs` is new and holds the lookup.
- **Short model names work wherever a model id goes** (2026-11-25), in any
  case: `sol`, `astra`, `terra` and `luna` on `openai-sdk` and `openai-api`;
  `haiku`, `sonnet`, `opus` and `fable` on `anthropic-sdk` and `anthropic-api`.
  `gpt-sol` and `claude-opus` mean the same. Where the connection has a model
  list, each is sent as the newest id of its series and the receipt says which
  name became which id. `anthropic-sdk` has no list, so it is sent the
  lower-case alias. A versioned id of one of these series is accepted in any
  case. A name the list cannot answer raises `NoSuchModel` before anything
  runs; it used to be sent to the vendor as typed. On the API runtimes the first
  such name requests the model list, metadata only. `PreflightPlan.model_named`
  is new, as are `modelpass.models.OPENAI_SHORT_NAMES`,
  `ANTHROPIC_SHORT_NAMES`, `short_series` and `full_model_id`.
- Picking a model by name (2026-11-18). `Bridge.with_model(connection, name,
  version=None, reasoning=...)` returns an unsaved connection set to that model,
  with reasoning defaulting to `medium` where the runtime has an effort control.
  `ModelCatalogue` gains `latest()`, `series()`, `versions()` and `resolve()`;
  `modelpass.models.parse_model_id` and the `NoSuchModel` error are new. See
  "Latest version per series" in `docs/api-and-runtimes.md`.
- `modelpass models NAME` lists a connection's models from the command line
  (2026-11-18): latest per series by default, `--all` for every version,
  `--series NAME` for one series.
- Native web options on stateless sync and async calls, with explicit unsupported
  option refusals, receipt disclosure, web activity and native evidence events,
  and collected sources and citations (2026-11-17). Adapters cover Anthropic
  Agent SDK, Codex app-server, Anthropic Messages, OpenAI Responses and Gemini
  GenerateContent. Hosted API research jobs expose submit, retrieve and cancel
  through OpenAI Responses and Gemini Interactions. The core retains zero runtime
  dependencies. Offline tests cover the new wire mappings and lifecycle.
  **Live-verified 2026-11-18** on the Claude subscription, Codex subscription
  and Anthropic API. OpenAI API, Gemini and hosted research jobs are
  live-untested.
  See the native web section in `docs/api-and-runtimes.md`.

### Changed

- **Hosted research jobs are recorded as unimplemented** (2026-11-18).
  `start_research`, `get_research` and `cancel_research` remain as a draft with
  offline tests, but neither backend has run against a vendor, so the
  `research_jobs` capability cells for `openai-api` and `google-api` now read
  `unverified` instead of `supported`. The README and the contract list each
  research option as supported, unimplemented or not supported.

### Fixed

- From the first live web drive (2026-11-18): a completed URL fetch on the
  Claude subscription runtime now names its URL in `Answer.sources`; reading an
  Anthropic web response no longer prints serializer warnings to stderr;
  `receipt.web` reports each runtime's own live status (`verified 2026-11-18`
  or `untested`) in place of a fixed `untested`. A search domain list is
  documented as a search-result filter: Codex can still open pages off the
  list. See "Live verification record" in `docs/api-and-runtimes.md`.
- Native web and research defects found in review before release (2026-11-18).
  Gemini research snapshots crashed on uncited text and always failed
  `require_search`; Gemini chat evidence crashed on null grounding fields; a
  fetched document's citation lost its title; Claude subscription runs never
  returned sources. `WebFetch` on the Claude subscription runtime is now allowed
  only for the hosts in `fetch_urls`, and `fetch_urls` refuses non-public hosts.
  `WebOptions(search="off")` with no URLs is refused. OpenAI Responses sends
  `external_web_access` only when a mode is stated. See "Review fixes" in
  `docs/api-and-runtimes.md`.
- **A vendor web or research response modelpass cannot read raises
  `WebEvidenceUnreadable`**, never a bare `TypeError` (2026-11-18). It is an
  `AdapterFailed`; its message names the runtime, what could not be read and
  the response's keys, and no content. An unknown `WebOptions` key and a
  malformed saved `ResearchJob` are `ValueError`s that name the problem.
  `web=` on `google-cli` and `google-sdk` is refused rather than ignored, and
  the refusals now follow the capability table. Codex web search actions are
  reported as `open_page` and `find_in_page`, matching `openai-api`, and Codex
  search results feed `Answer.sources`. See "What a failure looks like" in
  `docs/api-and-runtimes.md`.

The entries dated 2026-11-13 below, apart from the credential-store one, come from
one code review of that date. Each behaviour is held by an offline test. Where a
claim rests on a real vendor, a real Codex server, or a platform the suite did not
run on, the entry says so.

### Security

- **The bench answers only to its own loopback host, and every POST needs a token**
  (2026-11-13). The write guard compared `Origin` with a URL built from the `Host`
  header, which the requesting page chooses. A page that rebound its name to
  127.0.0.1 could save a connection pointing a stored key at its own endpoint and be
  sent the key. Three checks now, any one of which answers 403:
  - **Host**, on every request, GET included: `127.0.0.1:<port>` or
    `localhost:<port>` for the port `serve()` bound. `create_app()` takes `port=` for
    this. Without it (the test client) the two names are accepted on any port.
  - **Origin**, where a browser sends one, against that fixed list. `Sec-Fetch-Site`
    of `cross-site` or `same-site` is refused.
  - **A per-process token on every POST**, as the `csrf_token` form field or the
    `X-Modelpass-Csrf` header. A page carries it in every form and in the
    `modelpass-csrf` meta tag. There is no longer a no-`Origin` exception, so a
    script must read the token from a page first. `app.test_client()` carries it
    in-process.
  - **Check is a POST** (`POST /accounts/<name>/check`). `GET /?check=<name>` ran a
    preflight from any page load, and a preflight starts a vendor process on the
    subscription runtimes. `?check=` on a GET is now ignored.

- **The secrets file's Windows ACL survives a write, and `check` reads the real one**
  (2026-11-13). `icacls` restricted the new file, and the note recording that was
  then written through a temp file that arrived with the directory's inherited ACL
  and replaced it. Every later write did the same, while `modelpass check` went on
  reporting "restricted" from the note. Now:
  - The ACL is applied to the temp file on **every write**, before it is moved into
    place. This reverses the documented "once at creation".
  - The grantee is the process token's own SID, not `%USERDOMAIN%\%USERNAME%`.
  - `SecretStore.permissions()` reads the file's ACL through the Windows security
    API. `windows_acl` is `"restricted"` only when every allowing entry names the
    process account and none is inherited. Otherwise it is `"failed"`, `"open"` or
    `"unknown"`, with `windows_acl_detail` saying why. `"open"` and `"unknown"` are
    new values. A file an earlier build left with inherited entries reads `"open"`,
    or `"failed"` where a failure was recorded, until its next write restricts it.

- **API connections take their endpoint and identity from the connection only**
  (2026-11-13). The four API adapters passed the vendor SDK a key and left every
  other constructor argument unset, which sends each SDK to the process environment.
  Ignored now: `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `OPENAI_BASE_URL`,
  `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID`, `GOOGLE_GEMINI_BASE_URL`,
  `GOOGLE_GENAI_USE_VERTEXAI` and `GOOGLE_GENAI_CLIENT_MODE`. The base URL is the
  connection's `baseUrl`, else the vendor's own endpoint by name. `openai-compatible`
  refuses a missing base URL instead of falling through to api.openai.com. **If you
  relied on one of those variables, put the endpoint on the connection as
  `baseUrl`.** Proxy and CA variables (`HTTPS_PROXY`, `SSL_CERT_FILE` and the like)
  are not touched: the SDKs' HTTP layer reads them as before, and no test here holds
  that. On `anthropic-sdk`, `ANTHROPIC_BASE_URL` through `allowEnv` is unchanged. The
  `client_factory` seam keeps its `(api_key, base_url)` signature.

- **A `codex_home` override is the home the Codex child runs in** (2026-11-13).
  `options={"codex_home": X}` and the adapter's `codex_home=` chose which home the
  preflight read and nothing else. The receipt could say subscription over a run
  that used an API-key login in `~/.codex`. The override is now written into the
  child's environment as `CODEX_HOME` for every launch: both transports, both kinds
  of session, `list_sessions`, `input_modalities` and the probes. A connection's
  `configDir` is unchanged.

### Changed

- **`anthropic-sdk` never opens Claude Code's credential store** (2026-11-13). The
  subscription preflight read `<config dir>/.credentials.json` for the token's expiry,
  the plan and the rate-limit tier. It now opens neither that file nor the Keychain,
  on any platform, and asks the documented `claude auth status` instead, as macOS
  already did. Owner decision: the file is an undocumented internal format. What this
  changes for a caller:
  - **A run now runs the probe.** Since 2026-10-01 a run read the file and started no
    subprocess. It now shares the 60-second cached `claude auth status` answer, so the
    first run in a minute per config directory waits for it (about 2.4 s). A run still
    compares no account with the pin and its receipt carries no `account_profile`.
  - **Still fails closed.** Only `loggedIn: true` passes. `loggedIn: false` is refused
    with `no Claude Code login found ... claude auth status reports no login`; no
    readable answer is refused with `could not confirm a Claude Code login`. On macOS
    a probe that returned nothing used to pass with a note, and now refuses.
  - **One empty probe does not refuse a batch.** The probe is asked twice more when its
    output is unreadable, an empty answer is never cached, and a run may go on a good
    answer up to 15 minutes old, with a receipt note giving its age. Setup checks
    (`connect`, `verify`, `check`, the bench) never use an old answer.
  - **The receipt.** `credential_source` reads `Claude Code login (claude auth status,
    <config dir or "default config directory">)`. `plan_name` is the probe's
    `subscriptionType`. New notes `plan tier: ...` and `login expires on ... (claude
    auth status)` appear when the CLI reports `planTier` and `loginExpiresAt` (seen on
    Claude Code 2.1.322; neither is documented, and neither decides anything). Every
    passing receipt says access-token expiry and refresh are not checked before a run.
    Gone: `rate limit tier: ...`, the `past its expiry` note, and the refusals that
    named a blank credential file, a missing refresh token or an expired one.
  - **A 401 on a subscription run names the fix.** The terminal reason is `HTTP 401:
    <vendor text>` followed by an instruction to re-run `claude /login`. `map_message`
    takes `auth_mode=` for this. Not driven against a really expired login.
  - **Removed** from `modelpass.adapters.anthropic`: `CredentialStatus`,
    `credentials_path`, `read_credential_status`.

- **A 429 that names a wait is retryable and does not fail over** (2026-11-13).
  Every API adapter types a 429 as `quota_exhausted`, and that row read
  `retryable = no`. A per-minute rate limit with `retry-after: 7` read not-retryable
  and, on a connection with `onQuotaExhausted.failover`, moved the call to the named
  (possibly metered) connection. Now, on the API runtimes:
  - **A 429 with a `retry-after`** keeps `status = quota_exhausted`, reads
    `retryable = yes` with `retry_after` set, and **does not trigger the failover**.
    The terminal stays on the first connection and its reason ends `the failover to
    '<name>' was not used`. `ask()` and `raise_on_stop` still raise `QuotaExhausted`,
    carrying the 429 and the wait.
  - **A 429 with no wait is unchanged**: `retryable = no`, and it fails over where a
    failover is configured.
  - `retry = "never"` still forces the verdict to `no`. A named wait still does not
    fail over there. Subscription runtimes report no status code and are unchanged.
  - New `modelpass.retry.rate_limit_named_a_wait`, the one function both decisions
    ask.

  The docs had not said what a named-wait rate limit does to a failover. This is the
  conservative reading and wants the owner's confirmation.

- **The API clients no longer retry underneath modelpass** (2026-11-13).
  `anthropic-api`, `openai-api` and `openai-compatible` built their clients without
  `max_retries`, so each kept the SDK's two automatic retries on 429, 5xx and
  timeouts. A quota failover waited out two backoffs, `retry = "never"` retried
  anyway, and a request the vendor had already processed could be sent and billed
  again. Every default client now passes `max_retries=0`, and `google-api` states one
  attempt explicitly. A caller that leaned on those silent retries now sees the first
  429 or 5xx as a terminal with its verdict.

- **A cancel or a timeout interrupts an API run that is blocked** (2026-11-13). The
  four API runtimes read their cancel flag only at the top of each tool round. A
  request that never answered held the run until the SDK's own 600-second read
  timeout, and `timeout=` bounded nothing there. Now:
  - Sync: a run on a client the adapter built shuts that client's sockets down and
    closes it. A client from an injected `client_factory` is never closed, and such
    a run is cancelled at its next event.
  - Async: every vendor wait is a child task, and the cancel cancels that task. The
    caller's own task is not cancelled.
  - The flag is read on every stream event and after each tool call is announced.
    **No tool handler starts after a cancel**, and a cancel that lands after the
    last stream event and before the terminal ends `cancelled`, where it ended `ok`.
  - A transport error caused by the interruption ends the run on one `cancelled`
    terminal (`timed_out` where a bound fired), not a vendor error.

  Run on Windows against the real SDK clients and a loopback server. Not run on
  Linux or macOS with the real SDKs: that half rests on a stdlib socket measurement.

- **A refusal, a dropped stream and an unfinished tool call are no longer `ok`**
  (2026-11-13). These endings reported success and now end `error`, or on the
  truncation terminal:
  - **`anthropic-api`: a stream that ends with no `stop_reason`** is `status = error`
    with a reason saying the stream ended before the vendor sent one. Half an answer
    was reported as a finished call. `google-api` and `openai-compatible` keep their
    documented choice that content with no finish reason is `ok`.
  - **`openai-api` and `openai-compatible`: a refusal** is `status = error` with the
    reason `the model refused this request: <the refusal>`. It ended `ok` with no
    text. No `StructuredOutputEvent` is emitted for a refused schema call.
  - **`openai-api`, `openai-compatible` and `google-api`: a turn that was truncated,
    filtered or failed while asking for a tool** runs no tool and ends on that
    terminal. A handler used to run with `{}` or a fragment of the arguments.
  - **`openai-api` and `openai-compatible`: arguments that are not a JSON object**
    get a failed tool result without the handler being called. An empty arguments
    string is still `{}`.
  - **`google-api`: the `LANGUAGE`, `NO_IMAGE` and `IMAGE_OTHER`** finish reasons end
    `error`. They fell through as `ok`.

  A consumer that treated `ok` as "the vendor answered" now sees these as errors.
  None was driven against a vendor.

- **A session turn takes the connection's `timeoutSeconds`** (2026-11-13).
  `Session.send` and `asend` used only their own `timeout=`, so a session on a
  connection configured at 120 seconds waited on a hung runtime for ever. A turn now
  resolves its bound as `chat()` does: the turn's own, else the connection's, else
  none. A turn's own bound still replaces the connection's, and an empty `Timeout()`
  still means unbounded. **A session turn that runs longer than its connection's
  `timeoutSeconds` now ends `timed_out`.**

- **A session's token ceiling counts every turn** (2026-11-13). The session's total
  was its largest turn: three turns of 1,000 tokens against `stop_at_tokens=1500`
  never stopped. `stop_at_tokens` and `warn_at_tokens` on a session now add up across
  turns, as documented, so a long session stops sooner than it did. New
  `GuardTracker.begin_turn`. A stateless call is unchanged.

- **An abandoned run is written to the run log as `cancelled`** (2026-11-13). The
  ledger line was written on the way to the terminal event. A caller who closed the
  iterator early, which is the documented way to stop a run, left no line however
  much the run had spent. `chat`, `achat`, `Session.send` and `asend` now write one
  line when the iterator is closed, `aclose()`d, or its task is cancelled:
  - `status = cancelled` with the usage seen so far. The terminal's reason is
    `cancelled by caller: the stream was closed before the run ended`.
  - A terminal already decided and not yet read (a guard stop) is written as itself.
    A bound that had fired is written as `timed_out`.
  - Nothing for a call closed at its receipt or never driven, and nothing twice for
    a run that finished.
  - **Still nothing for a call that ended by raising.**
  - `Session.id` stays `None` after an abandoned first turn.

  This reverses "the ledger is a record of terminals". **A consumer that counts
  lines in `runs.jsonl` will see more `cancelled` rows.**

- **A bare `TimeoutError` reads `unknown`, and a `CancelledError` reads `no`**
  (2026-11-13). `classify_error(TimeoutError())` read `yes`. The builtin says only
  that a wait ran out, and `asyncio.wait_for` around a whole call raises it for a run
  that may have spent most of its allowance. `CancelledError` (asyncio's and
  `concurrent.futures`') was not in the table and read `unknown`. The timeouts that
  name themselves are unchanged: `APITimeoutError`, a 408 or 504, a `first_token`
  expiry.

- **A failover's second leg keeps the caller's sampling, and cannot start late**
  (2026-11-13).
  - **Sampling crosses.** `Sampling(max_output_tokens=256, temperature=0)` did not
    reach the second leg, which is usually the metered one. It does now. A field the
    target cannot take is dropped by the target's rules and named on its receipt.
    **The effort level does not cross**: the target uses its own connection's level.
  - **The second receipt is a full one**, with the same disclosures as a first leg,
    and the second ledger line carries its sampling.
  - **No second leg after the bound.** If `total` has fired before or during the
    target's preflight, the call ends with one `timed_out` terminal on the first
    connection, carrying the first leg's usage and the quota stop in its reason. No
    `failover` event, no second receipt, one ledger line.
  - **A same-runtime target uses its own model** unless the caller named one on the
    call. The first connection's configured model used to cross.
  - An unexpected exception from the target's preflight is a refusal on the first
    leg's terminal. It used to escape raw. `achat` runs an agent-runtime target's
    preflight off the event loop.

- **The two agent-runtime extras are capped** (2026-11-13). `modelpass[anthropic]` is
  `claude-agent-sdk>=0.2.159,<0.3`, verified against 0.2.180. `modelpass[openai]` is
  `openai-codex>=0.154,<1`. Only 0.154.0 is verified: the package numbers every
  Codex release as a 0.x minor, so the cap does not say the later ones were read.
  The first had no upper bound and the second no version at all.

- **`anthropic-sdk`: the environment scrub covers the spawn only** (2026-11-13). The
  scrub removes credential variables from `os.environ` while the Claude Code child
  starts. It wrapped the whole `connect()`, handshake included. For up to a minute a
  concurrent `anthropic-api` call resolving `env:ANTHROPIC_API_KEY` found no key, and
  every other `anthropic-sdk` spawn waited behind it. Now:
  - The client is given the SDK's own `SubprocessCLITransport` with only its
    `connect()` wrapped, so the scrub ends when the child has started.
  - New `modelpass.adapters.anthropic.process_env()` answers with the removed names
    put back, and `Bridge.env` reads through it. modelpass never sees the gap.
  - The whole-`connect()` scrub remains as the fallback: for `can_use_tool` or
    `session_store` options, and for an SDK without the class or the parameter.

  Still exposed: code that is not modelpass reading `os.environ`, or starting a
  child, during the spawn itself. Held offline against claude-agent-sdk 0.2.180. Not
  driven live.

- **Codex: a cancel kills the process tree** (2026-11-13). On Windows `codex` is
  `codex.cmd`, so the process modelpass held was `cmd.exe` with the turn two levels
  below it. A cancelled or timed-out run kept running and spending. Every Codex
  child is now started and killed as a tree:
  - **Windows**: a kill-on-close Job Object, so the tree also dies if this process
    dies, and `taskkill /T` before the job is ended.
  - **Elsewhere**: the child leads its own session and the kill is SIGKILL to its
    process group. **Not run.** It is held by tests with a faked `os`.
  - Closing an app-server child on Windows gives it 2 seconds to leave on a closed
    stdin, then kills the tree. `codex --version`, `login status` and `mcp list` are
    killed as trees when they time out.
  - A run cancelled before it starts launches nothing and ends `cancelled`.

- **Codex sessions: a cancelled turn ends, and a dead child's thread is resumed**
  (2026-11-13).
  - **Cancel and timeout.** A session turn's cancel was `turn/interrupt` alone, so a
    hung server left `send(timeout=...)` waiting for ever. If the interrupt cannot be
    sent, is not answered within 2 seconds, or the turn has not ended 3 seconds after
    the answer, the child is closed. The turn ends `cancelled` or `timed_out`, and
    the next turn starts a new child.
  - **Resume on a new child.** A session whose child died sent its next turn to a
    process that had never loaded the thread. The thread is now resumed by id on the
    new child. A thread no turn finished on is started afresh.
  - **Only `no rollout found` is `SessionNotFound`.** Any `thread/resume` failure was
    reported as a conversation that no longer existed. Other refusals now surface as
    themselves.
  - A cancelled exec session turn ends `cancelled`, not `codex exited with code 1`.

  Assumed from the schema, not driven against a real Codex: that `thread/resume` on
  a second child continues a thread the first wrote, that an interrupted turn ends
  inside the 3 seconds, and that the thread is usable afterwards.

### Fixed

- **`promptCache = "5m"` or `"1h"` now reaches `anthropic-api`** (2026-11-04). The
  lifetime was accepted and reported, and never sent.

- **The LangChain adapter no longer drops a standard `file` part** (2026-11-04).
  A `{"type": "file", ...}` part fell through to the text fallback and vanished
  from the prompt without a word. It now raises the same `ValueError` as a
  document beside a part modelpass has no block for. It is not yet converted to
  a `DocumentBlock`.

- **`anthropic-sdk` sessions: a turn can be cancelled while connecting, and a failed
  turn stops the runtime** (2026-11-13). A cancel or timeout during a hung spawn or
  handshake did nothing until `connect()` returned. It now cancels the turn, which
  ends `cancelled` or `timed_out` with no message sent, and the next turn connects
  afresh. A turn that fails after it was sent and before its result (a vendor error,
  an `AuthModeMismatch`) is interrupted, the client is disconnected, and the session
  is marked broken: the next `send()` reports it. A failed connect, and a failure
  after the result, leave the session usable.

- **A changed effort keeps the `first_token` bound** (2026-11-13). On a session,
  `send(reasoning="high", timeout=Timeout(first_token=...))` had no bound left. The
  `reasoning_effort_changed` event modelpass emits itself was counted as the
  runtime's first answer.

- **A managed history `send` accepts `guards=`** (2026-11-13). It always raised
  `InvalidGuards`, on both faces. The conversation's no-failover rule is written onto
  a copy of the caller's `Guards` as a clean stop. The caller's object is not edited.

- **A caller's 1-hour cache pin no longer draws a 400** (2026-11-13). On
  `promptCacheTime = "auto"`, and on `"custom"` with no lifetime, a block pinned
  `ttl="1h"` was sent after unpinned 5-minute breakpoints, an order the Messages API
  refuses. The earlier breakpoints are now raised to 1 hour in every mode that takes
  breakpoints. A call with no 1-hour pin is unchanged. The ordering rule was re-read
  on the vendor's page on 2026-11-13. No live call.

- **The run log survives an `Infinity`** (2026-11-13). One line with a non-finite
  count made `RunLog.read()` raise for the whole log. Such a count reads as 0, and a
  non-finite `allowance_utilization` as `None`.

- **The connection store writes every TOML type it carries** (2026-11-13). One
  preserved key holding a date-time, a date, a time or a table inside an array made
  every add, change and remove fail with a `TypeError`. An array of tables (`[[x]]`)
  is rewritten as `x = [{...}, {...}]`, the same data on one line.

- **`modelpass remove` can drop a malformed connection** (2026-11-13). `remove`
  loaded every connection before looking for the one named, so a connection that
  fails validation could not be removed by the command meant to remove it. It is now
  dropped by name without being parsed. Removing a valid connection from a file that
  holds a malformed one still refuses.

- **A bench save that is refused no longer leaves its rename behind** (2026-11-13).
  A rename plus one invalid field answered 400 with the connection already renamed
  and its secret moved. The whole save is now checked before anything is written.

- **Strict structured output validates against the schema that was sent**
  (2026-11-13). `openai-api` and `openai-compatible` rewrite a schema for
  `strict: true`, which makes an optional property required and nullable.
  - An answer that obeyed the sent schema, `{"name": "a", "nick": null}`, came back
    `valid=False` against the caller's original. It is now validated against the
    rewrite. `data` is still never edited.
  - `to_openai_strict` and `openai_strict_issues` now reach `$defs` and
    `definitions`, where a Pydantic nested model lives. On `openai-sdk` the receipt
    names issues there too.
  - The LangChain leaf strips the introduced nulls on all three runtimes. A null no
    longer overwrites a dataclass default on the two API runtimes.

- **`google-api`: parallel calls to one tool get distinct ids** (2026-11-13). The
  fallback id on `tool_call` and `tool_result` events was the tool name. The first
  call keeps the name. Later ones are `name#2`, `name#3`, counted across the run. A
  vendor id is used unchanged.

- **`anthropic-api`: an MCP image from a tool handler is sent as a Messages image
  block** (2026-11-13). The MCP shape (`data`, `mimeType`) went out unchanged and
  the request was rejected after the tool had run. Content with no Messages shape
  (audio, a resource link) becomes the `[<type>]` text marker the event already
  shows. Not sent to the vendor.

- **The LangChain leaf no longer takes `tool_choice="any"` for a schema name**
  (2026-11-13). `"any"`, `"auto"`, `"required"`, `"none"`, `True` and a provider
  dict that names no tool became the name of the structured-output tool. A
  `tool_choice` supplies the name only when it names a tool. Otherwise the name is
  the schema title, then the class name.

- **Codex: three smaller fixes** (2026-11-13).
  - A failed caller tool on the app-server transport is one `tool_result`, not two.
  - A stateless run removes the temporary working directory it made, on completion,
    cancel and error. A directory the caller named is never touched.
  - A turn the server reports `completed` is not failed by an earlier error
    notification. Read from the schema: no capture holds such a notification.

### Added

- **Fable 5.2 and Mythos 5.2 are known** (2026-11-10). `effort_cache_continuity` now
  reads `supported` for both on `anthropic-api`: the vendor's effort page names them
  in the per-message-effort sentence (read 2026-11-10). `reachable` stays `False`, as
  for the other rows. The `anthropic` runtime's picker also offers a `fable` alias,
  which the bundled Claude Code CLI resolves (claude-agent-sdk 0.2.180, CLI 2.1.321,
  whose bundle carries `claude-fable-5-2`; checked 2026-11-10, no live call).

- **`effort_cache_continuity` knows the current Anthropic models** (2026-11-05).
  Opus 5.5, Sonnet 5.5 and Haiku 5.5 now read `supported`, from the vendor's effort
  page, and were `unknown` before. `reachable` stays `False`: `anthropic` 0.97.0
  cannot type the per-message form, so `anthropic-api` still changes effort with the
  top-level setting, which the vendor documents as restarting the cache. In live runs
  on 2026-11-05 a top-level change kept a cached prefix every time on Opus 5.5, Sonnet
  5.5 and Haiku 5.5, so neither answer is safe to rely on. Those prefixes held no
  thinking blocks.

- **`Sampling(reasoning_effort=...)` now works per call on `anthropic-sdk` and
  `openai-sdk`** (2026-11-05). It beats the connection's `reasoning` for that call
  and reaches the receipt and the run log. Before, it was dropped with a note.
  Sessions are unchanged.

- **Prompt cache modes** (2026-11-04). `promptCache` now picks a mode. `"default"`
  has modelpass mark the system prompt and the repeated turns on `anthropic-api`, at
  5 minutes. `"custom"` leaves every breakpoint to `PROMPT_CACHE_MARKER` in your
  prompts, at the vendor's own lifetime, and a call with no markers is not cached.
  `"none"` turns caching off, and is refused where it cannot be stopped.
  `promptCacheTurns = false` stops marking the turns, and `promptCacheTime` sets the
  lifetime in either mode. A lifetime in `promptCache` still works, and means the
  default mode at that lifetime. A marker is removed outside `"custom"`, on every
  runtime, so a prompt can change vendor unedited. **Changed behaviour:** every
  connection on `anthropic-api` now caches, with or without `promptCache`, unless it
  says `"none"` or `"custom"`. Before, modelpass placed nothing. `promptCache =
  "default"` there now means 5 minutes on the wire rather than nothing sent. This
  changes what calls cost, and the receipt says so. Not yet run against the vendor.

- **Which file types a model reads is now the vendor's to say** (2026-11-04).
  `DocumentBlock.media_type` takes any well-formed `type/subtype` and
  `DOCUMENT_MEDIA_TYPES` is gone. `from_path` reads the suffix from Python's own
  table, without the Windows registry, takes `media_type=`, and raises on a suffix
  it does not know. New `DocumentRejected(CapabilityNotSupported)`, with
  `media_types` and `status_code`, is raised when a vendor answers 400, 413, 415 or
  422 to a call carrying a file; it quotes the vendor and does not assert the file
  was the cause. New `Bridge.input_support(connection, *, model=None)` returns an
  `InputSupport`, spends no tokens and never gates a call: `anthropic-api` and
  `openai-sdk` report per model, `openai-api` and `google-api` have nothing to
  query. `Adapter.input_modalities` is the seam. Images and `text/plain` get their
  own wire shape on `anthropic-api`, and images on `openai-api`. A
  `{"type": "image"}` mapping is still refused with its existing message; an image
  travels as a `DocumentBlock`. No file has been sent to a vendor live yet.

- **PDF documents on `openai-api` and `google-api`** (2026-11-04).
  `document_input` is now `supported` on both, with dated notes naming the SDK
  read and the offline tests in `tests/test_document_blocks_api.py`. On
  `openai-api` a turn carrying a document sends a part list with an `input_file`
  item (a base64 `data:` URL plus `filename`). On `google-api` it sends an
  `inline_data` part. Text-only turns are unchanged on both. `cache_control` does
  not travel on either row and is named on the receipt, and `title` does not
  travel on `google-api`. No live call has been made, and neither row has a live
  test yet. `openai-sdk` stays a checked `unsupported`, and its note now records
  why: Codex has no file input (`openai/codex#1797`). The unsupported rows'
  capability note names the three runtimes that do take documents.

- **PDF documents as message content, on `anthropic-api`** (2026-11-03). New
  `DocumentBlock(data, media_type="application/pdf", title=None,
  cache_control=None)`, exported from `modelpass`, with `from_path()`,
  `coerce()` (reads the Messages API base64 document mapping), `to_dict()`
  (that wire shape, one line of standard base64), `summary()`, `size_bytes` and
  `sha256`. `ContentBlock` is now `TextBlock | DocumentBlock`, and
  `normalize_content` dispatches on `type`. `Bridge.chat` / `achat` / `ask` /
  `aask` and the module-level `chat` take documents in `message=` (and in
  user turns of `history=`). `system_prompt=` stays text-only. A document in a
  system or assistant message is a `ValueError` at construction. New
  `Message.documents`. `Message.text` / `flat_text` join text blocks only.
  Breakpoints on a document count toward `cache_breakpoints`. New capability
  `Capability.DOCUMENT_INPUT` (`document_input`) is `supported` on
  `anthropic-api`, with a dated note naming the anthropic 0.97.0
  `DocumentBlockParam` / `Base64PDFSourceParam` read and the offline test. It
  is a checked `unsupported` on every other runtime. There, a call carrying a
  document raises the existing `CapabilityNotSupported` before preflight and
  before any network, and failover refuses a target that cannot take it. The
  flattening adapters refuse again through `adapters.base.refuse_documents`, so
  a document is never joined into an empty string. `Receipt.documents` and
  `Receipt.document_bytes` count what a call carries. The bytes never reach
  disk: the run log, receipts and events carry counts only, `repr` shows title,
  size and hash, and `ConversationStore.create(seed_history=...)` refuses a
  document with `ConversationError` rather than store it. The LangChain adapter
  turns a `{"type": "document"}` part into a `DocumentBlock` and raises rather
  than flattening one away. Three messages changed wording. An image block's
  refusal was `modelpass carries text content blocks only, got 'image': images
  and documents stay out of v1` and is now `modelpass carries text content
  blocks only, plus documents as DocumentBlock; got 'image': images stay out
  of v1`. The two `TypeError`s for content of the wrong type now say `a
  sequence of text or document content blocks` where they said `a sequence of
  text content blocks`. The live drive is
  `tests/live/test_anthropic_api_live.py::test_one_pdf_document_question`
  (owner-run, not yet run). No new runtime dependencies.

- **Reusable managed native chats and hidden background launches** (2026-11-01).
  `Bridge.conversations(..., keep_alive=True)` retains at most four native sessions
  across requests, with fixed tool definitions/guards and fresh per-turn handlers.
  `ConversationStore.close()` releases idle handles; external progress, failures and
  cancellation invalidate cached handles. `resume_chat(tools=...)` can explicitly
  reattach in-process handlers. Windows noninteractive vendor children and probes
  suppress console windows through local creation flags, without global policy
  changes. README/API docs distinguish subscription login tokens from direct API
  credentials, stateless replay from native sessions, and library streaming from
  buffered UI delivery. No direct subscription-token HTTP adapter is introduced.

- **Connection-scoped model discovery** (2026-11-01). `Bridge.models` supplies
  offline subscription suggestions or cached API metadata. Explicit refresh
  requests a model catalogue through the selected API adapter and credentials,
  with pagination/time bounds, sanitized failures and no generation/run log.
  Supports Anthropic, OpenAI, Gemini and OpenAI-compatible API endpoints.

- **Application-scoped managed conversations** (2026-11-01).
  `Bridge.conversations(root, application=...)` returns a durable private
  `ConversationStore` with create/list/open, rename/archive, fixed connection/model
  binding and optional project/workspace origin. History mode works across runtimes
  using existing stateless calls; explicit native mode resumes vendor sessions
  on supported runtimes. Sync/async turns journal
  observed events and interrupted output, hold a nonblocking process-safe lock,
  and release it before delivering a terminal. Shared stores enforce application
  ownership, and new conversations inherit no other chat unless the caller
  explicitly supplies seed history. No new runtime dependencies or live calls.


### Changed

- **A Codex chat session carries only what the caller sent** (2026-10-22). The
  2026-09-29 isolation covered stateless calls and left sessions out, so a
  `new_chat()` on the `app-server` transport still loaded the user's skills,
  plugins, configured MCP servers and `personality`: one consumer's session
  paid about 17,300 cold input tokens for a ~3,100-character first message, and
  again at every context rotation. A chat session now launches with
  `isolation_overrides()` and switches each configured MCP server off for its
  thread by name, asked of its own child with `config/read` before
  `thread/start` or `thread/resume`; a child that cannot answer ends the turn
  before any thread is touched. Worker sessions keep the user's Codex setup, as
  they keep its persona and toolbelt. On resume the servers go in
  `ThreadResumeParams.config`, which is schema-typed but not yet driven live.
  A chat resumed across this change sees a different prefix, so expect one
  cache-cold turn.

- **Chat sessions take a `schema=`** (2026-10-21). `new_chat(schema=, schema_name=)` and
  `resume_chat(...)` bind every turn's answer to one JSON Schema, fixed at construction
  like `tools` and the system prompt: on `anthropic-sdk` it is the client's
  `output_format`, the chat's one-turn ceiling rises to the stateless path's re-ask
  allowance, and each turn's stream gains a `structured_output` event before its
  terminal (an `error` terminal when no usable answer arrived). Refused beside `tools=` /
  `mcp_servers=`, and on runtimes whose sessions do not pass a schema to the turn yet
  (`openai-sdk` and the rest), rather than accepted and ignored. A resumed chat needs
  the schema passed again: on `anthropic-sdk` it is a launch option, not transcript.

- **Account identity is verified at setup, not on each run** (2026-10-01). A RAGauge
  grading run lost 97 of 100 questions in 55 seconds to `PreflightFailed: ... the
  vendor identity probe returned nothing`: four workers probed `claude auth status`
  at once, one probe came back empty, and the empty answer was cached for 60 s and
  refused every call. Runs (`chat`, `achat`, sessions, failover) no longer probe
  the vendor or compare with the pinned account: the Anthropic and Codex adapters'
  `preflight()` reads the connection's own credential store only (valid or
  refreshable login runs; otherwise a typed `PreflightFailed` names the connection
  and the `claude /login` / `codex login` command for its config directory).
  `modelpass connect`, `verify`, `check` and the bench keep the probe and the pin
  comparison via the new `Adapter.identity_preflight()` /
  `Bridge.preflight(..., verify_identity=True)`. Run receipts report the pinned
  account labelled `(recorded at verify, not re-checked at run time)`. Probe
  results are never cached when empty, and are serialized per (binary, config dir).
  Codex likewise decides subscription vs API-key and token validity from
  `auth.json`, with no `codex login status` subprocess on a run (the subprocess
  remains only where the file cannot answer, e.g. a keyring login). An expired
  token with a refresh token proceeds. New: `FakeAdapter.identity_probes`. Tests that pinned per-run identity
  verification as the intended behaviour were updated to the setup-time path.

### Fixed

- **A lapsed Claude access token no longer refuses a subscription run**
  (2026-09-30). When `.credentials.json` showed an expired access token with a
  refresh token, preflight re-ran `claude auth status` expecting it to refresh,
  re-read the file, and refused the run as "could not be refreshed". `auth
  status` does not refresh (observed: loggedIn reported, file never rewritten);
  a real model call does, at once. So every subscription run was refused
  whenever the short-lived token had lapsed and nothing else had used Claude
  Code since, on a valid login. Preflight now lets it through with a receipt
  note that the runtime refreshes on first use; a refresh that fails ends the
  run as an authentication error, and the `apiKeySource` check still refuses
  any metered fallback. New: `refreshTokenExpiresAt` is read
  (`CredentialStatus.refresh_expires_at`, `refresh_expired`), and a login whose
  refresh token has itself expired is refused before the run with a message
  naming that expiry.

- **A stateless Codex call carries only what the caller sent** (2026-09-29).
  On the default `app-server` transport a plain ten-word `chat()` on a ChatGPT
  subscription consumed 16,212 input tokens: the child loaded every installed
  skill, the user's configured and plugin MCP servers, the approval-rules and
  multi-agent prose, and the user's `personality`. It now launches with
  `isolation_overrides()` (skills, plugins, permission/apps/collaboration
  prose, environment context, the repository `AGENTS.md` chain, personality,
  memories, hooks and `notify` off) and switches each configured MCP server
  off for the thread by name, asked of the child with `config/read`; a child
  that cannot answer ends the run before any thread is started. The same call
  now carries 5,490 tokens, 2,327 with a system prompt. `native_tools` still
  restores only Codex's own toolbelt. Not covered: `$CODEX_HOME/AGENTS.md`
  (read unconditionally, still disclosed), Codex's own tools that the model
  catalog forces on, the `exec` opt-out (whose receipt now says it is not
  isolated), and sessions.

- **Concurrent runs on one bridge no longer cancel each other** (2026-09-24).
  A bridge keeps one adapter per runtime, and every built-in adapter kept one
  run's cancel state on itself -- a cancelled flag, and on the agent runtimes
  the live client or process. The bridge then cancelled the adapter after every
  run that ended on its own terminal, and the watchdog cancelled the adapter
  when a bound expired. So with several calls in flight, one finishing (or
  timing out) cancelled whichever run had started last. On `anthropic-sdk` it
  interrupted that run's client and the run ended `cancelled by caller`; on
  `openai-sdk` it flagged, and could kill, the other run's `codex` process; on
  the four API runtimes it set a flag the other run read at its next
  tool-round boundary. Reported by a RAG evaluation harness: 95 of 200
  subscription judge calls lost at 4-way concurrency, sequential calls never.

  Now each run owns its cancel state, and every cancel the bridge, the
  watchdog, `aclose()` or a session makes is aimed at one run through the
  stream it returned (`RunStream.cancel()` / `AsyncRun.cancel()` in
  `modelpass.adapters.base`). A run that ended on its own terminal is closed
  and not cancelled. A session turn is cancelled through its own handle, so a
  session's timeout no longer reaches stateless calls on the same runtime (on
  `anthropic-sdk` it previously interrupted one of those instead of the turn).
  `Adapter.cancel()` keeps its D10 meaning for a caller holding the adapter,
  and now cancels every run that adapter has in flight. A third-party adapter
  whose `run()` returns a plain generator is cancelled through
  `Adapter.cancel()` exactly as before. `tests/test_concurrent_runs.py` holds
  all of it, with no network.

  Two existing tests read the removed per-adapter attributes and were changed:
  the app-server pair in a commit of their own, before the fix, so their new
  form was shown to pass on the old code; `test_async_adapters.py`'s aclose
  test in the fix itself, because the attribute it read no longer exists.

### Changed

- **A subscription receipt says the vendor's terms decide** (2026-09-27). The
  receipt `modelpass connect`, `check` and `verify` print gains a `terms` line on
  subscription connections only: subscription use is governed by the vendor's
  current terms, with Anthropic's Help Center page on using the Agent SDK with a
  Claude plan printed beneath it, unwrapped so it can be copied. OpenAI's
  receipt carries its Terms of Use (https://openai.com/policies/terms-of-use/,
  confirmed to load 2026-09-27) the same way. Google gets the same line without
  a link. API-key receipts are unchanged. `tests/test_cli.py` holds the linked,
  unlinked and API-key cases.

- **README: vendor terms come first** (2026-09-27). "Boundary and compliance"
  now opens by saying each vendor's current terms, not modelpass, decide whether
  a subscription may be used with a tool, that modelpass is for your own tools
  under your own login, links each vendor's terms (Anthropic's Agent SDK pages,
  OpenAI's Terms of Use, Google's Antigravity terms), and says that a distributed
  tool should default to API keys:
  Anthropic's Agent SDK docs say third-party developers may not offer claude.ai
  login or rate limits unless approved. "Runtime-level passthrough only" no
  longer rests its case on the Agent SDK credit, whose status reports conflict;
  it points at Anthropic's pages instead. "Who it is for" and the subscription
  pitch no longer present distributed tools on users' plans as the headline.

- **Legal pages** (2026-09-27). `docs/legal/anthropic.md` names the Help Center
  page for what it is, using the Agent SDK with a Claude plan, rather than "the
  Agent SDK credit article", and notes that reports on the separate credit's
  status conflict. `docs/legal/openai.md` quotes the Terms of Use's
  no-sharing sentence.

### Added

- **`reasoning: none` switches thinking off on `anthropic-sdk`** (2026-09-23).
  It used to move up to `low` and say so, which was honest and still a caller
  who asked for no thinking getting thinking. `claude-agent-sdk` 0.2.148 has a
  separate switch, `ClaudeAgentOptions.thinking = {"type": "disabled"}` (sent
  as `--thinking disabled`), and `none` now travels on it with `effort` left
  unset. `THINKING_OFF` in `modelpass.reasoning` holds which runtimes have such
  a switch; `ReasoningPlan.option` says which option carries a plan, and the
  receipt's `reasoning_value` reads `thinking=disabled`. `minimal` still moves
  up to `low`: the switch is not a rung, and asking for some thinking never
  yields none. `anthropic-api` is unchanged (`none` still moves up to `low`);
  its `thinking` parameter has the same variant and is not wired yet.
  Found by a consumer: one scan call at the default level spent 31,140 of its
  34,274 output tokens thinking.

- **`openai-api` echoes the effort it ran at, and modelpass now reads it**
  (2026-09-22). `Response.reasoning.effort` is populated — established by a live
  call, because `openai` 2.32.0 declaring the field established only that it
  exists. `low` came back `low` and `high` came back `high`, so it tracks the
  request rather than repeating a constant. Emitted as the same
  `reasoning_echo` vendor event `openai-sdk` uses, so the fold and the terminal
  need no second path. Two runtimes now answer for themselves; Anthropic still
  answers with nothing on either of its.

  The same drive found that `gpt-5.4-mini`'s default effort is `none`, not
  `high`: send nothing and it echoes `none` with zero reasoning tokens.

### Fixed

- **The per-model effort ladders on `openai-api` were wrong, and confidently so**
  (2026-09-22). The table claimed all six rungs for every `gpt-5*` family with
  `model_known=True`. The vendor disagrees, per model: `gpt-5.4` and `gpt-5.2`
  take `none`…`xhigh` and refuse `minimal`; `gpt-5.1` stops at `high`; `gpt-5`
  and `gpt-5-nano` take `minimal` and refuse `none` and `xhigh` — the exact
  inverse of their successors. So a caller setting `minimal` on `gpt-5.4-mini`
  got a vendor 400 that modelpass had said would not happen.

  Probed live and free: a rung the enum allows but the model does not is a 400,
  and a rejected request is not billed. Note the two validation layers — a
  nonsense value is checked against the union of all rungs any model has, so
  only a valid-enum-but-unsupported value reveals the per-model set. No OpenAI
  model probed accepts `max`, which is worth knowing beside modelpass's own
  refusal of that word.

  One existing test asserted `xhigh` passed through on `gpt-5` and has been
  amended in place: the behaviour it checked was right, the expected value came
  from the table that was wrong.

- **`reasoning_effort_per_turn`, a capability cell of its own** (2026-09-22).
  "This runtime takes an effort setting" and "it can be changed once a
  conversation is under way" are different questions, and most runtimes answer
  the first yes and the second no. `supported` on `openai-sdk`'s default
  transport, `unsupported` on `anthropic-sdk` and on `exec`, `unsupported` on
  the four API runtimes (they hold no conversation) and `unverified` on the two
  undriven Google ones.

  It replaces a private frozenset in `sessions.py` that decided the same thing.
  The registry is where dated SDK evidence belongs, and — the reason that
  mattered more — the adapter's `support_for` hook can answer *per transport*,
  which a runtime-level set could not: a session on `options={"transport":
  "exec"}` now gets exec's own answer instead of the default transport's.

- **The README documents the effort dial.** A new *Reasoning effort* section
  covers the ladder, the two refused words, what is reportable on each runtime,
  the thinking-token evidence, and mid-conversation changes with the continuity
  table. The receipt table and the agent-runtime capability table gained the
  matching rows. Every one of these fields shipped over the preceding commits
  with nothing in the file a consumer actually reads — which is how this whole
  sequence started.

### Fixed

- **The `exec` transport never sent reasoning effort** (2026-09-22). The receipt
  is table-driven and stamps every runtime, so a run on
  `options={"transport": "exec"}` reported `reasoning_value` while its argv
  carried nothing. It now carries `-c model_reasoning_effort=<level>`, the
  vendor's own config key. A *per-turn* override is still refused there: a
  config override is not `TurnStartParams.effort`, and translating one into the
  other would answer a question nobody asked.

- **A Codex session never compared its effort against the server's echo**
  (2026-09-22). `thread/start` answers with the thread's own `reasoningEffort`
  and the stateless path has checked it since the echo was wired; the session
  path — the object the whole cache-continuity question is about — sent a level
  and never looked at the reply. The echo is now held on the handle (that call
  happens inside a non-generator) and drained onto the first turn's stream.

- **A session turn can state its own reasoning effort**, on the one runtime
  whose vendor types a per-turn field (2026-09-22).
  `session.send(message, reasoning="high")` travels as
  `TurnStartParams.effort` on `openai-sdk`'s app-server transport, and is
  *refused* on `anthropic-sdk` and on the `exec` transport, which fix effort
  when the session opens — accepting it there would hand back a turn that ran
  at the old level.

  The turn that changes the level emits `reasoning_effort_changed`, which the
  fold observes and turns into `effort_change_cache_preserved` from that turn's
  own cache counts. Repeating the level in force is not a change and is not
  measured. The capability cell is unmoved by any of this: `openai-sdk` still
  reads `experimental`, on the same receipt as the change.

  `ChatSession.send` is a documented caching contract — it excludes `tools=` and
  `system_prompt=` because both sit at the front of the cached prefix — so the
  exception is argued in place rather than assumed.

### Fixed

- **A Codex session never sent the connection's reasoning effort** (2026-09-22).
  `_session_turn_start_params` built its params without looking at the
  connection, so a session ran at the server's default while every receipt
  reported the level it had been told. The stateless path has carried it since
  the day effort was wired; the session path never had. Same family as the
  2026-09-22 stale-string fix: the record and the wire disagreed, and only the
  record was visible.

- **Effort-change cache continuity is its own capability, kept apart from
  "effort is supported" and from "this turn hit cache"** (2026-09-22).
  `prompt_cache.effort_cache_continuity(runtime, model)` answers whether
  *changing* effort mid-conversation can preserve the cached prefix, as
  `supported` / `experimental` / `unsupported` / `unknown` with the mechanism
  named — `anthropic_per_message_effort`, `openai_configuration_update` or
  `codex_configuration_update`. Model-specific, because one vendor and one API
  give three different answers.

  Seeded from primary vendor documentation only: Anthropic documents
  per-message effort as cache-preserving on Claude Fable 5.1, Claude Mythos 5.1
  and Claude Opus 5, and documents the negative for its other effort-capable
  models; OpenAI documents `configuration_update` for `gpt-6-astra` alone.
  Codex is `experimental` — `openai-codex` 0.154.0 types the item, nothing
  states its cache behaviour, and `model/list` exposes no
  `supports_reasoning_effort_updates`. A pair nobody established is `unknown`,
  and an unreleased point release inherits nothing.

  `Receipt.effort_cache_reachable` is the field that keeps this honest: every
  `supported` cell currently reads `False` for it, because the installed SDKs
  cannot express either mechanism. The vendor's guarantee and modelpass's
  ability to use it are two claims, and collapsing them would repeat, inverted,
  the stale-string failure this project fixed the same week.

  Observed telemetry stays separate: `TerminalEvent.effort_change_cache_preserved`
  and the matching run-log column are `None` unless a run both changed effort
  and reported cache counts. That is `None` everywhere today — nothing in
  modelpass changes effort mid-session yet — which is stated rather than papered
  over with a `False`. `tests/live/test_codex_effort_continuity_live.py` holds
  the characterization harness and names the two gaps that block it.

- **Reasoning tokens are a bucket of their own, and the effort dial is reported
  end to end** (2026-09-22). `TokenUsage.reasoning_output_tokens` carries what a
  run spent thinking on the five runtimes that report it — a **subset** of
  `output_tokens`, excluded from `total_tokens`, `None` where the vendor said
  nothing and `0` only where it said zero. `anthropic-api` is `None` forever:
  `anthropic` 0.97.0's `Usage` has no details object, so thinking there is
  unrecoverable from the answer's token count.

  Beside it, three fields on the terminal event, on `Answer` and in
  `runs.jsonl`: `reasoning_value` (the level sent, in the runtime's own
  spelling), `reasoning_echo` (the level the vendor says it used — `openai-sdk`
  alone, read off `thread/start` and compared) and `reasoning_metric`
  (`reported` / `unreported` / `unavailable`, which says how to read a missing
  count instead of leaving a consumer to infer why it is missing).

  This answers the question a consumer of this library could not: *did asking
  for more effort do anything?* On a Claude subscription nothing echoes the
  level back — driven on claude-code 2.1.278, where `effort` appears in the
  whole `stream-json` transcript once, as a slash-command name — so the
  thinking-token count is the only evidence, and modelpass was dropping it.
  One fixed prompt across the four levels gives median thinking tokens
  399 / 578 / 992 / 1193: monotone in aggregate, noisy per call, and therefore
  a batch-level signal rather than a per-run confirmation.

  Existing `runs.jsonl` lines read back with `None` in all four fields, which is
  the truth about them — they were never measured.

- **Reasoning effort as one vocabulary, with the runtime's own word reported
  back** (2026-09-21). `modelpass.reasoning` carries an ordered ladder —
  `none`, `minimal`, `low`, `medium`, `high`, `xhigh` — and `plan_reasoning()`
  resolves it against a runtime into a `ReasoningPlan` holding what was asked,
  what was applied, and **what actually goes on the wire in that vendor's
  spelling** (`'MEDIUM'` on Gemini, `'medium'` elsewhere). New capability cell
  `reasoning_effort`, distinct from the existing `thinking`: one says the
  runtime *emits* thoughts, the other says a caller can ask how hard it thinks.
  Every vocabulary was read off the SDK installed here on 2026-09-21 and the
  read is named beside it.

  **`ultra` is refused, and that is the design rather than a gap.** It is not a
  depth on the model you chose: `openai-codex` 0.154.0 declares
  `multiAgentVersion` on the model catalog entry and `multiAgentMode` per turn,
  *beside* `reasoningEffort`; `claude-agent-sdk` 0.2.148 gives each
  `AgentDefinition` its own `effort`. Agentic execution is a second axis, so a
  caller asking to think harder must not be handed subagents — a different cost
  shape, latency profile and tool surface, and on one runtime a capability the
  model itself has to declare. The refusal says which axis the word belongs to.
  `max` is refused too, for a weaker and stated reason: one vendor types it as
  a plain level and another beside `ultra`, and a name two vendors disagree
  about cannot be portable.

  **A rung a runtime lacks moves, and the move is reported.** `none` on
  `anthropic-sdk` (whose floor is `low`) and `xhigh` on `google-api` (whose
  ladder stops at `HIGH`) resolve to the nearest rung with
  `disposition=ADJUSTED` and a sentence naming the direction and that runtime's
  real ladder. The vendors already do the silent version — `claude-agent-sdk`
  documents `xhigh` as "Opus 4.7 only; falls back to `high` on other models" —
  and a substitution a caller cannot see is one they cannot cost.

  `anthropic-api` is refused: it takes `thinking.budget_tokens`, an integer, and
  mapping a rung onto a token count means modelpass choosing a number per model
  — the table `maxInputTokens` deliberately does not ship.

  **Connection key `reasoning`, and it is a default for the dial that already
  existed.** `Sampling.reasoning_effort` has carried this vocabulary since
  ticket 1.7, so the connection's level is merged into it at the one place every
  entry point assembles a request — the existing per-model routing, drop
  reporting and thinking-exclusivity rules then apply to it unchanged, rather
  than a parallel path that would have to learn them again. A call naming its
  own effort wins, the precedence `model=` already has. `anthropic-sdk` is wired
  directly instead, because its `sampling_controls` cell reads `unsupported`, so
  the sampling pipeline reaches no wire there.

  **`REASONING_EFFORTS` widened from three rungs to six**, additively — every
  previously valid value still is. It is the single vocabulary; `EFFORT_LADDER`
  derives from it.

  **The receipt says what the runtime was told**, on
  `Receipt.reasoning_requested` / `reasoning_applied` / `reasoning_value` —
  the last being the vendor's own word, since Gemini spells the same depth
  `'MEDIUM'` and a caller reconciling against vendor logs needs that spelling.
  On `anthropic-sdk` this is the **only** place the answer exists: anthropic
  0.97.0's `Message` carries no effort field and the effort documentation
  describes none, so a level sent there is never echoed.

  **Codex does echo it, and modelpass now reads it back.**
  `thread_reasoning_effort()` takes the `reasoningEffort` the server returns on
  `thread/start`, and `reasoning_echo_note()` compares it against what was
  sent — silent when they agree, explicit when they do not. That matters most
  on this runtime, because `effort` on `TurnStartParams` rests on a read of the
  shipped binary's parameter table rather than a typed SDK field, and a server
  that silently ignored the parameter would look identical to one that honoured
  it. Verified against the committed live capture, which echoes `'medium'`.

  **Each runtime is told exactly once.** The three API runtimes take it through
  the sampling pipeline; both agent runtimes are wired directly
  (`ClaudeAgentOptions.effort`, and `effort` on Codex's `TurnStartParams`)
  because their `sampling_controls` cell reads `unsupported` and that pipeline
  drops every field. Merging the standing default into `Sampling` there put a
  "reasoning_effort not supported, dropped" note on a receipt for a run where
  the adapter had applied it — worse than silence, because it told the caller
  the opposite of what happened. A test now holds the invariant: a runtime is
  carried by sampling if and only if its rules accept the field.

  **Which rungs a *model* has, behind an interface** (`sampling_rules.
  model_efforts`). A static lookup today: a per-model `efforts` set where one
  has been recorded, otherwise the runtime's ladder. The point of the function
  is that the *source* can change without a caller moving — `anthropic`'s
  `EffortCapability` and Codex's `supportedReasoningEfforts` both publish this
  per model, so asking is the better answer and this is the floor until then.
  An unrecorded model degrades to the runtime ladder with a note, never to a
  guess about a model nobody has looked at. First recorded narrowing:
  `gpt-5-pro`, which openai 2.32.0's own docstring says "defaults to (and only
  supports) high reasoning effort" — so asking it for `low` is now moved and
  reported here rather than refused by the vendor a round trip later.

  **Model families now match longest-first, not first-declared.** Family tokens
  nest — `gpt-5` against `gpt-5-pro`, `claude-sonnet-4` against
  `claude-sonnet-4-6` — and first-match made the answer depend on declaration
  order, so a more specific family silently inherited a more general one's
  rules unless somebody remembered to declare it first. Every existing token
  already resolved to itself, so the tables were right by ordering discipline
  and nothing moves; what changes is that the discipline is no longer load
  bearing. Found by adding `gpt-5-pro` and watching it inherit `gpt-5`'s rules.

  **Correction made while wiring:** `anthropic-api` was first recorded as having
  no level control, on the strength of finding only `thinking.budget_tokens`.
  It has both — `OutputConfigParam.effort` is
  `Literal["low","medium","high","xhigh","max"]` in anthropic 0.97.0, and
  `sampling_rules` had been routing to it since ticket 1.7. The cell is now
  `supported` and the runtime has a ladder. Also found while checking: two
  vendors publish which rungs each *model* has — `anthropic`'s
  `EffortCapability` and Codex's `supportedReasoningEfforts` — so that is a
  thing to ask rather than a table to maintain, and a later refinement.

### Fixed

- **`sampling_rules` no longer says reasoning effort is unreachable on the
  agent runtimes** (2026-09-22). It is reachable — through the connection's
  `reasoning` key, not through `Sampling`. Two places said otherwise and a
  consumer believed both, correctly, because both were dated and both were
  stale: the rules `source` cited a 2026-09-13 grep proving no sampling
  parameter reached `adapters/anthropic.py`, and the dropped-field note read
  "reasoning_effort not supported on anthropic-sdk, dropped". `ClaudeAgentOptions
  .effort` and `TurnStartParams.effort` were wired on 2026-09-21 and neither
  string moved with them.

  The consumer concluded effort could not be varied on a Claude subscription
  and planned to buy an API key to run the experiment. They did not need one.
  The citation convention worked exactly as designed — it told them what was
  checked and when — and the fact underneath it changed without the citation
  changing. Both strings now name the key that works; `temperature`, which
  genuinely has no route on these runtimes, still says plainly that it is
  dropped.


- **A fake bridge no longer quietly becomes a real one** (2026-09-21).
  `modelpass.testing.fake_bridge` injects its scripted adapter for **one**
  runtime. A connection naming any other runtime was not unserved: the bridge
  lazily loaded the *real* adapter for it, so an "offline" test reached the
  vendor whenever that extra happened to be installed. It failed invisibly in
  the worst direction — on a bare CI runner the real adapter refuses at SDK
  import and the test passes, while on a developer machine with the extras
  installed the same test opens a socket. Found by making exactly that mistake:
  a demo pointed a connection at `anthropic-api` while the fake served
  `anthropic-sdk`, and the call went to Anthropic and came back 401.

  It is the hazard the `env={}` default already closes, one layer along: there
  the machine's *credentials* decide what a test proves, here its *installed
  packages* do. `fake_bridge` and `fake_session_bridge` now refuse such a
  connection by name, saying which runtime they serve and which was asked for.
  `allow_real_adapters=True` is the opt-out, for the one case that means it —
  a failover whose target leg must be refused by the real adapter's own
  capability gate has to reach that adapter to be refused by it.


- **A blanked credential file is no longer reported as a login that expired in
  1970** (2026-09-21). When the Claude Code CLI is logged out it does not delete
  `.credentials.json`; it empties `accessToken` and `refreshToken`, sets
  `expiresAt` to `0`, and leaves the plan metadata — `subscriptionType`,
  `rateLimitTier`, `scopes`, the organization — exactly where it was. Read as a
  timestamp, `0` is the epoch and therefore always in the past, so
  `CredentialStatus.expired` came back `True` about a token that had never
  existed. A non-positive expiry is now **no expiry recorded** (`expires_at`
  is `None`, `expired` is `False`); a genuinely lapsed token is unaffected.

- **The receipt tells a logged-out CLI apart from a missing credential file.**
  Both are `present=False` and both want `claude /login`, so they had the same
  message — but that message is "no Claude Code login found", and a reader
  looking at a file that plainly describes a Max plan concludes modelpass is
  reading the wrong place and goes hunting for a Keychain, Credential Manager
  or DPAPI store holding the real token. On Windows and Linux there is no such
  store; the CLI is simply logged out. New `CredentialStatus.logged_out` marks
  the case and the problem string says the file was found and holds no token.
  The wording for a genuinely absent file is unchanged.

  Reported against 0.2.2 by a consumer whose preflight refused on a machine
  where `claude auth status` also answered `loggedIn: false` — the refusal was
  right and the explanation was not.

### Left as is

Two review findings were read and not changed (2026-11-13).

- **A malformed connection still refuses the whole store on read.** That is the
  documented compatibility policy, and its own test holds it. What changed is that
  `remove` can now drop the bad connection by name.
- **The Codex adapter still reads `~/.codex/auth.json`.** The 2026-10-01 decision
  stands. `codex login status` prints one unstructured line on stderr, which is not
  something to read a billing mode from.

## 0.2.2 — 2026-09-21

### Added

- **A connection can ask for prompt caching, and is told which of three things
  that bought** (2026-09-21). The optional config key `promptCache` states an
  intent — `"default"` for the vendor's own cache lifetime, or a lifetime that
  runtime accepts — read back as `Connection.prompt_cache` (`str | None`). It is
  the standing half of prompt caching; the per-call half, `CacheControl` on a
  `TextBlock`, is unchanged and is still how a caller says *where* the cacheable
  prefix ends.

  **The three outcomes are kept apart, because conflating them is the whole
  hazard.** Where the runtime takes an instruction the request is honoured and
  the caller's breakpoints reach the vendor (`anthropic-api`). Where the runtime
  caches unasked and cannot be stopped — most of them — the request was
  **already satisfied**, which is reported and is *not* an error. Where neither
  is established, the key is refused with the existing `InvalidConnection` when
  the connection is built, rather than being a setting that silently does
  nothing; the refusal says modelpass has not established that the runtime
  caches, never that the vendor does no caching. A caller reads the first two
  apart on the new `Receipt.prompt_cache_requested` /
  `Receipt.prompt_cache_disposition`, plus one sentence in `Receipt.notes`.

  **Omitting the key states nothing, and nothing about such a connection moves** —
  which is every connection written before today. In particular it does not mean
  caching off: most of these runtimes cache whether or not anyone asks.

  **No modelpass TTL vocabulary**, because the vendors do not share one:
  `anthropic` 0.97.0 types a lifetime `Literal['5m','1h']` and `openai` 2.32.0
  types one `Literal['in-memory','24h']`. The accepted values are per runtime,
  each read off the SDK installed here on 2026-09-21, and a test re-reads both
  literals so an SDK upgrade fails rather than drifts. One thing reaches a wire:
  on `openai-api` a named lifetime is sent as `prompt_cache_retention`.
  Elsewhere the key is a declaration, in the way `retry = "never"` is.

  New capability cell `cache_automatic` — *does this runtime cache prompts
  without being asked* — `supported` on `anthropic-sdk`, `openai-sdk` and
  `openai-api`, each with the dated evidence named in its note, and `unverified`
  on the other five. `promptCache` is therefore refused on `google-api`,
  `openai-compatible` and the two Google experimental runtimes. `modelpass list
  --verbose` and the bench's accounts page report the request. An additive
  config key: the file stays at version 1.

- **A connection can state its input window, and modelpass will never guess one**
  (2026-09-21). The optional config key `maxInputTokens` records the model's usable
  input window in tokens, read back as `Connection.max_input_tokens` (`int | None`).
  It exists because a consumer needs to decide whether a payload will fit *before*
  spending a call finding out, and the per-connection half was the part it could not
  express anywhere.

  **Nothing in modelpass reads it** — it bounds no call, truncates no message and
  refuses no run, in the same way `retry = "never"` is a stance rather than a retry
  loop. **And there is no default**: no table of model names to window sizes, now or
  later, because a vendor moves a window without moving the model string and a stale
  number that reads as authoritative is worse than no number. Omitted means
  *unknown*, which is what every existing connection means; unknown and zero are
  different facts, so `maxInputTokens = 0` is refused at construction rather than
  stored, as is any negative, fractional, boolean or non-numeric value.

  `modelpass list --verbose` prints the window and prints `unknown` when there is
  none, and the bench's accounts page says the same; the bench's edit form does not
  offer the field and now carries it through a save rather than dropping it. An
  additive config key: the file stays at version 1, and a connection written before
  the key existed loads unchanged and is not given one when the file is rewritten.

- **Connection groups, and a group is something a run can be addressed to**
  (2026-09-17). A connection may declare `groups = ["fast", "cheap"]`, and any entry
  point that takes a connection name takes `"group:<name>"` in its place —
  `bridge.ask("group:cheap", ...)`, `chat(connection="group:cheap")`, the session
  constructors, and an application's own `connection = "group:cheap"` config. The
  resolved connection is what the receipt, the terminal event and the run-log line
  name: a group is how a call was *addressed*, and what it was billed to is always a
  connection.

  `default` is **the name for the connections that declare no group**, not a universal
  membership: one in `fast` is not also in `default`. A group is derived from
  membership and never stored — there is no `[groups]` table, so a group exists while
  somebody is in it and moving the last member out is how it goes away. Resolution is
  name order among the enabled members, and because that is a rule nobody chose,
  `bridge.select(group)` returns the chosen connection *and* every member it walked
  past with the reason, which `modelpass groups` and the bench's Groups page both
  print. Preference order *within* a group is deliberately absent and is on the
  roadmap with throttling and metrics.

  New: `Connection.groups` / `.group_names` / `.in_group()` / `.with_groups()`,
  `Group`, `GroupSelection`, `DEFAULT_GROUP`, `groups_of()`, `Bridge.groups()` /
  `.group()` / `.select()`, `find(group=, enabled=)`,
  `bridge.manage.set_groups()` and `GroupsResult`, the errors `NoSuchGroup` and
  `GroupUnavailable`, the commands `modelpass groups` / `set-groups` /
  `list --group` / `connect --group`, and the bench's Groups page, group filter and
  groups field. `groups` is an additive config key: the file stays at version 1, and a
  build that has never heard of it preserves it verbatim and reports it.

- **`onQuotaExhausted.failover` refuses a `group:` target**, and is the one field that
  does. It is the only path in modelpass onto metered billing, and under D4(d) naming
  the target is the consent; a group names a set whose membership changes after that
  consent was given. Refused at construction rather than at quota exhaustion, so it is
  caught where the file is written. Previously this raised `NoSuchConnection` naming
  every configured connection, which said nothing about why a group was wrong there.

- **`modelpass enable` and `modelpass disable`.** `enabled = false` has existed since
  2026-08-17 and was reachable from the library and the bench, but a terminal user had
  to edit the file by hand. `disable` also says when it has just left a group with no
  enabled member, and `set-groups` says when a group has just lost its last member, so
  a consequence beyond the connection named is reported rather than discovered from a
  later refusal.

### Changed

- **`bridge.find()` takes `group=` and `enabled=`.** `enabled` is not applied unless
  asked for: `find` is how a caller inspects its store, and silently omitting a
  connection somebody switched off would make it look deleted.
- **`modelpass list` prints each connection's groups**, not behind `-v`: a group is
  somewhere a run can be sent, and a listing that hid it would let a user believe
  `group:cheap` reaches a connection that is not in `cheap`.
- **A plain link in the bench body is now themed.** There was no CSS rule for one at
  all, so it fell back to the browser's blue, which is unreadable on the dark theme.
  This affects the few body links that already existed on the accounts and playground
  pages.

## 0.2.1 — 2026-09-13

### Fixed

- **A vendor failure's retry verdict now survives `ask()`.** An adapter meeting an HTTP
  429 ends the stream with a terminal event carrying `retryable = yes`, the vendor's
  `retry_after` and `status_code = 429`; the exception `ask()` and `aask()` raised in
  that terminal's place carried none of the three, so a consumer classifying what they
  actually hold read `unknown` and a rate limit was never retried (found by a RAG
  evaluation harness's migration, 2026-09-13). Every exception raised for a non-ok terminal —
  `VendorRunFailed`, `GuardStop`, `QuotaExhausted`, `RunTimedOut`, and the
  `AdapterFailed` a schema-bound run raises when nothing structured came back — now
  carries `.retryable`, `.retry_after`, `.status_code` and the terminal event itself on
  `.terminal`, as do the errors `chat(raise_on_stop=True)` raises and the LangChain
  leaf's `SubpassRunError` family. `classify_error()` reads that carried verdict first,
  so it never answers `unknown` for a failure the terminal had already classified.
  Nothing was renamed and no class moved; every new name is an addition.

### Changed

- **A `first_token` timeout on a *session turn* now classifies as `unknown`, where it
  read `yes` in 0.2.0.** This follows from the fix above and is a deliberate
  correction, not a side effect. `classify_error()` used to derive the verdict from the
  exception's class and its `which` field, and an exception cannot say whether the run
  it ended left anything behind; the terminal it now carries can. A session turn holds
  a conversation on the runtime, so repeating it is not repeating nothing, and
  `unknown` is the honest answer — the same answer `chat()` and the terminal event
  itself already gave in 0.2.0 for that case. A `first_token` timeout on a **stateless**
  `ask()` or `chat()` still reads `yes`, unchanged. A caller whose loop retried on `yes`
  will now decline that one case; a caller who retries on `yes` *or* `unknown` sees no
  difference. Pinned by
  `test_a_first_token_timeout_on_a_session_turn_reads_unknown`.

## 0.2.0 — 2026-09-13

**subpass became modelpass, and the scope moved with the name.** 0.1.x was a way to
reach the AI subscriptions you already pay for. 0.2.0 is the shared LLM connectivity
library the rest of your programs can stand on: the two agent runtimes it always drove
(`anthropic-sdk`, `openai-sdk`) now sit beside four API-key runtimes with adapters of
their own — `anthropic-api`, `openai-api`, `google-api`, and `openai-compatible` for
anything OpenAI-shaped, a local Ollama included. One native interface reaches all six,
sync and async, with the same arguments, the same events, the same guards and the same
run log on both faces. Explicit keys live in a second file that is not the shareable
one, and a Settings page can write a connection through the same validation and the
same receipt `modelpass connect` gives a terminal.

**What holds it together is that the receipt tells the truth.** Before a run it says
which auth mode is about to pay, which sampling fields will actually be sent and which
are being dropped and why — per *model*, not just per runtime — whether the
prompt-cache breakpoints you marked reached the vendor or were flattened away, and what
bounds the call; after one, every terminal event and every error carries a typed
retryability verdict computed from status codes and exception classes and never from
the text of a message. Nothing here guesses: a capability cell still moves only with a
recorded drive, and `unverified` still means nobody checked. The `subpass` import
package, the `subpass` console script, `SUBPASS_HOME` and the `~/.subpass/` fallback
all ship alongside and keep working until 0.3.0, so no consumer has to move on this
release's schedule.

### Contract names

Every public name this release adds, in one place, because names are contract (R9).
Nothing was renamed and nothing was removed: `SubpassError` and its subclasses,
`ChatSubpass` and the `subpass_*` `response_metadata` keys all keep their spellings.

**Exported from `modelpass`** (31 new names in `__all__`):

| Group | Names |
| --- | --- |
| Async and timeouts (1.12, 1.13) | `Timeout`, `Retryable`, `RetryVerdict`, `RunTimedOut`, `SessionBusy`, `classify_terminal`, `classify_error` |
| The collected door (1.8) | `Answer` |
| Sampling (1.7) | `Sampling`, `SamplingPlan`, `SamplingRules`, `plan_sampling`, `rules_for` |
| Content blocks (1.5) | `TextBlock`, `ContentBlock`, `CacheControl` |
| Connection management (1.4) | `ConnectionManager`, `ConnectionPlan`, `Credential`, `AddResult`, `RemoveResult`, `RenameResult`, `EnabledResult` |
| Secrets (1.3) | `SecretStore`, `SecretPermissions`, `NoSuchSecret`, `SecretStillReferenced` |
| The per-install drive (1.10) | `VerifyReport`, `VerifiedCapabilities`, `VERIFY_CELLS`, `StructuredOutputRejected` |

**New members of existing enums**: `Capability.SAMPLING_CONTROLS`,
`Capability.MAX_OUTPUT_TOKENS`, `Capability.CACHE_BREAKPOINTS`;
`Runtime.ANTHROPIC_API`, `Runtime.OPENAI_API`, `Runtime.GOOGLE_API`,
`Runtime.OPENAI_COMPATIBLE`; `TerminalStatus.TIMED_OUT`; `CredentialKind.SECRET`,
`CredentialKind.NONE`.

**New methods and attributes**: `Bridge.ask`, `Bridge.achat`, `Bridge.aask`,
`Bridge.manage`, `Bridge.secrets`, `Bridge.registry_for`; `Session.asend` and
`aclose()` on the async iterator; `Adapter.arun`, `Adapter.probe`,
`Adapter.cached_probe`, `Adapter.bind_resolution`; `Message.flat_text`,
`Message.content` as blocks, `RunRequest.system_blocks`,
`RunRequest.conversation_blocks`, `RunRequest.effective_sampling`;
`ConnectionManager.plan_connection` / `.add_connection` / `.remove_connection` /
`.rename_connection` / `.set_enabled`; `Credential.native_login()` / `.env(NAME)` /
`.secret(value)` / `.stored_secret(entry)`; `modelpass.store.default_home()`.

**New receipt and run-log fields**: `sampling_requested`, `sampling_applied`,
`sampling_notes`, `cache_breakpoints_requested`, `cache_breakpoints_honoured`,
`retryable`, `retry_after`. All additive: a run-log line written before them reads
back empty or zero.

**New modules**: `modelpass.manage`, `modelpass.secrets`, `modelpass.retry`,
`modelpass.sampling_rules`, and the four adapters
`modelpass.adapters.anthropic_api`, `.openai_api`, `.google_api`,
`.openai_compatible`. `modelpass.testing.StallingAdapter` joins the testing leaf.

**On the LangChain leaf**: `SubpassTimeoutError`, a `SubpassRunError` subclass, so a
consumer matching these classes across the MRO keeps working.

**New store keys**, all additive under the 0.1.1 compatibility policy: `baseUrl`,
`timeoutSeconds`, `retry`, `verifiedCapabilities`, and `credentialRef = "none"` on
`openai-compatible`. Plus a second file, `~/.modelpass/secrets.toml`, with its own
`version` and `[secrets.<entry>]` tables.

**New command line**: `modelpass rename`, `modelpass remove`, `modelpass secrets`, and
on `connect` the flags `--api-key-stdin`, `--runtime NAME` and `--base-url URL`.
`modelpass verify` gained its second form, the capability drive.

### Added

- **`subpass` as a shim package.** `import subpass` still works and emits exactly one
  `DeprecationWarning`. It is not a copy: a meta-path finder maps every `subpass.X` onto
  the module object `modelpass.X` already is, so `subpass.Bridge is modelpass.Bridge`,
  `from subpass.langchain_adapter import ChatSubpass` yields the same class, and
  `importlib.import_module("subpass.langchain_adapter")` returns the same module. That
  identity is what keeps `isinstance` checks and `except` clauses working while half a
  program has migrated and half has not. Covered by `tests/test_shim.py`.

- `subpass` stays as a console-script alias for `modelpass.cli:main`. Help output names
  whichever of the two you actually invoked.

- **Four API-key runtimes: `anthropic-api`, `openai-api`, `google-api`,
  `openai-compatible`.** Plumbed, adapter pending — you can write and inspect a
  connection today, and you cannot run one: every capability that is not a
  checked absence reads `unverified`, `chat` included, so `bridge.chat()` refuses
  with a capability error naming the cell. A cell moves only with a recorded
  drive, and the drives are the adapter tickets.
  - **`google-api` ships ungated** while `google-cli` and `google-sdk` stay in
    `EXPERIMENTAL_RUNTIMES`. The asymmetry is the decision, not an oversight: the
    Antigravity terms govern the *subscription*, a Gemini API key falls under the
    Google Cloud terms instead, and Google's own SDK cannot reach the
    subscription at all. Recorded in `docs/legal/google.md` and in the
    capability note.
  - **`baseUrl` on a connection** (wire key `baseUrl`). Required on
    `openai-compatible`, optional on the other three API runtimes, refused on the
    agent runtimes. Must be `https`, or `http` to `localhost` / `127.0.0.1` /
    `::1`; may carry no credentials, query string or fragment. Older builds carry
    it through untouched under the 0.1.1 store policy.
  - **The API preflight is three cheap checks** — the credential resolves to a
    non-empty value, the base URL parses and is safe, and optionally a cached
    token-free model-list probe (`Adapter.probe()` / `cached_probe()`, dropped by
    `Bridge.refresh_identity`). Receipts on these runtimes report
    `detected_auth_mode = api_key`, no `plan_name`, no `binary`,
    `runtime_available` meaning "the vendor SDK imports", and an `account` that
    may carry a `sha256:` key fingerprint and never the key.

- `Capability.SAMPLING_CONTROLS` and `Capability.MAX_OUTPUT_TOKENS` (R5), added
  `unverified` on every runtime here and filled by ticket 1.7 once the request
  fields and the applied-vs-requested report existed to fill them with.

- **Explicit API keys, in a second file** (R14). `~/.modelpass/secrets.toml`, beside
  `connections.toml` and never inside it: the connection file stays the one that is safe
  to share, and a connection references a key as `credentialRef = "secret:<entry>"`.
  D2 is unchanged and the design decision says why — a key in that file does nothing at
  all until a connection names it, which is the property the environment case already
  had.
  - **`modelpass connect <vendor> --api-key-stdin`** reads the key from standard input.
    There is no option anywhere in the command line that takes a key as a *value*, and a
    test asserts that over the whole parser: argv is visible in process listings and
    lands in shell history. It refuses a terminal and says how to pipe instead, strips
    exactly one trailing newline, and refuses an empty value. The flag selects the
    vendor's API runtime, which is the runtime that bills a key you hand over.
  - **`secret:` is refused on the agent runtimes.** They launch a child process, and the
    only way a child gets a credential is an environment variable — which `env:NAME`
    already is. Accepting it there would write a connection whose child launches with no
    key and falls back to the vendor login, billing an account nobody named.
  - **Permissions are reported, never claimed.** POSIX `0600` is asserted by a test
    rather than assumed. Windows gets a best-effort
    `icacls <path> /inheritance:r /grant:r "<you>":F` once at creation whose real
    outcome is recorded in the file; `modelpass check` prints either "restricted to your
    account" or "could not restrict: `<reason>`; the profile directory's own ACL is the
    floor". A widened POSIX mode is reported with the `chmod` that fixes it, and never
    refused.
  - **Delete and rename rules**, so the two files cannot diverge quietly. The secret is
    written first and the connection second when adding, the connection first and the
    secret second when deleting — a crash between them leaves an inert orphan rather
    than a connection pointing at nothing. Deleting a connection removes its entry only
    when the entry is its own name and nothing else references it; deleting a referenced
    entry is refused, naming the connections. New **`modelpass rename OLD NEW`** moves
    both under the same rule and says so when it moves only one.
  - **`modelpass check` lists orphan entries** — entries no connection references. They
    are inert, they are reported, and they are never collected for you.
  - `SecretStore`, `SecretPermissions` and `NoSuchSecret` / `SecretStillReferenced` are
    public. The secrets file follows the 0.1.1 compatibility policy: any version reads,
    a newer version refuses writes, unknown keys are carried verbatim, and an unreadable
    file reads as "no secrets" while refusing writes.
  - No secret value reaches a receipt, the run log, a `to_dict()` or a vendor event; the
    `sha256:` fingerprint does. `tests/test_no_ambient_credentials.py` and
    `tests/test_serializable_surface.py` walk the whole serializable surface for a value
    that really is in the file, and the bench's connection view is checked too.

- **Connection management from Python: `bridge.manage`** (R10, and the one thing
  a desktop agent app's validation report called unanswered). `ConnectionManager` in the new
  `modelpass.manage` gives a Settings page what `modelpass connect` gives a
  terminal: `plan_connection(...)` builds the connection and returns the
  **pre-write receipt** without writing anything — a pasted key is held in memory
  as a `PendingSecret` so the preflight describes the shape that is about to be
  saved — and `add_connection(plan)` writes the secret and then the connection, in
  that order and for that reason. Plus `remove_connection(name)` (the R14 delete
  rules, returning what it removed and what it kept and why),
  `rename_connection(old, new)` and `set_enabled(name, bool)`. Credentials are
  stated as `Credential.native_login()` / `.env(NAME)` / `.secret(value)` /
  `.stored_secret(entry)`, so the auth mode is derived rather than passed
  alongside something that could disagree with it. Every result is a frozen
  dataclass with a `to_dict()` that is safe to print; no pasted value appears in
  any of them or in any `repr`, `PendingSecret` included. `modelpass connect`,
  `modelpass rename` and the bench's delete and enable routes are now callers of
  this surface, with their output unchanged.

- **Structured message content, so a prompt-cache breakpoint survives the trip**
  (R3). `Message.content` now takes either a `str` or a tuple of `TextBlock`,
  where a block may carry `CacheControl(type="ephemeral", ttl=None | "5m" |
  "1h")`. `system_prompt=` and `message=` on `Bridge.chat` take the same two
  shapes, and `Message.text` concatenates the blocks so anything that read
  `.content` as a string keeps working. A plain string is unchanged in every
  respect — same bytes, same rendering, same receipt.
  - **The failure this ends.** Three consumers build Anthropic `cache_control`
    prompts and all three lost them at the library boundary — a downstream agent
    host composes four breakpoints and strips them before the call because there
    was nowhere to put them, and a retrieval service and a batch scraping tool
    lose the same thing the same way. No error, no warning, a full-price write on every call.
  - **New capability cell `cache_breakpoints`**, distinct from `ttl_control`:
    one asks how long a cached prefix lives, the other whether you get to say
    where the prefix *ends*. `anthropic-sdk` and `openai-sdk` are both
    `unsupported`, each with a dated note naming what it was read off — the
    Anthropic one off the installed claude_agent_sdk 0.2.148, whose
    `system_prompt` is `str | SystemPromptPreset | SystemPromptFile | None` with
    no block list anywhere. Neither is "no caching": both runtimes cache, and
    `ttl_control` on `anthropic-sdk` stays `supported`. `anthropic-api` is
    `unverified` and moves with its adapter's drive; the other three API runtimes
    are `unsupported` with automatic vendor-side caching.
  - **A dropped breakpoint is now reported, not performed quietly.** The receipt
    that precedes the run carries `cache breakpoints were requested and dropped:
    <runtime> does not accept them`, plus `cache_breakpoints_requested` and
    `cache_breakpoints_honoured`; the same pair lands on each run-log record
    (additive keys — an older line reads back as `0`/`0`). `CacheEligibility`
    reports the fact rather than its floor heuristic when breakpoints are
    present, and keeps the heuristic for plain-string prompts.
  - **The LangChain leaf stops flattening.** `ChatSubpass` converts LangChain
    content lists into `TextBlock`s, and a leading block-bearing `SystemMessage`
    is hoisted into `system_prompt=` — the front of the cached prefix, which is
    the only position where a breakpoint means anything. A *string* system
    message still rides `history` exactly as before, so no existing caller's
    bytes move. This is the path the agent host and the retrieval service are on
    today.
  - `RunRequest.system_blocks` and `RunRequest.conversation_blocks` are the
    fields the `anthropic-api` adapter will pass straight into
    `messages.create` with `cache_control` intact.

- **The `anthropic-api` runtime can now run.** The first API-key adapter
  (`modelpass.adapters.anthropic_api.AnthropicAPIAdapter`, extra
  `anthropic-api`, written against `anthropic` 0.97.0): streaming text and
  thinking, per-response usage with the cache split mapped exactly as the agent
  runtime maps it, an in-adapter model↔tool loop, native structured output, and
  `cache_control` breakpoints that reach the vendor with their markers intact.
  `pip install "modelpass[anthropic-api]"`.
  - **Your functions still run in your process, and the loop still belongs to
    the runtime — it is just that here the runtime is the adapter.** `tools=`
    means the same thing it means on the other five runtimes: `tool_call` and
    `tool_result` are observations, there is no reply channel, and there is **no
    turn cap** — `stopAtTokens` is the bound. A handler that raises comes back
    to the model as a failed tool result instead of killing the run.
  - **A token guard is a real circuit breaker here.** Every response carries its
    own usage, so a `stopAtTokens` crossing stops the loop *between* rounds,
    before the next round's tools run.
  - **Sessions are refused**, with a message naming `bridge.chat(history=[...])`
    — an API endpoint holds no conversation, so there is nothing to resume.
  - **The key is the connection's, always.** The client is constructed with an
    explicit `api_key=` resolved at the moment of use; the SDK's own environment
    discovery never runs. `tests/test_no_ambient_credentials.py` sets a decoy
    `ANTHROPIC_API_KEY`, asserts it is not used, and asserts that the bare
    constructor really would have taken it.
  - **`max_tokens` is required by the Messages API**, so the adapter always
    sends one: `options={"max_output_tokens": N}`, else 4096. A stopgap until
    ticket 1.7 makes the ceiling a first-class request field.
  - Twelve capability cells on the `anthropic-api` row moved to `supported`,
    each with a dated note naming the test and the SDK version it was read off.
    `ttl_control` moved the other way — from `unsupported` to `unverified` —
    because the SDK types `cache_control.ttl` and the shared "no API has a TTL
    field" turned out to be false for this one. `midconversation_system`,
    `sampling_controls` and `max_output_tokens` stay `unverified`, and their
    notes say what would move them. See
    [docs/api-and-runtimes.md §2.0a](docs/api-and-runtimes.md).
  - New live file `tests/live/test_anthropic_api_live.py` (marker `live`,
    deselected by default) drives one chat, one tool round trip, one structured
    output and one cache breakpoint sent twice. It needs `SUBPASS_LIVE_TESTS=1`
    **and** `MODELPASS_LIVE_ANTHROPIC_API_KEY` — a variable of its own, so
    having a key on the machine is never enough on its own to start spending.

- **Sampling controls, with an honesty report** (R5, ticket 1.7). `Sampling` is a
  frozen request type carrying `temperature`, `top_p`, `top_k`,
  `max_output_tokens` and `reasoning_effort`, accepted by `Bridge.chat` and
  `Bridge.preflight` and validated at the constructor. Every receipt and every
  line of `runs.jsonl` gains `sampling_requested`, `sampling_applied` and
  `sampling_notes` — what you asked for, what is actually sent, and one sentence
  for each field that was dropped or coerced. The run-log keys are additive and
  a line written before them reads back as empty.

- **`modelpass/sampling_rules.py`: one table of the per-*model* rules.** Support
  varies by model and not only by runtime — GPT-5 accepts only
  `temperature=1.0`, `claude-sonnet-4-x` and `claude-haiku-4-x` accept one of
  `temperature`/`top_p`, the o-series accepts none, and Anthropic's
  adaptive-thinking families take no sampling parameters once an effort is
  asked for. Three shipped consumers had each grown a private copy of some of
  this; `rules_for(runtime, model)` is the one copy, every row carries a dated
  source note, and an unknown model gets the runtime's defaults plus a note
  saying so rather than a guessed family.

- **`anthropic-api` sends all five.** `temperature`/`top_p`/`top_k` as
  themselves, `max_output_tokens` as the API's required `max_tokens`, and
  `reasoning_effort` as `output_config={"effort": ...}` — read off `anthropic`
  0.97.0's own typed surface on 2026-09-13. Its `sampling_controls` and
  `max_output_tokens` capability cells move to `supported`; the two agent
  runtimes' move to `unsupported` as a checked absence; `google-cli`,
  `google-sdk` and the three pending API runtimes stay `unverified`.

- **`Bridge.ask(connection, message, ...) -> Answer`: one call, one answer**
  (R11, ticket 1.8). `chat()` drained, in the library, so a one-shot call site
  stops writing its own loop. `Answer` is a new frozen dataclass — exported as
  `modelpass.Answer` — carrying `text`, `structured` (the parsed schema-bound
  answer), `usage` (the final cumulative), `receipt`, `status`, `reason`,
  `tool_calls`, `events`, `sampling_applied` and `sampling_notes`. A terminal
  that is not `ok` **raises** the errors `chat()`'s consumers already handle —
  `GuardStop`, `QuotaExhausted`, `VendorRunFailed` — so `ask` never returns a
  half answer that gets indexed as a finished one. There is no `raise_on_stop=`
  keyword: it would be one whose `False` could not be honoured. `cancelled`
  cannot happen here, because nothing closes the iterator. With `schema=`,
  `structured` is never `None` on an `ok` run; an adapter that ends `ok` without
  the `structured_output` event raises `AdapterFailed` naming the missing event.
  `connection` and `message` may be positional, the one place in the API they
  may be. No new error class: everything `ask` raises is a name consumers
  already import.

- **The `openai-api` runtime has an adapter** (R4, ticket 1.9). `pip install
  "modelpass[openai-api]"` (pins `openai>=2,<3`; written against 2.32.0 — a
  different extra from `openai`, which installs `openai-codex` for the agent
  runtime). Streaming chat, an in-adapter tool loop with no turn cap, native
  structured output, per-round usage, a key-fingerprint preflight with an
  optional cached `models.list()` probe, and graceful cancellation between
  rounds — the same shape `anthropic-api` set in ticket 1.6, down to the test
  file's section order. The client is constructed with an explicit `api_key=`
  from the connection, so an ambient `OPENAI_API_KEY` can never bill an account
  nobody named. Eleven capability cells moved to `supported` on a fake-transport
  test plus the installed SDK's typed surface; `thinking` stayed `unverified`
  and names the live test that moves it.

- **It speaks the Responses API, not Chat Completions**, and the reason is the
  event vocabulary: reasoning text exists as a stream event only on Responses (Chat Completions reports a
  token count and no text), `status` + `incomplete_details.reason` maps onto the
  terminal vocabulary one-for-one, and `max_output_tokens` is the field's actual
  name there. There is no option to select the other transport; that shape is
  `openai-compatible`'s, in ticket 1.10.

- **Differences from `anthropic-api` that a consumer can see**, each deliberate:
  OpenAI's cached prefix is reported *inside* `input_tokens` and modelpass's
  convention keeps it beside, so the adapter subtracts and both runtimes land on
  the same `TokenUsage`; `cache_write_tokens` is always 0 and
  `reasoning_tokens` stays folded inside `output_tokens`; the system prompt is
  flattened into `instructions=` with `flat_text` semantics and its
  `cache_control` markers are dropped with the receipt naming the drop; a schema
  is sent `strict: true` after `schema.to_openai_strict()`, with
  `schema.openai_strict_issues()` reported as receipt notes before the call; and
  no default output ceiling is invented, because the field is optional here.

- **`options={"reasoning_summary": "auto"}`** asks the Responses API for the
  reasoning summary that becomes `thinking` events. modelpass does not ask on its
  own: a summary is billed output nobody requested.

- **`tests/live/test_openai_api_live.py`** — marker `live`, deselected by
  default, gated on `SUBPASS_LIVE_TESTS=1` and on `MODELPASS_LIVE_OPENAI_API_KEY`.
  Four calls: a short chat, a tool round trip, a structured output against a
  schema that is not already strict, and one reasoning-effort call whose green
  run is what moves the `thinking` cell.

- **`modelpass connect` takes `--runtime NAME` and `--base-url URL`** (ticket
  1.9b). `--runtime` names one runtime exactly and accepts only a runtime of the
  vendor already on the command line, with the error listing that vendor's own.
  It completes a cell that had no command line: `modelpass connect anthropic
  --runtime anthropic-api --api-key-env ANTHROPIC_API_KEY` writes a connection on
  the **API** runtime that reads a **named environment variable** — the library
  has planned that shape since ticket 1.4, but the CLI could only reach an API
  runtime by way of `--api-key-stdin`. Every default is unchanged: a bare
  `connect` is still the subscription, `--api-key-stdin` alone still selects the
  vendor's API runtime (ticket 1.3), and `--api-key-env` alone still means
  metered billing on the agent runtime, because a variable does reach a launched
  child. `--runtime anthropic-sdk --api-key-stdin` is refused with the same
  sentence `Connection` has always refused `secret:` on an agent runtime with.

- **`google` and `compatible` are vendors you can type.** `modelpass connect
  google` means `google-api` (its two agent runtimes are gated by D5 and this
  subcommand has no way to ungate them), and `modelpass connect compatible
  --base-url http://localhost:11434/v1` points a connection at any OpenAI-shaped
  endpoint. `--base-url` is validated by the connection's own rules, so plain
  `http` is accepted on loopback and nowhere else. Both take either credential
  form.

- **The `openai-compatible` runtime has an adapter, and it is the first runtime
  whose capability cells move per *install*** (R4, ticket 1.10). Same
  `openai-api` extra — it is the same `openai` client pointed at somebody else's
  server. Streaming chat over **Chat Completions**, an in-adapter tool loop with
  no turn cap assembled from streaming tool-call fragments, native structured
  output, usage through `stream_options.include_usage`, a `models.list()` probe,
  and graceful cancellation between rounds: the shape ticket 1.6 set, a third
  time.

- **Chat Completions by default, `options={"wire": "responses"}` per
  connection.** The *opposite* decision to ticket 1.9's, from the same evidence: `openai-api` asked which surface says
  more, and this runtime asks which surface the thing behind the base URL
  actually implements. Ollama, LM Studio, vLLM, llama.cpp, a LiteLLM proxy and
  OpenRouter all implement chat completions; Responses is a minority. The
  `wire` option runs ticket 1.9's code path **unchanged** — the adapter is a
  subclass — for a gateway that does implement it. `openai-api`'s behaviour and
  its tests are untouched: two helpers there gained a `runtime` argument that
  defaults to what it always was, and the no-model refusal became a class
  attribute.

- **`modelpass verify <connection>` drives an OpenAI-compatible endpoint and
  records what worked.** The per-install `refine()` the plan named, and the only
  command in modelpass that spends in order to learn something — it says so
  before it does. One token-free model listing, one short chat, one tool round
  trip and one structured-output call decide six cells (`chat`, `streaming`,
  `incremental_text`, `usage_tokens`, `tools_in_process`, `structured_output`),
  which are written to the connection under the additive store key
  `verifiedCapabilities` and folded into a registry **copy** by the new
  `Bridge.registry_for(connection)`. `STATIC_TABLE` is never touched: two
  installs of this runtime can legitimately disagree about every cell. An
  endpoint that cannot be reached writes nothing, because a record saying
  "driven, and it does nothing" about a box that was switched off is worse than
  no record. The subscription half of `verify` is unchanged.

- **Consequence, stated plainly: an unverified `openai-compatible` connection
  cannot chat.** `chat` reads `unverified`, the bridge refuses, and the refusal
  now carries the capability table's own note — which on this runtime names
  `modelpass verify`. That is the tri-state working rather than a gap.

- **`credentialRef = "none"`** — a connection that declares no credential at all,
  accepted on `openai-compatible` and refused by name on every other runtime. A
  local Ollama authenticates nobody, and saying so is more honest than pointing
  at an environment variable that will never be set; the receipt reports the two
  states differently. The client is still constructed explicitly, with a visible
  placeholder in the `api_key=` slot the SDK requires, so D2's in-process clause
  is untouched. `modelpass connect compatible` with no key flag writes this
  shape; `--api-key-env` and `--api-key-stdin` still work for a gateway.

- **`StructuredOutputRejected`**, a `CapabilityNotSupported` subclass raised when
  an endpoint refuses the `json_schema` response format — which many compatible
  servers do. It is a capability refusal that could not be made before the call,
  not a run failure, and its message says what to try. modelpass deliberately
  does **not** fall back to `response_format: {"type": "json_object"}`, which
  constrains the answer to be JSON without constraining it to be your schema.

- **Usage is `None` rather than zero where a server reports none.** A compatible
  server may ignore `include_usage`; the adapter then emits no usage event at all
  instead of one full of zeros, because "nobody told us" and "this run cost
  nothing" are different claims.

- **`tests/live/test_openai_compatible_live.py`** — marker `live`, deselected by
  default, gated on `SUBPASS_LIVE_TESTS=1` and on
  `MODELPASS_LIVE_COMPATIBLE_BASE_URL` (naming the endpoint is the consent) plus
  `MODELPASS_LIVE_COMPATIBLE_MODEL`. It spends nothing but electricity against a
  local Ollama, and a green run moves nothing in the shared table, by design.

- **The `google-api` runtime has an adapter, and every API runtime now has one**
  (R4, ticket 1.11). New `google-api` extra (`pip install
  "modelpass[google-api]"`, pinning `google-genai>=1,<2`; written against
  **1.73.1**). Streaming chat over `models.generate_content_stream`, an
  in-adapter tool loop with no turn cap, native structured output
  (`response_mime_type` + `response_json_schema`), usage through
  `usage_metadata`, an opt-in `models.list()` probe, and graceful cancellation
  between rounds: the shape ticket 1.6 set, a fourth and final time. The runtime
  ships **ungated**, and the two Google *subscription* runtimes stay gated — the
  D5 amendment, unchanged by this ticket.

- **Eleven `google-api` capability cells moved to `supported`**, each on the two
  pieces of evidence this table asks for: a fake-transport test in
  `tests/test_adapter_google_api.py` and the installed `google-genai` 1.73.1
  typed surface. `thinking` stays `unverified` — the adapter maps a thought part
  to a `ThinkingEvent`, but thoughts are emitted only when the request asks and
  only by a model that thinks, and `tests/live/test_google_api_live.py::
  test_one_thinking_call` is the drive that moves it.

- **`mcp_servers` on `google-api` moved the *other* way**, from a checked absence
  to `unverified`. The shared "an API endpoint runs no MCP client" note is false
  for this vendor: `Tool.mcp_servers` is `list[McpServer]`, a per-run declaration
  asking Gemini to connect to a server itself. modelpass sends none and has
  driven none, so the honest cell is the open one. Same correction ticket 1.6
  made to `anthropic-api`'s `ttl_control`.

- **The `google-api` sampling row is driven and `verified`.** `temperature`,
  `top_p`, **`top_k`** and `max_output_tokens` are sent under their own names —
  `top_k` is the control this runtime has and neither OpenAI runtime does — and
  `reasoning_effort` becomes `thinking_config.thinking_level`, whose
  `LOW | MEDIUM | HIGH` are modelpass's own three words. **No `thinking_budget`
  is ever sent**: it is a token count whose allowed range the SDK documents as
  model dependent, and ticket 1.7 refused to invent one for Anthropic on the same
  ground. No default ceiling either, as on `openai-api`.

- **Thoughts are opt-in**: `options={"include_thoughts": True}` fills
  `thinking_config.include_thoughts`. modelpass does not ask on its own, because
  thought output is billed output nobody requested.

- `tests/live/test_google_api_live.py`, marker `live`, deselected by default and
  gated on `SUBPASS_LIVE_TESTS=1` plus `MODELPASS_LIVE_GOOGLE_API_KEY` — a
  variable of its own, deliberately neither `GEMINI_API_KEY` nor
  `GOOGLE_API_KEY`, the **two** ambient names `genai.Client()` discovers by
  itself and which the adapter's explicit `api_key=` makes unreachable.

- Docs: `docs/api-and-runtimes.md` §2.0d, the runtime status table, the sampling
  table and the README install line.

- **Per-call timeouts, typed retryability, a connection-level "never retry", and
  a written thread-safety contract** (R6, R7, ticket 1.12). Four contracts that
  were previously four consumer workarounds.

  **New contract names**, all exported from `modelpass`:
  `Timeout`, `Retryable`, `RetryVerdict`, `RunTimedOut`, `SessionBusy`,
  `classify_terminal`, `classify_error`, plus `TerminalStatus.TIMED_OUT` and
  `modelpass.testing.StallingAdapter`. On the LangChain leaf:
  `SubpassTimeoutError` (a `SubpassRunError` subclass, so the consumers matching
  these classes by name across the MRO keep working).

  - `Bridge.chat`, `Bridge.ask` and `Session.send` take
    `timeout=Timeout(total=..., first_token=...)`, or a bare number meaning
    `total`. On expiry the run is cancelled through the adapter's own `cancel()`
    hook and the stream ends with one terminal event, `status = timed_out`,
    carrying the tokens spent before the bound ran out. `ask()` and
    `chat(raise_on_stop=True)` raise `RunTimedOut`. Connections carry a default
    with the additive `timeoutSeconds` key; a call that names its own bound
    replaces it rather than being clamped by it.
  - **`TerminalStatus.TIMED_OUT` is a new member** rather than a `CANCELLED`
    carrying a reason. A retry loop wants a timeout and must never touch a
    cancel. Checked against all four consumers first: none exhausts the enum,
    and the one app that keeps status tuples at all keeps them as documentation,
    never as validation.
  - **Every terminal event and every error carries `retryable: Retryable`**
    (`yes` / `no` / `unknown`) and `retry_after` where the vendor named a wait.
    The table lives in one module, `modelpass.retry`, with a family per adapter
    kind and a dated note per row, and it is computed **from typed fields only —
    never from message text**. A consumer once substring-matched `"500"` out of
    `"stopAtTokens threshold 500000 reached"` and retried a deterministic guard
    stop four times against a live allowance; there is now a regression test
    named after that.
  - **modelpass still never retries.** The verdict is for the caller's loop.
  - **A connection may declare `retry = "never"`** (additive key), forcing every
    verdict on it to `no` with a note saying the policy is why. The receipt
    reports the stance before the run.
  - **The thread-safety contract is stated and tested.** One `Bridge` is safe to
    share across threads for `chat` / `ask` / `preflight` / `validate`; stores
    and the run log are guarded by locks; adapters may be shared. A `Session`
    takes one caller at a time and raises `SessionBusy` on contention rather
    than interleaving turns or deadlocking. `tests/test_thread_safety.py` runs
    concurrent calls through one bridge and asserts every result is its own.
  - Cancelling by closing the iterator is **unchanged** and now has a regression
    test that it cancels exactly once, with and without a bound configured.

- **An async face: `Bridge.achat`, `Bridge.aask`, `Session.asend` and
  `Adapter.arun`** (R1, R2, ticket 1.13). Every argument, gate, event, receipt,
  guard, run-log line and typed error is the sync twin's, because there is one
  implementation of each underneath.

  ```python
  async for event in bridge.achat(connection="claude-api", message="..."):
      ...

  answer = await bridge.aask("claude-api", "Score this: ...", schema=SCHEMA)

  async for event in session.asend("and then?"):
      ...
  ```

  - **`chat`, `ask` and `send` are unchanged**, and are not wrappers over the
    async ones. An async core with a sync wrapper would break every consumer
    calling from inside a running loop, which is three shipped integrations. The
    same rule holds at the adapter: the API adapters' `run()` is not
    re-implemented over `arun()`.
  - **Cancelling is `aclose()`**, where the sync contract is closing the
    iterator. It calls the adapter's own `cancel()` and joins the worker thread
    with a bounded wait. **Cancelled exactly once** still holds where a timeout
    already cancelled from the watchdog thread. Abandoning an async iterator
    without closing it cancels the run when the object is collected — best
    effort, and documented as best effort. New file:
    `tests/test_async_cancel.py`.
  - **`Adapter.arun` is concrete on the base class.** The default drives `run()`
    on a worker thread through a bounded queue, so every adapter gains an async
    face, including the two agent runtimes. The four API adapters override it
    natively with the vendor's async client, reached through a new
    `async_client_factory=` seam beside the existing `client_factory=`
    (`anthropic.AsyncAnthropic`, `openai.AsyncOpenAI`, `google.genai`
    `Client(...).aio`). No new dependency and no new pin: each vendor ships its
    async client in the package that is already required.
  - **A coroutine tool handler is awaited on your own loop** on those four
    runtimes. That is the point of the ticket: an async application's tool
    handlers reach their own session and pool without `to_thread` or
    `run_coroutine_threadsafe` around them.
  - **The subprocess preflight runs off the loop.** On the agent runtimes it
    launches a CLI, so `achat` hands it to a thread; on the API runtimes it is a
    credential lookup and runs inline. One consequence worth knowing: caller
    mistakes still raise from the `achat(...)` call itself, while what the
    preflight discovers raises on the first step.
  - **`SessionBusy` holds across both faces.** A sync `send` and an async
    `asend` contend for one lock.
  - **The LangChain leaf overrides async now**: `ChatSubpass._agenerate` and
    `._astream` run over `achat`, so `ainvoke` and `astream` stop running the
    sync path in an executor. `_generate` and `_stream` are unchanged, and the
    drift test that pins `ask` against `invoke` gained an async twin.
  - **Thread-safety contract, extended**: one `Bridge` is safe to share across
    threads, *and* one event loop may run many `achat` calls concurrently.
  - Internal, but visible in a stack trace: the pre-run pipeline is now
    `Bridge._prepare()` and the post-run folding is `modelpass/_fold.py`, a pure
    state machine both faces pump. The store, CLI, bench, `validate` and
    `preflight` stay synchronous on purpose.

- **`modelpass remove NAME` and `modelpass secrets`, and a command line that
  covers all six configurable runtimes** (ticket 1.14). `connect` could write a
  connection and a secrets entry and nothing on the command line could take
  either back; the bench's delete button was the only delete path.

  - `remove` prints the connection -- runtime, credential, guards, and which way
    the secret rule will fall -- and asks before writing. The rule itself is
    `ConnectionManager.remove_connection`, so the bench and the command line
    share one answer to "does the key go with it".
  - `secrets` lists the entries and the connections referencing each. An entry
    nothing references is named an orphan and left alone. No value is printed,
    and no flag prints one.
  - `check` reports what a drive found an `openai-compatible` endpoint doing,
    and on an undriven one says every cell still reads `unverified` and names
    the verify command. `list` shows the base URL, and `-v` adds the timeout
    bound, a `retry = "never"` stance and the verified cells.
  - Every command is now tested against every runtime `connect` can reach, in
    both credential forms, plus the two gated Google runtimes' refusal and every
    read path against an empty store and an unreadable one.

- **The bench covers the runtimes and the fields added since 1.3** (ticket
  1.14). Six runtime columns instead of two. Each connection row carries the
  base URL, the timeout bound, the retry stance and the capability cells a drive
  recorded, with the store's compatibility notes above the listing and a stored-
  keys panel below it naming each secrets entry and what references it.

  - Adding a connection goes through the 1.4 manager, with four credential
    forms: the runtime's login, a named variable, a key pasted into a write-only
    field that is never echoed back into the page, or none at all. Renaming goes
    through `rename_connection`, so the stored entry moves with the connection.
    An edit no longer drops `retry`, `timeoutSeconds` or the verified cells.
  - The Verify button dispatches the way `modelpass verify` does: identity on a
    subscription, a capability drive on `openai-compatible`, confirming first
    because it spends and writing nothing when the endpoint could not be reached.
    The playground's model picker uses what that drive saw the endpoint serving.
  - The run log shows cache breakpoints requested against honoured, sampling
    requested against applied with the notes, the `timed_out` status in as many
    words, and the retry verdict -- computed from the row's own runtime and
    status by `classify_terminal`, never stored.
  - The R14 redaction sweep now walks the bench's rendered pages.

- **`docs/guards.md` rewritten for a majority-metered world** (ticket 1.14).
  Four of six configurable runtimes are metered now. The no-defaults rule and
  the no-dollar-thresholds ruling both survive, and the document says why each
  survived that change; the vendor-side hard cap gets a section of its own with
  a link per vendor; and "when guards actually fire" now covers the in-adapter
  tool loop, where thresholds are evaluated between rounds.

### Changed

- The import package is `modelpass`; the distribution is `modelpass`; the console script
  is `modelpass`. Repository URLs point at `staceyfarias/modelpass`.

- The config home is `~/.modelpass/`. **On first use, if `~/.modelpass/` does not exist
  and `~/.subpass/` does, the old directory is copied forward** — connections, run log,
  anything else in it — and one note on stderr says so. The old directory is never
  deleted or moved: a tool still running 0.1.x keeps reading the file it always read,
  and the two copies diverge from that point.

- `MODELPASS_HOME` is the config-location override. `SUBPASS_HOME` is still honoured when
  `MODELPASS_HOME` is unset, with a `DeprecationWarning`.

- `modelpass.store.default_home()` is public, so a caller can ask where the store will
  land without constructing one.

- `plan_launch` produces an **empty** environment on the API runtimes. Nothing is
  launched there, and a scrubbed copy of `os.environ` that nobody launches
  invites an adapter to hand it to an SDK constructor whose own discovery would
  read a key the connection never named. D2's rule survives as the in-process
  clause on adapter-contract rule 1 — the credential is resolved explicitly and
  handed to the client constructor, and the vendor SDK never reads the
  environment — and rides on the receipt as two directives.

- **An unreadable connection file now reads as zero connections instead of
  raising** (R10). The connection file has caught up with the secrets file: a
  file this build cannot open or parse, or one whose `version` is not a whole
  number, reads as "nothing configured" — the same legitimate state a fresh
  install is in — and every read path carries a note saying the file could not be
  read (`store.unreadable_reason()`, `store.compatibility().notes()`,
  `secrets.notes()`, printed by `modelpass check`). Writes are unchanged and still
  refuse, naming the file and the reason, because rewriting bytes nobody parsed
  would destroy them. Before this, `modelpass list` on a machine with a corrupt or
  unreadable file could not speak at all, which is the moment a user most needs it
  to. `tests/test_nothing_configured.py` walks every read path against five
  states: no home directory, an empty home, an empty file, an unreadable
  connection file and an unreadable secrets file.

- Flattening block content on the agent runtimes joins blocks with one blank line again (`Message.flat_text`), as 0.1 did; `Message.text` stays a byte-faithful join for the API runtimes. Regression from the content-blocks change, caught by a consumer suite.

- **`Bridge.adapter_for` binds a lazily-loaded adapter to that bridge's own
  environment and secrets file.** The agent adapters never needed it — their
  credential travels in `PreflightPlan.env`, which the bridge built. An API
  adapter has no such mapping by design and resolves its own credential at the
  moment of use, so without this a bridge pointed at a test root or at an
  application's own directory would read the keys in the user's real
  `~/.modelpass/`. Duck-typed (`bind_resolution`), so only the adapters that
  resolve their own credential are touched; an **injected** adapter is left
  alone, because whoever constructed it chose its sources.

- **`manage.receipt_for` stays on the offline preflight for API runtimes even
  once an adapter exists.** Setup is the one caller that must check a key it has
  not written down yet; going through the adapter would resolve the reference
  from the file on disk instead and fail a connection that is about to be
  perfectly good. Nothing is lost — an API adapter's preflight *is*
  `api_preflight`, plus an opt-in probe setup does not ask for.

- **`ChatSubpass` passes sampling through instead of warning about it.**
  `temperature`, `top_p`, `top_k`, `max_tokens` and `reasoning_effort` on the
  constructor — and the same names through `bind(...)` for one call — map onto
  `Sampling`, and `response_metadata` gains `subpass_sampling_applied` and
  `subpass_sampling_notes`. The constructor-time warning is gone (it is a debug
  line now): it fired before a connection was resolved, so it could not know
  whether the runtime honours the value, and it cost more than noise — a
  desktop agent app withheld temperature from this class entirely rather than be
  shouted at, so a user who set one silently got nothing. No existing
  `subpass_*` key was renamed.

- `options={"max_output_tokens": N}` is now an **alias** for
  `sampling=Sampling(max_output_tokens=N)`, folded in by
  `RunRequest.effective_sampling` so one value reaches the wire and one appears
  on the receipt. It keeps working and is deprecated in the docstring; it does
  not warn yet.

- **`top_k` came off the `openai-compatible` sampling row** (ticket 1.10) and is
  now dropped with a note like every other unaccepted field. It is in neither of
  `openai` 2.32.0's create signatures, and the servers that take one disagree
  about where it goes — Ollama inside its own options block, vLLM at the top
  level — so the only way to send it was an `extra_body` guess that would ride
  along on every endpoint that does not take one. A named drop beats a silently
  different sampling. The row is now marked `verified`, and `temperature`,
  `top_p` and `max_output_tokens` (sent as `max_tokens`) are unchanged.

### Fixed

- **`Connection.vendor` no longer derives a vendor from the runtime's name.**
  `VENDOR_OF` in `runtimes.py` is the single source, and `openai-compatible`'s
  vendor is `compatible`. The old derivation read `"openai"` for a connection
  pointed at a local Ollama box, so `bridge.find(vendor="openai")` would have
  returned it beside real OpenAI accounts.

- **A `Runtime` member with no `STATIC_TABLE` row now fails at import** with a
  message naming the runtime and the fix, instead of surfacing as a confusing
  `ValueError` from inside `Connection.__post_init__` the first time somebody
  configured one.

- **Sessions are refused on the four API runtimes, at the bridge, before an
  adapter is loaded.** `new_chat`, `new_worker`, `resume_chat` and
  `list_sessions` raise `CapabilityNotSupported` naming the runtime and naming
  `bridge.chat(history=[...])` as the stateless alternative, whenever the
  `sessions_resume` / `sessions_fork` / `sessions_list` cells all read
  `unsupported`. The policy is read off the capability table and lives in one
  place, rather than being re-stated in each API adapter where the one that
  forgets degrades silently. `anthropic-api`'s own three refusals and their
  wording are unchanged; nothing routed through the bridge reaches them now. The
  refusal deliberately precedes the `enabled` check, because re-enabling the
  connection would not change the answer.

- **`new_worker()` on a runtime with no native toolbelt is refused instead of
  returning a chat wearing a worker's name** (design latent-defect list).
  `SessionRequest.native_tools` and `.appends_system_prompt` are both derived
  from `kind is SessionKind.WORKER` and never asked whether the runtime has a
  toolbelt or a persona to be true of. The `tools` cell now gates the worker
  door, first among `_open_session`'s gates, and `unverified` refuses as well as
  `unsupported`.

### Not changed, on purpose

- **`SubpassError` and its 23 subclasses keep their names**, inside `modelpass`. So does
  `ChatSubpass`, and so do the `subpass_*` keys in the LangChain adapter's
  `response_metadata`. These are caught and read by name across four consumer projects;
  renaming them is a contract change, not part of a rename, and it is out of scope here
  (DESIGN R9). They get their own decision.

- `SUBPASS_LIVE_TESTS`, `SUBPASS_CODEX_ROOT` and `SUBPASS_BRIDGE` are developer- and
  bench-facing knobs, not part of the published contract; they are left for a later pass.

### Deprecated

- `subpass` (the import package, the console script), `SUBPASS_HOME`, and the
  `~/.subpass` fallback. All four are removed in 0.3.0, once every consumer has migrated.

---


## 0.1.1 — 2026-09-13

The forward-compatibility policy for `~/.subpass/connections.toml`, shipped on its own
and before anything writes a new file shape. Several tools on one machine share that
file, so they will not all be the same build of subpass, and until now an older build
meeting a newer file had no behaviour worth relying on.

**The policy.** It is stated in the header comment subpass writes into every
connections file, and in the README's configuration reference:

- The file stays **version 1** across the coming API-runtime extension. New keys and new
  runtime values are **additive**. The version bumps only when an existing key changes
  meaning or disappears.
- A build **reads any version**. It refuses to *write* a file whose version is newer than
  its own, with an error naming both versions and saying a newer build is needed.
- A key this build does not recognise is **preserved verbatim** and **reported** — never
  a failure, and never dropped when the file is rewritten.
- An **unknown runtime or auth mode** refuses **that connection**, names the values this
  build knows, and leaves every other connection usable.

### Changed

- The config version check is `<` ("newer than this build"), not `!=`. An older file
  version reads without complaint; a newer one reads everything parseable. Reading no
  longer has a path that leaves `subpass list` and `subpass check` unable to speak.
- Unknown keys on a connection — and inside its `guards`, `guards.onQuotaExhausted` and
  `verifiedIdentity` sub-tables — are no longer errors. They survive a load/save round
  trip byte-for-byte, following the carry-through `[settings]` already had.
- A connection naming an unknown `runtime` or `authMode` is left out of `load()` instead
  of raising for the whole file, and is written back untouched. `get()` on it raises
  `InvalidConnection` naming the reason rather than `NoSuchConnection`, and `remove()`
  can still delete it.
- Everything else invalid — a guard above its stop, `enabled = "no"` — still refuses the
  file. Those are mistakes in a hand-edited file, and dropping the connection would hide
  one.

### Added

- `ConnectionStore.compatibility()` returns a `StoreCompatibility` report: the file
  version, whether this build may write, the carried keys per connection, and the refused
  connections with reasons. `subpass accounts` and `subpass check` print its notes;
  `Bridge.validate()` carries the per-connection ones as notes, not problems.
- `subpass.store.unknown_connection_keys()`, for a host application that wants the same
  answer about a table it holds itself.
- `ConnectionStore.save(..., drop=...)`, the one way a refused connection leaves the file.
- `tests/test_store_compat.py`, and a test asserting `subpass.__version__` matches
  `pyproject.toml`.
