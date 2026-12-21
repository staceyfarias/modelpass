# Is a shared document read back from the cache?

Real calls, one long document and a different question each, by
`python tests/cache_reuse.py --record`. Run it before a release, and read a change
from the last row for the same route as a change at the vendor or here.

* **one-shot**: a `chat()` a question, the document marked for caching.
* **session**: one conversation, the document in its system prompt.
* The percentages are how much of each call's input came from the cache. The first
  call always writes. Claude and every session must read on each later call; the
  OpenAI and Google APIs cache by themselves, so their one-shot calls stop at the
  first hit and fail only after eight misses. One-shot calls on the ChatGPT
  subscription (`openai-sdk`) are reported and never failed: nothing is promised there.

| Date | Runtime | Shape | Model | Read per call | Verdict |
| --- | --- | --- | --- | --- | --- |
| 2026-12-21 | `anthropic-sdk` | one-shot | claude-haiku-5-5 | 0%, 92%, 92% | reused |
| 2026-12-21 | `anthropic-sdk` | session | claude-haiku-5-5 | 0%, 99%, 99% | reused |
| 2026-12-21 | `openai-sdk` | one-shot | default | 0%, 0%, 0%, 0%, 0%, 0%, 0%, 0% | none (not promised) |
| 2026-12-21 | `openai-sdk` | session | default | 0%, 100%, 100% | reused |
| 2026-12-21 | `anthropic-api` | one-shot | claude-haiku-5-5 | 0%, 100%, 100% | reused |
