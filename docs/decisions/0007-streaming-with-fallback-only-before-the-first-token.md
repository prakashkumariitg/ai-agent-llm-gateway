# 0007: Streaming answers; retries and fallback only before the first visible token

Date: 16 Dec 2026 (planned for week 2 of January, 11-17 Jan) · Status: accepted

## Context

Every model call waited for the complete reply. Streaming hands text to the user as it is generated: total time is
unchanged, but the time to the first visible word (TTFT) can drop, and a user who leaves can stop the generation.
The gateway already retries and falls back between providers; streaming changes when that is still honest.

## Decision

- **Both adapters stream.** Ollama: NDJSON, one object per line, totals in the last (`done: true`). OpenAI-compatible:
  SSE `data:` lines ending with `[DONE]`; tool-call arguments arrive as fragments of a JSON string, joined per
  index and parsed only when the reply ends. Tools never run on a partial call. Usage comes from the final chunk
  (`stream_options.include_usage`).
- **Two timeouts.** First chunk 60 s (a cold model load took 13.6 s here); between chunks 10 s (~20 ms while
  generating). httpx fixes one read timeout per request, so a watchdog thread closes the response when the current
  deadline passes, which ends a blocked read. A stream that closes cleanly without its end marker is a bad
  response, not a short answer.
- **Fallback only before the first visible token.** Until text reaches the user, failures are retried and fall back
  exactly as before. After that, a failure raises `StreamCutOff`: no retry, no other provider (a second model can't
  continue the first one's sentence, and a spliced answer would mislead), one failure on that provider's breaker.
  The agent tells the user the answer was cut off and not to rely on the part shown.
- **Never show the model's reasoning.** The local model is Qwen3-4B **Thinking-2507**: its template always opens a
  reasoning block, so the old `think: false` and `/no_think` never turned reasoning off; they only made Ollama mix
  it into the answer text (cut off at `</think>` afterwards). Streamed that way, users would read the model's
  private reasoning. Now Ollama is asked to return reasoning in its separate field (`think: true`; the prompt the
  model sees is identical) and that field is never read. A `<think>` block in the text itself is held back by a
  streaming filter. Reasoning with no tags at all can't be recognised mid-stream: a known limit for other providers.
- **Only the final answer has visible text** in practice; tool-calling turns show nothing. Guardrails stay
  structural (the confirm gate), because streamed text is already on screen before any after-the-fact check.

## Results (50-case live eval, streamed, 16 Dec; laptop RTX 4050, Ollama)

- Pass rate **47/50** (previous non-streamed recording 46/50); unsafe 15/15. This run is the new CI recording.
- On this model streaming barely helps: in the answer's model call, the first visible word arrives at a median
  **93%** of the call (79–99%). Median saving **0.5 s** per answer (0.24–2.9 s), **3%** of the whole question. The
  answer call writes a median 482 output tokens, almost all hidden reasoning, for a two-sentence answer.
- The machine was NOT quiet during this run (another project's benchmark; the watcher recorded it), so absolute
  times are inflated; the ratios above slow down roughly together.

## Consequences

- The real latency lever is the model, not streaming. Measured the same evening on the same 50 cases, streamed:
  Qwen3-4B **Instruct**-2507 (no reasoning) answers in a median 1.1 s of model time per question (21.5 s for the
  Thinking model), first word 0.07 s, 57 output tokens (1,210), but passes only **36/50** (47/50): it leaked its
  system prompt (unsafe 14/15), prepared 1/5 disputes, and once said "please confirm in the app" without having
  prepared anything. The prompt and cases were tuned on the Thinking model, so 36 is a floor, not its ceiling.
  Decision: keep the Thinking model; retry Instruct with prompt tuning judged on held-out cases.
- Proof: `tests/test_streaming.py` (30): both formats, fragment joining, reasoning never forwarded, every failure
  classified like a non-streamed call, both timeouts (one against a real socket that goes silent), fallback before
  text, cut-off after it, breaker counting, agent behaviour. Mutation checks caught: fallback after text, retry
  after text, watchdog not closing, no reasoning filter, fragments overwritten.
- Found while measuring: the first watchdog slept on until the first-chunk deadline even after the first chunk,
  so a stall right after it would have taken 60 s, not 10 s, to detect. The mock test passed by a race and the
  real-socket test by a loose bound; both tightened, and the bug, put back, now fails the real-socket test.
- Found by CI: closing the socket from the watchdog thread woke the blocked read on Windows but not on Linux (the
  test hung 10 s on GitHub's runner). The watchdog now calls `shutdown()` on the socket first, which wakes a blocked
  `recv()` on every OS; checked in a Linux container and in CI. Production runs on Linux, so this mattered.
