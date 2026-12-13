# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **`/v1/images/generations` and `/v1/images/edits` are served from the ChatGPT
  subscription.** The subscription has no Images endpoint; the image is made by the hosted
  `image_generation` tool, called by the chat model the client names
  (`model: "mysubs/codex/<chat model>"`). This is omp's hosted image path
  (`images/openai-hosted.ts`) behind omp's Images encoding (`providers/images-server.ts`):
  the tool is forced with `tool_choice`, input images of an edit travel as `input_image`
  parts, and the `image_generation_call` result comes back as `data[0].b64_json`.
  - Why: the plugin already passed the tool through to the backend, and the backend ran
    it, but nothing delivered the result. Measured through the live gateway on 0.1.19:
    `/v1/responses` with `tools: [{"type": "image_generation"}]` answered 200 with an
    empty `output` after 13 s, output tokens counted; `/v1/images/generations` with a
    `mysubs/codex/*` model answered 400 `Invalid model name`.
  - The request goes out as a chat turn does: same token, session identity, headers,
    transport and replay gate. The turn leaves one spend row under the wire identity,
    priced by the carrier's tokens.
  - `size`, `quality`, `background` and `output_format` reach the tool as the client set
    them. With no `output_format` the tool is asked for `webp`, as omp asks; the response
    states the format of the bytes it carries.
  - Refused with 400, not answered with something else: `stream`, `response_format: "url"`,
    `n` above 1, `mask`, an input image given as a web URL, and a model of another
    subscription. A turn that ends without an image fails — 400 with the model's own words
    when it answered in prose, 502 when it answered nothing — where omp answers 200 with an
    empty `data` (docs/OMP.md).
  - Validated on a live gateway on 2026-12-13 (LiteLLM 1.113.1, Python 3.13,
    `gpt-6.1-sol` as the carrier), one request each: `output_format: "png"` answered 200
    in 21 s with a 1254x1254 PNG; no format answered a 1536x1024 WebP in 19 s; an edit
    with one 256x256 PNG answered in 18 s with the edit applied. Each left one spend row
    (`aimage_generation`, `openai/gpt-6.1-sol`, about 2,400 input and 100 output tokens).
  - `size` is a hint to the backend, not a contract: asked for `1536x1024`, it returned
    1774x887, and with no size it chose 1536x1024 for one prompt and 1254x1254 for
    another. The response's `size` is set only when the backend reports one the Images
    API declares.
  - `/v1/responses` and `/v1/chat/completions` are unchanged: a turn that calls the tool
    there still returns no image.

## [0.1.19] - 2026-10-09

omp 18.8.6. Of the 39 upstream declarations that changed since 18.4.4, 18 are ported and
21 change nothing here: websocket steering, clone helpers, consumer-side local-work timers,
Factory Droid and compaction paths. 642 anchors, against 615. Validated from a throwaway
proxy in the production pod against the three live subscriptions: 82 of 92 battery cases
passed, against 80 of 91 for 0.1.18. The other ten fail on 0.1.18 as well, for account
reasons listed below.

### Changed

- **Antigravity sends the current client version, as omp does.** The version comes from the
  Antigravity updater manifest (`PI_AI_ANTIGRAVITY_VERSION` overrides it; the fallback is
  `2.19.1`, up from `2.8.0`). It is resolved once per process and used for inference,
  discovery, usage and onboarding alike. Before this, the plugin sent a fixed `2.8.0`. The
  manifest said `2.21.1` on 2026-10-09; the account's catalog is the same at both versions
  today, but omp sends the current one because the backend gates newer models on it.
- **Tool call arguments are repaired the way omp repairs them** (`parseToolCallArguments`):
  relaxed JSON (single quotes, unquoted keys and values, trailing commas, comments, `True`/
  `None`, hex and binary numbers) is turned into valid JSON, and empty arguments become `{}`.
  Arguments that cannot be repaired still reach the client exactly as the model wrote them.
  The Codex response kept for replay stores the repaired arguments, so a repaired step still
  goes back with its reasoning. A call whose name is malformed is never replayed.
- **Anthropic follows the 18.8.6 catalog.** Opus 5.5 gets thinking prefix binding (with
  the binding-controls beta, including on turns that ask for no reasoning), and Haiku 5.5
  is adaptive with `display`. `temperature`, `top_p` and `top_k` are no longer sent to Opus
  4.7+, Sonnet, Fable and Mythos 5+, or Haiku 5.5+. They are removed before the temperature
  logic runs, so a dropped temperature no longer turns reasoning off.
- **Antigravity drops sampling parameters for Claude 5.5**, as omp does. Measured on
  2026-10-09: `claude-opus-5-5` and `claude-sonnet-5-5` on Antigravity answer 200 with or
  without them. This is parity with omp, not a fix for an error.
- **Tool schemas for Gemini and Cloud Code:** a multi-type `type` array becomes one `anyOf`
  branch per type, with keywords that belong to another type removed. `$id`, `$anchor`,
  `uniqueItems`, `contains`, `minContains`/`maxContains`, `additionalItems`,
  `contentEncoding`, `contentMediaType` and `contentSchema` are stripped. The differential
  fixtures were regenerated from omp 18.8.6's own TypeScript and gained 14 cases. Codex
  output is unchanged on every case.
- **The reasoning-loop guard ignores code lines.** Reasoning that drafts SVG, VRML or JSON,
  or ends inside an unclosed fence, repeats its structure by design and used to trip
  "8 near-identical segments". Prose loops, alone or between code, still trip.
- Antigravity discovery names a rejected credential (HTTP 401/403) instead of reporting
  that the endpoint did not respond. The credential file is not rewritten when a refresh
  returns the credential it already holds. `unsupported_native_inflight_message` is a
  retryable Codex event. The Codex `User-Agent` is `omp/18.8.6`.

### Known

- **The Antigravity account no longer serves Claude 4.6.** Its catalog lists
  `claude-opus-5-5` and `claude-sonnet-5-5` (low/medium/high) instead. A selection made
  before this answers "not served by this account" for `claude-sonnet-4-6` and
  `claude-opus-4-6-thinking`: run discovery again in `/mysubs` and apply. These
  account-side failures are 8 of the 10 failing battery cases, on 0.1.18 and 0.1.19 alike.
  The other two are `gemini-2.5-pro` (503, transient) and `gemini-3.1-flash-image`, which
  answers 400 to a text-only prompt.

## [0.1.18] - 2026-10-09

### Fixed

- **Codex tool loops keep their reasoning between steps.** omp sends each Codex response's
  own output items back on the next request (`convertMessages`, from the message's
  `providerPayload`): the encrypted reasoning, and every message's `phase` (`commentary`
  for a progress note, `final_answer` for the answer). A chat completions client can carry
  neither, so the plugin re-encoded its history from text and tool calls: every step reached
  the model with its earlier reasoning gone and its progress notes looking like final
  answers. OpenAI's own type for `phase` warns that dropping it on gpt-5.3-codex and later
  "can degrade performance". Compared request by request against omp 18.8.6 driving
  gpt-6-luna: instructions, tools, reasoning and `include` were identical; only those two
  were missing. Each finished Codex response is now kept in the process, keyed by the tool
  call ids the client answers with (or by the answer text), and replayed, sanitized as omp
  sanitizes it, when the client's message still matches what was sent: same account and
  wire model, same text, same calls and arguments. Anything else — an edited history,
  another model, an evicted or restarted cache — gets the re-encoded turn, as before. See
  `docs/DECISIONS.md` (D12).

## [0.1.17] - 2026-09-30

omp 18.4.4, and the rest of the upstream protocol inherited from it: the transport and its
retries, the stream readers and error mapping, and credential refresh are now omp ports too.
607 anchors (342 in 0.1.16). Validated against the three live subscriptions from a
throwaway proxy before release; every divergence from omp that remains is a live
measurement, recorded in `docs/OMP.md`.

### Fixed

- **The Codex quota card follows every request.** The `x-codex-*` rate-limit headers of each
  successful response update the plan and the 5h/7d bars; before, the card only moved when
  the usage probe ran, because the transport dropped response headers.
- **Codex tool continuations resend the turn state.** The `x-codex-turn-state` a turn's
  first response returns goes back on its tool-result follow-ups, and `x-models-etag` is
  echoed, as omp does; a new user turn starts without it.
- **Tool schemas are normalized as omp normalizes them**, byte for byte on 1,200 corpus
  schemas: for Codex, `oneOf` becomes `anyOf`, lookaround `pattern`s are dropped, bare
  objects gain `properties`; for Gemini, `propertyOrdering` is added and a nullable field
  no longer collapses the whole tool into an open object.
- **Errors keep their status.** An upstream HTTP error reaches the client with the status
  class omp's gateway gives it on every route (a Cloud Code 503 "No capacity" was a 500);
  an upstream 401 is a 401 `AuthenticationError`; a Codex stream cut before its terminal
  event is a 502 (was 500); a Cloud Code stream that ends without a finish reason fails
  with 502 instead of passing as a success; a model the upstream retired is a 404 (was
  500), which neither the client nor LiteLLM's Router retries.
- **A non-streamed Cloud Code turn that failed to sample is asked again**, up to three
  attempts: reasoning with no answer, or `MALFORMED_FUNCTION_CALL`. Measured on
  gemini-3.1-pro-low with a forced tool, 3-4 in 25 attempts ended that way, independently.
  A streamed turn (its reasoning already went out) and a refusal such as SAFETY still fail.
- **After a restart the selection screen showed nothing ticked**, and applying it as shown
  removed every model: the restored selection carried the public `mysubs/<provider>/` names
  while the page compares the bare ones.
- **Antigravity discovery no longer calls an advertised model verified.** The catalog kept
  listing retired models, and an unprobed discovery marked them verified, so three dead
  models stayed selected. Discovery now probes the models already selected (all of them
  when nothing is selected yet; one short billed turn each), lists the rest as unverified
  with the reason, and a selected model the upstream refuses or retired starts unticked,
  marked "not served". A probe that billed tokens counts as served even with no text (the
  8-token budget goes to thinking on thinking models), and a probe gets 30 s instead of 10:
  measured, thinking flash models take 9-25 s, and at 10 s most of the selection came back
  unprobed.
- **Failed turns are billed what the upstream reported**, at the wire rate, and a failed
  Messages or Responses stream no longer also logs a zero-token success.
- **Antigravity sampling reaches the backend.** `temperature`, `top_p` and `top_k` were
  silently dropped. Penalties on Gemini and `top_p` below 0.95 on a thinking Claude are
  still dropped: the backend refuses them (measured per field and family).
- **Antigravity: requests that always failed now work.** A Claude tool without parameters
  (400 `input_schema.type`); a small `max_tokens` on a thinking-only model such as
  gemini-3.1-pro-low (400 "Budget 0 is invalid"); and `reasoning_effort: "none"` on the
  models that refuse a zero budget (gemini-3.1-pro-low, gemini-pro-agent,
  gemini-2.5-flash(-lite), gemini-3.5-flash-lite, gpt-oss), which now keep thinking at the
  catalog minimum, as omp raises "no reasoning" to the lowest effort. The caller's
  `max_tokens` stays the total output: measured on 27 cases, none exceeded it.
- **Anthropic: the client's reasoning request reaches the wire.** An explicit
  `reasoning_effort` on an adaptive model went out as `medium`, a Messages client's own
  `output_config.effort` was overwritten, and a chat request's `max_tokens` was raised to
  the model ceiling.
- **Credential renewal is single-flight and locked on every path**, as omp's
  `OAuthRefresher`: requests needing a renewal at the same time share one token exchange
  across workers; a 401 on a token the clock still calls valid mints a new one instead of
  retrying the rejected token; two workers renewing different providers no longer undo
  each other's write; the token endpoint gets 30 s (Codex 15 s) instead of httpx's 5 s, and
  the exchange is capped at 10 s.

### Changed

- **omp 18.4.4 wire values**: Codex client `0.159.0` (newer SKUs such as gpt-6.1-sol become
  discoverable), user agent `omp/18.4.4`; `service_tier` `priority`/`scale` is not sent to a
  model whose advertised tiers don't list it.
- **Retries follow omp.** A persistent Codex 429/5xx is retried up to 6 times within
  omp's 5-minute budget (it was sent once); Antigravity gets omp's per-host attempts,
  retry hints, first-event and idle watchdogs (60 s first event on flash) and the
  empty-response replay. Nothing is retried once the client has seen an event. LiteLLM's
  Router does not retry these on top (measured: one client request, six upstream sends).
- **Stream readers are omp's** for Codex and Cloud Code: deltas routed to the item they
  name, text kept beside tool calls, compact JSON arguments in non-streamed answers,
  reasoning summary parts separated by a blank line, leaked `<think>`-style markup in
  Gemini text moved to reasoning, a Gemini turn that stops with nothing in it fails as
  "empty response".
- **Loop guards are omp's** (`Thinking loop detected: …`): exact cycles in reasoning on
  every model, omp's semantic heuristics on Gemini; a non-streamed turn is re-sampled up to
  3 times; the Codex whitespace brake counts per tool call and re-samples non-streamed
  turns.
- **Anthropic with no reasoning requested follows omp's thinking-off branch**:
  adaptive-only models get `output_config.effort: "low"`, budget models `thinking:
  disabled`, Sonnet 5.5 `between_tools`. A forced `tool_choice` is downgraded to `auto` on
  the models that refuse it, and signed thinking on Fable 5.1+/Sonnet 5.5 is sent with
  `prefix_mismatch_behavior: drop_block`.
- **Antigravity requests are omp's `buildRequest`**: `VALIDATED` by default, omp's
  forced-tool directive when Gemini must call a tool, Claude always `VALIDATED`, call ids
  and signature sentinels per model family, system messages merged, an assistant's
  `reasoning_content` replayed as demoted thinking, mismatched tool call/result histories
  repaired, and `requestId`/`sessionId`/`labels` per conversation inside `request`.
- **A refresh token the provider rejects for good is removed**: the card shows the
  subscription disconnected instead of presenting the dead grant every minute. A token
  response without `expires_in` is an error.

### Kept from 0.1.16 against omp (measured)

- Codex `reasoning_effort: "none"` on GPT-5.6+ is `# Juice: 0` (gpt-6-astra refuses
  `effort: none`); a Codex tool without parameters sends an empty object schema (omp's
  `parameters: true` is a 400); hosted tools are passed through.
- Legitimately repetitive visible output is never judged a loop (omp's guard cut "hello
  world" ×60 on Codex and Gemini); a Gemini turn cut by `max_tokens` while reasoning ends
  `length`, not "thought-only" (omp fails it).

### Upgrade note

0.1.16 processes do not take the new whole-file lock on `credentials.json`. Do not run
0.1.16 and 0.1.17 workers on the same credentials file at once; the gateway's `Recreate`
strategy already guarantees that.

## [0.1.16] - 2026-09-28

More of the upstream protocol inherited from omp 18.4.1, so that following omp stays a
mechanical port: 342 anchors (201 in 0.1.15), and the anchor check now also catches a
changed declaration, not only a renamed one.

### Fixed

- **`/v1/responses` is omp's Responses server** (`providers/openai-responses-server.ts`),
  for Codex and Antigravity, inbound and outbound. Defects it removes, each measured
  through the real proxy and the `openai` SDK:
  - no event carried `sequence_number`;
  - reasoning summaries and function-call arguments never streamed, and streamed output
    came in the wrong order;
  - `call_id` went out as the composite `call|item` id;
  - a turn cut by the output limit ended `completed` instead of `incomplete`;
  - a failure mid-stream had no `response.failed`;
  - `instructions`, `reasoning` and function-call / function-call-output input items were
    dropped before reaching the upstream, so multi-turn tool exchanges were lost;
  - the streamed `response.completed` reached the SDK with chat usage names
    (`input_tokens` was `None`), because LiteLLM's logging rewrote the event in place.
- **Google error finishes fail the turn, as in omp.** Only `STOP` and `MAX_TOKENS` are
  outcomes; `SAFETY`, `RECITATION`, `PROHIBITED_CONTENT`, `MALFORMED_FUNCTION_CALL` and any
  unknown reason now raise 502 `upstream_error`. Chat and Responses non-stream answer 502;
  streams end with an error (`event: error` on Messages, `response.failed` on Responses)
  instead of finishing. Before, they finished with `content_filter` / `end_turn` /
  `completed`.
- **Cached tokens are billed at the right rate.** `prompt_tokens` now includes cached
  tokens for every provider, as omp's `buildUsage` and LiteLLM's cost code expect.
  Antigravity had the cache subtracted twice (a 1000-token prompt with 400 cached priced
  as 600 minus 400 again), and a streamed `/v1/messages` turn from Codex billed its cache
  at the full input rate. Google usage is omp's `mapGoogleUsage` (prompt derived from the
  total when missing; cache clamped to the prompt), and Codex orchestration tokens are
  counted.
- **A braked stream closes the upstream.** When the whitespace brake or the reasoning-loop
  guard refused a turn, the HTTP stream to Codex or Antigravity stayed open and the
  subscription went on generating the turn it had just refused.
- **A request with no credential is refused up front** with `No API key for provider`,
  instead of going out with an empty bearer and failing inside the HTTP client.
- **`reasoning_effort: "none"` really turns reasoning off on Codex below GPT-5.6.** It sent
  no `reasoning` at all, so gpt-5.5 still reasoned (34 reasoning tokens measured live); it
  now sends `{"effort": "none"}` (0). From 5.6 on it keeps the `# Juice: 0` item: omp's
  Codex path sends `{"effort": "none"}` there too, which gpt-6-astra refuses with 400.

### Changed

- **Codex wire follows omp 18.4.1** (`openai-codex-responses.ts`, `request-transformer.ts`,
  pi-catalog `wire/codex.ts`). Validated against the live Codex backend before release.
  - Session identity per conversation, derived as omp's gateway derives it (the client's
    `prompt_cache_key`, then session/conversation ids in metadata or headers, then a stable
    hash of the conversation): `session_id`, `thread-id` and `x-codex-window-id` are no
    longer shared by every request of the process, and `client_metadata` /
    `x-codex-turn-metadata` carry the same identity.
  - Residency is sent for `no_constraint`, falling back to the compute claim.
  - No effort sent means no `reasoning` object (it used to default to medium with an
    `auto` summary), and the backend applies the model's default.
  - Input items take omp's shapes (system joined into `instructions`, compact tool-call
    arguments, tool-result images moved to a user item, malformed tool calls dropped), and
    `tool_choice` is sent only for a function that is offered.
  - Hosted tools (`web_search`, `image_generation`, …) are still passed through, although
    omp drops them: the Codex backend serves them.
- **Anchor check hashes the anchored declarations** against `tools/omp_anchors.lock`; see
  `docs/OMP.md` for the version-bump workflow.

## [0.1.15] - 2026-09-28

### Fixed

- **`/v1/messages` streamed by Codex or Antigravity is readable by Anthropic clients.** Four
  defects in the same stream, each measured through the real proxy and the `anthropic` SDK:
  - frames carried no `event:` line, and the SDK (and Claude Code) dispatch on it, so SDK
    clients received nothing while a curl-style read looked fine;
  - text and thinking deltas used the key `text_delta` / `thinking_delta` instead of
    `text` / `thinking` — confirmed on the live gateway;
  - `tool_use` and `thinking` blocks were never streamed, only the text;
  - a failure mid-stream ended the turn as if it had finished; an Anthropic `error` event
    is now sent before the failure is raised.
  The encoder is now ported from omp 18.4.1 `providers/anthropic-messages-server.ts` and
  anchored to it. A blocked answer (Antigravity SAFETY) reports `end_turn`, per omp's
  `mapStopReasonOut`, instead of claiming `stop_sequence`.
- **`tool_choice` on `/v1/messages` reaches Codex and Antigravity in their own shape.** The
  Messages form (`{"type": "auto" | "any" | "none" | "tool"}`) went through untranslated,
  and Codex answered every explicit choice with 400 `Invalid value` — found while validating
  this release on the live gateway, and already broken on 0.1.14. Ported from omp's
  `mapToolChoice`: `auto`, `required`, `none`, or the named function.
- **An operator's deployment with its own credentials is never served by a subscription.**
  On the Router chat path the name heuristic claimed unmarked deployments: an operator's
  `gpt-4o` with its own key was answered by Codex, and an operator's `claude-*` went out with
  the Claude Max token and was cloned by the Router. The same happened on a second hop
  (the Router calls `litellm.acompletion`) and through LiteLLM's own `/v1/responses` and
  `/v1/messages` bridges. Unmarked deployments with `api_key`, `api_base`, `base_url` or
  `litellm_credential_name` are now left untouched on every hop. Config-declared `claude-*`
  entries without credentials (DECISIONS D2) are still served by Claude Max, and their token
  now goes on the deployment, so they are no longer cloned on every rotation.
- **mysubs never pushes a Claude request past 4 `cache_control` markers.** An omp 18.4.1
  agent with `<project-context>` and `<memories>` in its system prompt, or any client already
  spending 4 markers outside the system prompt, got a fifth one from mysubs, and Anthropic
  answers that with 400.

### Changed

- **Anthropic system cache breakpoint follows omp 18.4.1.** `<project-context>` joins
  `<memories>` as volatile; the breakpoint sits before the first volatile block, and a
  client's system marker is moved there rather than joined by a second one. The chat route
  keeps each client system message as its own block, as LiteLLM would, and the breakpoint
  never lands on the injected identity alone.
- **omp pin 18.3.2 → 18.4.1**, and the Codex `User-Agent` says `omp/18.4.1` (it said
  `omp/18.2.6`).
- **CI runs the whole suite on LiteLLM 1.101.0 as well as the latest release**, on Python
  3.11–3.13. Until now only the contract tests ran against 1.101.0. Installs go through uv,
  the cost map is the bundled one, and the `anthropic` SDK is a dev dependency so the
  client-side tests run.

### Removed

- `registry.is_declared`, `ModelRegistry.evict_shadow`, `remember_not_found` and
  `is_known_bad`: no production caller, and `is_declared` was wrong against the real Router,
  which gives config entries a hashed id.

## [0.1.14] - 2026-09-28

### Removed

- **The empty output ceiling stated for Codex models.** 0.1.13 put
  `max_output_tokens: None` on them so the proxy would stop showing LiteLLM's 128000. It
  never reached the proxy: the Router stores `model_info` with `exclude_none`, so the key
  was dropped on injection and `/model/info` went on showing 128000 — measured on the live
  gateway after deploying 0.1.13. A test that enriched a hand-built dict, skipping the
  Router, had passed. There is no way to state "none" through the Router, so the code is
  gone; the contract test now goes through the real Router. Nothing changes on the wire:
  Codex requests still carry no output cap.

## [0.1.13] - 2026-09-28

### Fixed

- **A rotating Claude token no longer clones the deployment.** The router path handed the
  OAuth token to LiteLLM in the request kwargs, which the Router reads as a client-side
  credential: `Router._handle_clientside_credential` upserts a copy of the deployment per
  distinct key. Measured on the live gateway after 21 h: 60 managed deployments for 49
  names, `claude-opus-5-5` seven times, every copy carrying `managed_by` and a stale token.
  The token now goes on our deployment's `litellm_params`, and the copies stop. Existing
  copies go away on the next restart or apply.
- **Claude requests go out at the model's own output ceiling**, as Claude Code and omp
  18.4.1 do ("OAuth and API-key requests alike get the full model ceiling; Claude Code
  itself requests 128k on Opus 5.5"). The ceiling comes from Anthropic's `/v1/models`,
  carried on the deployment: 128000 for the 5.x and 4.6-and-later families, 64000 for the
  4.5 ones — measured, the first value the upstream refuses is one above each. A caller
  asking for more is lowered to it; a caller asking for nothing gets it, where the thinking
  path used to fill in budget + margin. A model with no declared ceiling gets 64000, omp's
  value for that case. Existing deployments carry no ceiling until re-applied from
  `/mysubs`, and run at 64000 until then.
- **Antigravity no longer invents an output ceiling.** A flat 64000 was sent whenever the
  caller asked for none: below the 65536 the gemini 3.x variants accept, above the 4096 and
  32768 of the `tab_*` models and `gpt-oss-120b-medium`. The caller's value is sent,
  lowered only to what the catalog declares; with neither, the catalog's is sent; with no
  declaration, the field is omitted, as omp does.
- **The Responses stream works on LiteLLM 1.103.0.** Its base iterator gained
  `_generated_tool_arguments`, which inherited methods append to and read; the plugin's
  stream did not set it, so the read raised mid-stream.

### Added

- **`model_info.max_output_tokens` states what the provider declares.** Anthropic from
  `/v1/models` (which now answers a subscription token); Antigravity from `maxOutputTokens`
  in its catalog; Codex as explicitly empty, because its backend refuses
  `max_output_tokens` and LiteLLM would otherwise fill 128000 from its price map.
  Undeclared ceilings are left out. Declared ceilings reach existing selections when they
  are next applied from `/mysubs`; the Codex one is added on read.

## [0.1.12] - 2026-09-26

### Added

- **Claude Opus 5.5 (`claude-opus-5-5`) in the curated Anthropic list.** New in the OMP
  18.3.2 catalog. Measured on the Max subscription through the live gateway: the probe
  answers 200, and thinking behaves like Opus 5 — adaptive 76 chars, budget 0 — so it
  takes the adaptive default and stays off `BUDGET_ONLY_MODELS`. LiteLLM already prices it
  ($4 / $20 per Mtok). `claude-mythos-preview`, also new there, answers `not_found_error`
  on the same account and stays out.

### Changed

- **OMP anchors follow 18.3.2** (was 18.2.6). Three anchors had moved upstream, with no
  change on the wire:
  - the usage endpoint's base left `usage/claude.ts` (`DEFAULT_ENDPOINT`) for
    `usage/claude-api.ts` (`DEFAULT_CLAUDE_API_BASE_URL` + `claudeOAuthBaseUrl`); the URL
    is still `https://api.anthropic.com/api/oauth/usage`;
  - `claudeCodeUserAgent` became `getClaudeCodeUserAgent`, and the pinned CLI version
    `2.1.257` → `2.1.280` (`DEFAULT_CLAUDE_CODE_VERSION`), now anchored by value.
    `CLAUDE_CODE_VERSION` follows it. It does not reach the wire: the `User-Agent` stays
    this package's own.

## [0.1.11] - 2026-09-25

### Fixed

- **Claude Code works through the gateway again: the cache ttl follows the caller.**
  Claude Code marks its own prefix with `cache_control` and no explicit `ttl`, which is 5m
  on the wire. Anchoring ours at the 1h default behind it is a hard 400, so every Claude
  Code request failed before reaching the model:

  ```
  messages.1.content.0.cache_control.ttl: a ttl='1h' cache_control block must
  not come after a ttl='5m' cache_control block
  ```

  The order Anthropic enforces is fixed — `tools`, `system`, `messages` — so a 1h marker
  anywhere behind the caller's 5m one is rejected regardless of where ours went.

  `client_uses_short_ttl` tells the two cases apart. A request the caller never marked still
  gets the 1h anchor, which is where the long cache pays off; one it marked without a ttl
  follows the caller's choice rather than its error. Verified on a live gateway: the Claude
  Code shape answers 200 where it used to 400, Codex and Antigravity are unaffected, and an
  unmarked request still caches for an hour (`cache_creation=2630`, then `cache_read=2630`).

- **Codex discovery asks the account what it serves, instead of shipping a list of names.**
  `CURATED_CODEX` was the source of truth for the family, so a model the constant did not
  name could not be found however well the probe worked. `gpt-6-luna` and `gpt-6-sol` were
  served for days while discovery kept reporting five models. Reported in
  [#2](https://github.com/eduardopessin/litellm-mysubs/issues/2) by @hanzhichao2000.

  The module used to skip `/backend-api/codex/models` on the grounds that what it
  advertises had not been measured against a subscription account here. Measured on
  2026-09-25 against a `plus` account, it answers 200 and lists exactly what the probe
  verifies, plus the two names the constant lacked:

  ```
  GET /backend-api/codex/models?client_version=0.153.0  ->  7 models
  GET /backend-api/codex/models?client_version=0.155.1  ->  9 models (+gpt-6-sol, +gpt-6-luna)
  ```

  Two details cost the earlier attempt its verdict. `client_version` is a **query
  parameter**, not only the `version` header the inference path sends — omit it and the
  endpoint answers `400 Field required`, which reads as "no catalog here". And the payload
  is large enough that a truncated read leaves invalid JSON, which reads as a broken one.

  So the gate applies to the catalog, not just to inference: at `0.153.0` those two names
  are absent from the listing, and no probe finds a name nobody asked about.

  `CURATED_CODEX` stays as the fallback for an unreachable catalog, and falling back is
  labelled — a list assembled from the constant must not read as one the account confirmed.
  Anthropic keeps its curated list: `/v1/models` answers 401 with a subscription token and
  the public catalog does not predict the served set.

  The `gpt-5.6-*` family is left alone. The issue reports it as no longer served; on the
  measured account all three answer at both client versions, so removing them would drop
  three working models. An account that does not serve them will now say so itself.

### Changed

- `CLIENT_VERSION` to `0.155.1`, which is also what `pi-catalog` 18.3.1 pins, independently
  of the measurement above.
- `codex-auto-review` and `gpt-reserve` are filtered out of the catalog listing. Both are
  advertised in every measured response and neither serves a turn.

## [0.1.10] - 2026-09-22

### Removed

- **The streamed-spend fix from 0.1.8 and 0.1.9, which never worked.** Both releases
  claimed to stop streamed Claude turns being logged at zero cost. Neither did, and the
  code sat in the package doing nothing. It is gone.

  The diagnosis in those changelogs was right: Anthropic reports the dated build, LiteLLM
  prefers that name for pricing since `134a4cd9fd`, and the price map carries the family.
  What was wrong was where the fix was applied.

  0.1.8 rewrote the chunks coming out of the stream, but the cost is computed inside
  `CustomStreamWrapper` from a value `chunk_creator` reads off the raw chunk first.
  0.1.9 corrected that attribute through `chunk_creator`, which is the right place for a
  plain wrapper, except the Router interposes a `FallbackStreamWrapper` that overrides
  `__anext__` and never calls `chunk_creator` at all. That class is defined inside
  `_acompletion_streaming_iterator`, so it is not importable and the tests could not have
  constructed it. All three attempts were verified against a hand-built
  `CustomStreamWrapper` that behaves differently from the object the proxy actually gets.

  The bug is upstream and is being fixed there: BerriAI/litellm#42161, with a PR at
  BerriAI/litellm#42467. Until that lands, an explicit `input_cost_per_token` in a
  deployment's `model_info` works around it, by setting `custom_pricing` and
  short-circuiting the preference.

  Tool-name aliasing from 0.1.7 is untouched and still works. Only the cost handling was
  removed.

### Fixed

- `LICENSE` is plain MIT again, so GitHub recognises it instead of reporting
  `NOASSERTION`. The oh-my-pi attribution it used to carry mid-file moved to `NOTICE`,
  which ships in the wheel alongside it.

## [0.1.9] - 2026-09-22

### Fixed

- **0.1.8 did not actually fix the streamed spend.** The rollout went out, the row still
  read `0.00000000`, and the mistake was in where the correction was applied rather than
  in the diagnosis.

  0.1.8 re-wrapped the stream in an async generator and rewrote the chunks it yielded.
  Two things wrong with that. The cost is computed **inside** `CustomStreamWrapper`, from
  `self._provider_response_model`, which `chunk_creator` reads off the raw chunk before
  anything downstream sees it — so rewriting what comes out changes nothing. And the
  proxy needs the wrapper object itself, because it reads the finished turn off it; a
  generator in its place loses that interface.

  The wrapper is now corrected in place and handed back as itself, with `chunk_creator`
  wrapped — the one place every chunk passes through. Verified against a real
  `CustomStreamWrapper` rather than a stand-in, which is what the new tests do: with
  0.1.8's shape restored, five of them fail.

## [0.1.8] - 2026-09-22

### Fixed

- **Streamed Claude turns are priced again.** The spend row for a streamed call read
  `0.00000000` while the same prompt, unstreamed, was costed normally. Measured on the
  live gateway, three pairs a second apart:

  | streamed | prompt | completion | spend |
  |---|---|---|---|
  | no | 38 | 21 | 0.00071500 |
  | yes | 38 | 24 | **0.00000000** |
  | no | 38 | 24 | 0.00079000 |
  | yes | 38 | 24 | **0.00000000** |

  86 of the last 100 rows carrying tokens were at zero, including turns of 198k prompt
  tokens.

  The cause is upstream and needs no subscription to see
  ([BerriAI/litellm#42161](https://github.com/BerriAI/litellm/issues/42161)). Anthropic
  names the dated build in `message_start`, so a streamed turn arrives with
  `provider_response_model = claude-opus-5-20250930`. Since LiteLLM `134a4cd9fd` the cost
  calculation prefers that field over `response.model` — and the price map carries
  `claude-opus-5`, not the dated build. Same usage, one field apart, on 1.101.0::

      provider_response_model=claude-opus-5-20250930  ->  0.0
      provider_response_model=claude-opus-5           ->  0.00079
      (field absent)                                  ->  0.00079

  Unstreamed turns carry no such field, fall through to `response.model` and price
  correctly, which is why only streaming lost the money.

  Anthropic has no branch in `dispatch` — it is served by LiteLLM's native client — so
  the response on its way back through the wrapper is the only place this package can
  correct it. The field is rewritten to the name that has a rate rather than dropped: it
  is the provider's own answer about which build served the turn, and that belongs in the
  log. A dated name that has a rate of its own (`claude-haiku-4-5-20251001`) is left
  alone, and only a trailing 8-digit date is trimmed, so a build number or a size suffix
  is never mistaken for one.

  This is a workaround for a defect that is not ours, and it should come out when the
  upstream fix lands. A deployment with an explicit `input_cost_per_token` in
  `model_info` is unaffected either way: that sets `custom_pricing` and short-circuits
  the preference.

## [0.1.7] - 2026-09-22

### Fixed

- **A Claude subscription no longer reports "out of extra usage" with credit on the
  account.** Three tool names declared together — `skill_manage`, `skill_view` and
  `skills_list` — are read by Anthropic as a third-party agent, and the turn is refused::

      400 You're out of extra usage. Add more at claude.ai/settings/usage and keep going.

  The account is fine, and that is what made it hard to see: the operator tops up, the
  error persists, and a plain `curl` to the same model answers 200. What differs is the
  tool list. Measured on the live gateway against `claude-opus-5`, everything else held
  equal:

  | tools in the request | status |
  |---|---|
  | 25 client tools, names untouched | 400 |
  | the same 25 minus the trio | 200 |
  | the trio alone | 400 |
  | any two of the three | 200 |
  | 25 with the trio under `mcp__` | 200 |

  Not a size limit: padding the set back to the same byte count without the trio still
  passes (45152 bytes) while the trio fails at 45300. Not a credit limit either — the
  same credential serves the 200s in the table.

  The trio now travels under `mcp__`, the namespace Claude Code itself uses for
  MCP-provided tools, and the response is mapped back so the client only ever sees the
  names it declared. Renaming happens only when all three are present, because any two
  pass and renaming them would buy nothing.

  Two details that a first attempt got wrong, both found by testing rather than by
  reading:

  - `tool_choice` names a tool. Renaming the tools and leaving the choice behind points
    at a tool the request no longer declares — `400 Tool 'skills_list' not found in
    provided tools`. Both spellings are followed, the OpenAI `{"function": {"name": …}}`
    and the Anthropic `{"type": "tool", "name": …}`.
  - The response is not a dict. LiteLLM's native client answers with pydantic models, so
    a mapping-only walk left the alias in place on precisely the route that serves
    Anthropic — `dispatch` has no branch for it. Both shapes are walked now, along with
    the `tool_use` blocks `/v1/messages` emits and the `delta` a streaming chunk carries.

  A name already taken in the same request is skipped: two identical tool names is a hard
  400, strictly worse than the fingerprint being avoided.

## [0.1.6] - 2026-09-21

### Added

- **`/v1/messages` serves every subscription.** Anthropic-native clients speak Messages,
  and answering only chat-completions and Responses made each of them adapt — which is
  what a proxy exists to avoid. Measured on the live gateway, two of the three columns
  were 401s:

  | | chat | responses | messages |
  |---|---|---|---|
  | `mysubs/claudecode/*` | 200 | 200 | **401** |
  | `mysubs/codex/*` | 200 | 200 | **401** |
  | `mysubs/antigravity/*` | 200 | 200 | 200 (LiteLLM's own adapter, not this plugin) |

  The 401 is the failure mode the Responses route had before 0.1.3, for the same reason:
  with no interception the request reaches LiteLLM's native client, and the credential is
  OAuth — it lives in the store, not in `config.yaml`.

  Only the **envelope** is translated. The turns converge on the canonical list `dispatch`
  already consumes and each provider keeps its own wire, so Codex still goes out as
  Responses and Antigravity as Cloud Code, both inheriting every fix below. A defect fixed
  on one route cannot leave another behind.

  Claude Max is the deliberate gap: Messages *is* its wire, so the translation is declined
  and the native path answers it. Two things that declining does **not** excuse, both found
  by deploying and both now covered by tests: the OAuth token still has to be injected
  (`401 Missing Anthropic API Key`), and the Claude Code identity belongs in the top-level
  `system` rather than in `messages[0]` (`400 messages.0: use the top-level 'system'
  parameter`). Placement is a parameter on `build_request` now, because both callers are
  legitimate and only the route knows which is which.

  Streaming replays the finished turn as the Anthropic event sequence. The upstreams do
  not speak it, so translating mid-flight would mean inventing block indices; producing
  the turn first keeps them contiguous, which is what a client tracking them needs.

### Fixed

- **Claude served by Antigravity lost its tool call ids.** `supports_function_ids` gated
  the id on the model name starting with `gemini-3`. Antigravity also serves Anthropic,
  and those run on Vertex, where `tool_use.id` is required — so every Claude served there
  sent `functionCall` with no id. The first turn passes, and the one carrying the result
  back is refused:

  ```
  HTTP 400 messages.1.content.0.tool_use.id: Field required
  ```

  Measured over one omp run: 76 failures on `claude-opus-4-6-thinking` and 70 on
  `claude-sonnet-4-6`, every one on the second turn, while the same models served natively
  by Anthropic were fine. Any agent that uses tools was broken on those two.

- **The thinking budget ignored the caller's output ceiling.** `maxOutputTokens` and
  `thinkingBudget` travelled independently — the ceiling is the client's, the budget comes
  from the catalog — and on the Anthropic backend they are not independent. Two bounds
  apply at once and they close on each other:

  ```
  max_tokens     > budget_tokens    (the ceiling has to leave room)
  budget_tokens >= 1024             (Anthropic's own minimum)
  ```

  So a ceiling of 1024 or less admits no valid budget at all; capping at three quarters —
  the first attempt — merely swapped one rejection for the other. Such a turn is now served
  with thinking off rather than failing: the caller asked for a ceiling, not for reasoning.
  Above that the budget is capped at `ceiling - 1`, never below the floor.

- **A quota refusal reached the client as HTTP 500.** `UpstreamError` carries the real 429,
  but the proxy has no class for it, so an unrecognised exception is reported as
  `internal_server_error` and the status survives only as text inside the message. A client
  cannot back off on a 500, and backing off is the one correct response here. A 429 is now
  raised as `litellm.exceptions.RateLimitError` on both the streaming and non-streaming
  paths; nothing else is remapped, and `RemapRequired`/`RedeemRequired` stay as they are —
  they are signals to `plugin.py`, not answers to the client.

- **A 429 tried the second Antigravity host for nothing.** Failover exists for endpoint
  faults, and a quota refusal is not one: both hosts front the same account and the same
  quota, so the second request repeats a refusal already known. It turned an ~11 s failure
  into ~22 s and changed nothing else. 404 and 503 still fail over.

- **`/v1/responses` turns produced no spend row.** There are three paths, not two, and the
  Responses route had neither of the other two's logging. It is the path that matters most
  in practice: a client that discovers models through LiteLLM routes every OpenAI-backed
  model here, because the plugin declares `providers: ['openai']` on those deployments.

  Measured on the live gateway: an omp run exercising all five Codex models end to end left
  no Codex row of any kind, while Anthropic and Gemini — which go through chat — logged 33
  and 50 over the same minutes. Same accounting hole 0.1.5 closed for chat:
  `x-litellm-key-spend` undercounts and per-key budgets never see these calls.

- **Claude Max on `/v1/messages` answered 401, then 400.** Declining the translation
  routes the turn to LiteLLM's native path, which does not excuse the two things the
  plugin still owes it: the OAuth token has to be injected (`401 Missing Anthropic API
  Key`), and the Claude Code identity belongs in the top-level `system` rather than in
  `messages[0]` (`400 messages.0: use the top-level 'system' parameter`). Placement is a
  parameter on `build_request` now, because both callers are legitimate and only the route
  knows which is which.

- **Spend rows named the model the client asked for, and no provider.** The row reads its
  identity off the logging object, per request — and a request served by this plugin never
  reaches the provider client that would fill those in. Measured on the live gateway: rows
  served natively read `anthropic/claude-opus-5` + `anthropic`, rows served here read
  `mysubs/antigravity/...` with an empty provider. An empty provider is also what leaves
  the Logs tab without an icon, and a name with no rate is what left the cost at zero.

- **Rows carried the right name and still billed nothing.** `completion_cost` was asked
  under the public name, which has no entry in the price map. Measured on 1.101.0 with
  identical usage: `("mysubs/codex/gpt-5.5", "custom_openai")` → `0.0`, and
  `("openai/gpt-5.5", "openai")` → `0.0202325`. 49 of 50 rows were at zero, including
  `claude-opus-5` turns of 123k tokens whose rate is in the map. A model with no rate now
  leaves the field unset rather than asserting the turn was free.

- **Every row read `duration = 0` and had no TTFT.** One instant was captured after the
  await and passed as both `start_time` and `end_time`, so the duration was never measured
  rather than merely small — natively-served rows alongside read 3.9 s to 14 s. TTFT needed
  a second fix and then a third: writing `model_call_details["completion_start_time"]` is a
  no-op, because `_success_handler_helper_fn` tests the **attribute** and overwrites it
  with `end_time`; and timing the first event of any kind measures `response.created`,
  which this plugin emits before the upstream has answered. Measured: `ttft=1ms` against a
  114-second turn. It is taken at the first event carrying output now, through
  `_update_completion_start_time`, which is what LiteLLM's own `_process_chunk` calls.

- **A streamed `/v1/responses` turn left no row at all.** Four defects stacked, each
  hiding the next, and the client got a correct answer every time:

  | # | cause |
  |---|---|
  | 1 | logging sat after the `async for`; the proxy closes the generator at `response.completed`, so `GeneratorExit` discarded it |
  | 2 | the object had no `completed_response`, which is where the proxy reads the finished turn |
  | 3 | it was not a `BaseResponsesAPIStreamingIterator`, so the Router's `isinstance` gate handed it back raw |
  | 4 | the success handler was given `result.response` instead of the terminal `ResponseCompletedEvent`, and `_get_assembled_streaming_response` returns `None` for anything else — silently |

  Subclassing the base means inheriting its methods, so every attribute its constructor
  sets is mirrored by hand; `_stream_created_time` is read on every `__anext__` and
  `_hidden_params` is what the proxy reads to build `x-litellm-model-id` and friends.

- **Gemini turns were costed zero because the effort is part of the model id.**
  `gemini/gemini-3.6-flash-low` has no rate; `gemini/gemini-3.6-flash` does. Effort changes
  the thinking budget, not the per-token rate, so the base name is what the turn is priced
  against — and only when that name actually has a rate, which keeps `gemini-3-flash-agent`
  from being repriced against a sibling it merely shares a prefix with. Recovers 21 of the
  32 served models; the other 11 have no rate under any name and stay unpriced.

- **Gemini on `/v1/responses` was delegated, and delegating does not stop the turn from
  spending the subscription.** The native path prices from the response object, which
  carries the public name and `cost: None` — the mechanism of
  [BerriAI/litellm#42161](https://github.com/BerriAI/litellm/issues/42161), on this route.
  Stamping the identity before the hand-off fixed the provider and not the name. The turn
  is served here now.

  The first version of that serving was a shortcut: it awaited the whole chat turn and
  replayed it as two events. It answered and it priced, and it was not a stream. Measured
  against Codex on the same route and prompt:

  ```
  codex   events=7117  deltas=7107  ttft=    30ms
  gemini  events=   2  deltas=   0  ttft= 20911ms
  ```

  A client reading `text_deltas` got nothing for 21 seconds — same route, same client, two
  contracts. Nothing about the incremental form was Codex-specific: `_ResponsesStreamState`
  already owned every id, index and sequence number. The driver is parameterised by spec,
  reader and usage mapper now, and both subscriptions emit the same sequence: 61 events and
  29 ms on the wire, against Codex's 24 ms.

- **A quota refusal on `/v1/responses` reached the client as HTTP 500.** `dispatch` has had
  the `UpstreamError` translation since the chat route existed; `dispatch_responses` never
  did. It went unnoticed while Gemini was delegated, because LiteLLM's native path
  normalised the error on the way out. A client cannot back off on a 500.

- **A logging failure could truncate a paid-for stream.** `_emit` set its guard before
  unprotected work: both stamps begin by reading `logging_obj.model_call_details`, outside
  the `try`. Measured against a logging object whose attribute raises: 0 of 3 events
  delivered, with `_emitted` already set so `aclose()` would not retry and the `except`
  never ran — the silent-failure mode the surrounding commits existed to remove.

- **The plugin's own diagnostics went nowhere.** `verbose_proxy_logger` is the only logger
  with a handler inside the proxy — the root has none — and it sits at WARNING by default.
  A `getLogger(__name__)` wrote to nothing and an `.info()` was dropped by level, which is
  why a diagnostic build looked like code that never ran. Three `contextlib.suppress`
  blocks that hid real failures (route binding, model reapply, the stream's own emit) now
  report, and the gateway sets `LITELLM_LOG=INFO`.

- **`/v1/messages` replayed the finished turn instead of streaming it.** The same defect
  as on `/v1/responses`, on the last route that still had it, and defended by the same
  argument: that a translated stream would have to invent block indices mid-flight. The
  indices are ours either way — neither upstream sends them — so numbering blocks as they
  open is no more invented than numbering them at the end, and it is what lets text leave
  as it arrives.

  Measured on the live gateway, same prompt and ceiling, `events / deltas / time to first
  event`, before and after:

  | | before | after |
  |---|---|---|
  | Codex | 9 / — / 30714 ms | 1692 / 1687 / 63 ms |
  | Antigravity | 6 / — / 6916 ms | 63 / 58 / 38 ms |

  `message_start` is emitted immediately rather than on the first token: it carries no
  content, and holding it back made the route look slower than it was. Reasoning and tool
  calls are still emitted as whole blocks once the turn closes, which is the division the
  Responses route makes and for the same reason — neither upstream streams them in a form
  that can be replayed without a second interpretation of the same events.

  The spend row comes with it. This route never reaches `CustomStreamWrapper`, because it
  emits Anthropic events rather than chat chunks, so it had the accounting hole
  `/v1/responses` had: `_logged_messages` dispatches from the usage on `message_delta`,
  in a `finally`, so a consumer that stops reading early still bills the turn its
  subscription has been charged for. `UpstreamError` is translated here too, which this
  route also lacked — a quota refusal reached the client as 500 rather than 429.

### Changed

- **`plugin.py` split by responsibility.** It had grown to 1807 lines covering six
  unrelated jobs, and the Messages route was about to add a seventh. Only one of those is
  "plugin" in the sense of coupling to LiteLLM; the rest is logic that does not need to sit
  next to a monkey-patch.

  | module | lines | job |
  |---|---|---|
  | `plugin.py` | 1807 → 459 | install/uninstall, `bind_*`, Router wrappers |
  | `routes.py` | 631 | the three `dispatch*` and the turn builders |
  | `turns.py` | 392 | event readers, chunks, `_model_response` |
  | `specs.py` | 299 | process state, credential, per-wire specs |
  | `observability.py` | 254 | logging, cost identity, error mapping |

  No behaviour change: the suite passes untouched except for pointing `plugin._x` at the
  module that now owns it, which is the point. Two seams needed care — `turns.py` writes
  thought signatures through an injected sink rather than importing the state back, which
  would close a cycle, and `_WIRE_MODEL_KEY` moved to `observability.py`, which is what
  reads it.

## [0.1.5] - 2026-09-21

### Added

- **`/v1/responses` now serves streaming for Codex models.** 0.1.3 and 0.1.4 fixed the
  non-streaming path; a streamed request still fell through to LiteLLM's native OpenAI
  client and came back `Incorrect API key provided: None`. Agent clients stream by
  default, so the route stayed unusable for them.

  The event sequence was **captured from this proxy's own native `/v1/responses` path**
  rather than assumed — a model served by vLLM, `stream: true`, recorded off the wire:

  ```
  response.created -> response.in_progress
  -> output_item.added -> content_part.added
  -> output_text.delta* -> output_text.done -> content_part.done
  -> output_item.done
  -> response.completed
  ```

  Reasoning and tool calls are emitted as completed items once the turn closes, because
  they are only known then; text streams as it arrives.

  Two defects found by testing against a real proxy before release, not after:

  - **Events must be LiteLLM's typed models, not dicts.** The proxy serialises a chunk
    with `_serialize_streaming_chunk`, which calls `.model_dump_json()`. A plain dict
    falls through to `str()` and reaches the client as a Python repr with single quotes,
    which no JSON parser accepts.
  - **`ContentPartDoneEvent` requires `logprobs` on the part.** Omitting it raised mid
    stream and truncated the response after the deltas, with no terminal event.

### Fixed

- **Every subscription model showed the generic icon in the UI.** Deployments did not
  declare `custom_llm_provider`, so the UI fell back to inferring the provider from
  `model_name` — and `get_llm_provider` **raises** on the public names this package
  builds. Measured: `BadRequestError` for `mysubs/codex/gpt-5.5`,
  `mysubs/claudecode/claude-opus-5` and `mysubs/antigravity/gemini-3-flash`. With no
  provider resolved, OpenAI and Google rows were indistinguishable in the Logs tab.

  The provider is now declared, using the same family prefix that already goes on the
  wire:

  | public name | wire | provider |
  |---|---|---|
  | `mysubs/codex/gpt-5.5` | `openai/gpt-5.5` | `openai` |
  | `mysubs/claudecode/claude-opus-5` | `anthropic/claude-opus-5` | `anthropic` |
  | `mysubs/antigravity/gemini-3-flash` | `gemini/gemini-3-flash` | `gemini` |

  Tying it to the wire prefix is deliberate: that prefix is the one with a price table
  behind it, so the icon and the cost cannot disagree. A test asserts they stay equal.

### Known issues

- **Antigravity models return `429 RESOURCE_EXHAUSTED`.** Pre-existing, on the chat path,
  and untouched by this release. Measured with the same payload replayed through `curl`,
  so it is not client-specific: deterministic on system-message content, not on size
  (122 KB of filler passes; 1 KB of a real agent prompt fails) and not rate limiting
  (81 characters passes five times in a row, 82 fails three times with pauses between).
  One byte flips it at identical length. The upstream returns a quota error for something
  that is not a quota; this package relays it unchanged.

## [0.1.4] - 2026-09-21

### Fixed

- **`/v1/responses` answered with an empty `output` for Codex models.** 0.1.3 routed the
  request correctly but returned the terminal event's `response` object unchanged, on the
  assumption that it carried the output items. It does not: the items arrive in the
  `response.output_item.done` events during the stream, and `response.completed` closes the
  turn without repeating them.

  The result was a `status: completed` turn with billed output tokens and nothing in it.
  Measured on a live gateway, same prompt, same model:

  | route | answer | `output_tokens` |
  |---|---|---|
  | `/v1/chat/completions` | `4` | 17 |
  | `/v1/responses` (0.1.3) | *(empty)* | 17 |

  Worse than the 401 it replaced: a client cannot tell that from a model that chose to say
  nothing.

  The items are now rebuilt from what the stream reader accumulated — the same source the
  chat path uses, so the two routes cannot disagree — as `reasoning`, `message` and
  `function_call` items in that order, with the composite call id preserved so a follow-up
  turn matches its output to the right call. An upstream that does send `output` keeps it;
  rebuilding is the fallback, not the rule.

  The 0.1.3 test suite missed this because its fixture invented an `output` the real
  endpoint never sends. The fixture now matches the wire, and defaults to omitting it.

## [0.1.3] - 2026-09-21

### Fixed

- **`/v1/responses` returned `Incorrect API key provided: None` for Codex models.** The
  plugin patched `Router.acompletion`, which is the path `/v1/chat/completions` takes. The
  Responses route goes through `Router.aresponses`, which was never intercepted, so the
  request reached LiteLLM's native OpenAI client with no `api_key` — the credential is
  OAuth and lives in the store, not in `config.yaml` — and OpenAI refused it.

  Any client that speaks the Responses API was affected, which includes agent clients that
  route `gpt-*` models there by default. Reproduced network-free against litellm 1.101.0:

  | route | plugin consulted | result |
  |---|---|---|
  | `Router.acompletion` | 1x | served |
  | `Router.aresponses` | **0x** | `AuthenticationError: api_key: None` |

  Two things made this harder to fix than to find. `Router.aresponses` is **not** a class
  method: `Router.__init__` builds it per instance with
  `self.aresponses = self.factory_function(litellm.aresponses, ...)`, capturing the module
  function by value. Patching the class is a no-op, and patching `litellm.aresponses`
  afterwards is too late — the factory already holds the old reference. Measured, both
  orderings:

  | patch timing | effect |
  |---|---|
  | before `Router()` | applies |
  | after `Router()` | **no effect** |

  And after is always: the proxy builds its Router before constructing the `CustomLogger`
  that loads this package. So the bound attribute is replaced on the live instance instead,
  by `bind_responses_route`, at the same moment the UI already waits for `llm_router`.

  Codex is served from its own Responses payload rather than a converted chat completion:
  its endpoint **is** a Responses API, so the terminal event already carries the object the
  route has to return, and rebuilding it would lose `output` item structure, reasoning
  items and call ids. Only `id`, `model` and `usage` are normalised.

  Not served here, deliberately: Anthropic, which LiteLLM's native path already answers
  correctly on this route; Antigravity, which is Gemini-shaped and would need item
  structure invented for it; and streaming, whose Responses SSE protocol is its own event
  sequence rather than the chat chunks this plugin emits. All three fall through to the
  original.

  On the Router the deployment mark decides, and the name heuristic is not consulted:
  `codex.is_codex_model` matches any name containing `gpt-`, so an operator's own `gpt-4o`
  deployment would otherwise have been answered from this subscription. Caught by a test,
  not in production.

  Verified end to end over HTTP against a real proxy with the real route, plus 12 new
  regression tests.

## [0.1.2] - 2026-09-20

### Fixed

- **Streamed calls were logged with zero cost.** `_wrap_stream` handed
  `CustomStreamWrapper` the public model name and `custom_llm_provider="custom_openai"`.
  Neither has a price table, so `response_cost_calculator` returned `0.0` for every
  streamed request, while the non-streaming path — which gets the wire pair from the
  Router — priced the same usage correctly.

  Measured on a live proxy, controlled pair, same prompt, same cache, same key, same
  model, only `stream: true` differing:

  | | prompt | cache_read | spend |
  |---|---|---|---|
  | non-streaming | 40049 | 40035 | `0.0202475` |
  | streaming | 40054 | 40035 | `0` |

  On the installation where this was found, **74 of 89 billable calls (83%)** were
  recorded as free, including 3.8M prompt tokens of `claude-opus-5`. Since agent clients
  stream by default, this was most of the traffic.

  The wire name is read off the deployment in `_wrapped_router_acompletion`, where the
  Router still has it, and travels to the streaming path under a private kwarg popped
  before any delegation upstream.

  Two things this does not fix, both upstream rather than dispatch. Antigravity models
  absent from LiteLLM's price map still cost zero (`gemini-3.x-flash-*` report
  `input=0`/`output=0`), and Anthropic is not covered at all — see below.

### Known issues

- **Claude streaming spend is wrong, and the cause is upstream.** The fix above covers
  Codex and Antigravity, which this plugin serves through its own streaming path.
  Anthropic is served by LiteLLM's native path instead, so the wrapper built here is never
  involved and there is nothing in this package to correct.

  The proxy restamps each outgoing chunk with the public model name. Anthropic carries
  usage on the first chunk (`message_start`) and on `message_delta`; usage-bearing chunks
  are stored as pre-restamp copies while ordinary ones are stored by reference, so what
  reaches `stream_chunk_builder` is `[wire, public, public, wire]` and the assembled model
  is the public name. Measured on 1.101.0, driving a real `CustomStreamWrapper`:

  | | logged model | cost |
  |---|---|---|
  | restamp off | `anthropic/claude-opus-4-20250514` | `0.609735` |
  | restamp on | `mysubs/claudecode/claude-opus-5` | `BadRequestError` |

  The failure mode differs from the one fixed above: the public name is absent from the
  price map entirely, so `completion_cost` raises rather than quietly returning `0.0`.
  Anthropic calls are therefore missing from spend tracking rather than present at zero,
  which is why those rows look different from the Codex rows in `/ui/logs`.

  Tracked upstream as [BerriAI/litellm#42161](https://github.com/BerriAI/litellm/issues/42161),
  with [PR #42176](https://github.com/BerriAI/litellm/pull/42176) open against it. Not
  worked around in-tree: the mutation happens in the proxy after these chunks have left,
  and pricing from a name this plugin never put on the wire would bill against another
  model's rate.

### Documented

- **Known incompatibility with `store_model_in_db: true`.** The proxy schedules an
  `add_deployment` reconcile every 30s whose cleanup step deletes every Router entry that
  is in neither the database nor `config.yaml` — unconditionally, and without logging
  anything. The deployments this plugin injects live in memory, so they are evicted within
  seconds of being applied. Measured on 1.101.0: 37 models at t+5s, 0 at t+15s.

  The README now carries the diagnosis, the workaround (`store_model_in_db: false`, plus
  the `STORE_MODEL_IN_DB` environment variable that overrides the YAML), and the
  three-line upstream change — honouring `model_info.managed_by` in the cleanup loop —
  that would let a database catalog and a plugin coexist. See `docs/DECISIONS.md` (D11)
  for why it is not worked around in-tree.

## [0.1.1] - 2026-09-19

Two installation bugs found by installing from a clean clone into an empty `HOME` —
neither was covered by the test suite, and both now are.

### Fixed

- `mysubs-setup` produced invalid YAML when the configuration already had
  `litellm_settings: {}`. Appending an indented `callbacks:` under an inline empty mapping
  does not parse, so the run refused to write and left a parser error and no installation.
- `mysubs-setup` reported `Already connected. Nothing to do.` on a system with no
  credential at all. The line described the callback being present in `config.yaml`, but
  it reads as a subscription being connected, which sends a fresh install looking for a
  problem that is not there.

### Changed

- The Anthropic requests identify themselves as `litellm-mysubs/…` instead of claiming to
  be `claude-cli`. Measured against the real endpoint, three runs each: the `User-Agent`
  changes no outcome, so the claim bought nothing. The identity block in `system` stays —
  without it the request returns 429 regardless of what the `User-Agent` says.
- `README` now states which modules are a port of
  [oh-my-pi](https://github.com/can1357/oh-my-pi) and which are not, and `LICENSE` carries
  the upstream copyright notice that its MIT terms require.
- `README` opens with what the tool is and where the providers' terms stand, before the
  install instructions.

## [0.1.0] - 2026-09-19

First release.

### Added

- LiteLLM proxy plugin loaded as a single `callbacks` entry in `config.yaml`
  (`litellm_mysubs.proxy_handler_instance`). It does not modify `model_list`,
  `router_settings` or `general_settings`.
- `mysubs-setup` command: locates the LiteLLM configuration used by the environment,
  adds the callback line, and reports the current state with `--status`.
- `mysubs-login <provider> --url <proxy> --code <pairing>` command: runs on the user's
  machine, opens the local callback port and completes the OAuth return without exposing
  the proxy to the browser. Pasting the return URL into the page is supported as a
  fallback.
- MySubs page mounted on the proxy and reachable from the LiteLLM UI under
  **Experimental → MySubs**, gated by LiteLLM administrator authentication.
- OAuth connection flows for three subscription providers: Anthropic (Claude Max),
  OpenAI (ChatGPT Plus / Codex) and Google (Antigravity).
- Model discovery: each connected subscription is probed to determine which models it
  actually serves; the selected ones are injected into the LiteLLM Router as deployments
  prefixed with `mysubs/<subscription>/`.
- Protocol bridges that translate OpenAI-compatible requests into each provider's own
  wire format (Anthropic Messages, OpenAI Responses, Antigravity Cloud Code), including
  streaming, reasoning content, vision input and usage accounting.
- Background token refresh with cross-process `flock` coordination, safe under a
  multi-worker proxy.
- Three credential stores: local file (mode `0600`), the LiteLLM Secret Manager, and
  environment variables.
- Per-subscription usage reporting surfaced on the MySubs page.
- Request throttling per worker, with retry policy derived from provider responses.
- `docs/DECISIONS.md`: ten architecture decisions, each recorded with the measurement
  that supports it and the conditions that would reopen it.
- CI covering Python 3.11-3.13, a LiteLLM version matrix (pinned `1.101.0` and `latest`),
  a contract test against the LiteLLM internal symbols the plugin depends on, and a
  drift check over the source anchors.

[Unreleased]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.19...HEAD
[0.1.19]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.18...v0.1.19
[0.1.18]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.17...v0.1.18
[0.1.17]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.16...v0.1.17
[0.1.16]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.15...v0.1.16
[0.1.15]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.14...v0.1.15
[0.1.14]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.13...v0.1.14
[0.1.13]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.12...v0.1.13
[0.1.12]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.11...v0.1.12
[0.1.11]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.10...v0.1.11
[0.1.10]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.9...v0.1.10
[0.1.9]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/eduardopessin/litellm-mysubs/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/eduardopessin/litellm-mysubs/releases/tag/v0.1.0
