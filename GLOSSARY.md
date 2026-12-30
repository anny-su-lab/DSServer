# DSServer (LLM Bridge)

A personal Python server that sits between the AI app the owner actually uses and the LLM provider, so that all traffic can be observed, filtered, modified, and persisted — primarily so the owner can study how the app constructs its prompts.

## Language

**Bridge**（桥接器）:
The Python HTTP server that sits between the Client and the Upstream, intercepting their traffic to observe, filter, modify, and persist conversations.
_Avoid_: proxy, gateway, middleware；代理、网关、中间件

**Bridge Instance**（Bridge 实例）:
One running Bridge with its own config, port, and Facts Store. The Gemini instance and the DeepSeek instance are separate Bridges, not two modes of one server.
_Avoid_: deployment, profile, server；部署、配置档、服务器

**Client**（客户端）:
Any OpenAI-compatible application the owner chooses to point at the Bridge. The Bridge is not built for one specific app; each Client is simply an OpenAI-format caller whose base URL has been redirected.
_Avoid_: app, frontend, UI；应用、前端、界面

**Upstream**（上游）:
The LLM provider API that ultimately serves model responses. Either DeepSeek or Gemini, each reached through its OpenAI-compatible endpoint by a separate Bridge instance.
_Avoid_: backend, AI server, model server；后端、模型服务

**Exchange**（交换）:
A single request sent by a Client and the Upstream response it produced. It is the unit the Bridge persists.
_Avoid_: transaction, call, round-trip；交易、调用、往返

**Injected Prompt**（注入提示词）:
The content the Client adds to a request before sending it (system messages, persona, retrieved context), as opposed to what the human types. The owner wants to read these to learn prompt engineering.
_Avoid_: system prompt, hidden prompt, boilerplate；系统提示词、隐藏提示词、模板

**Image Part**（图片 part）:
A content part carrying image bytes in a data URL. The Bridge treats it as opaque payload: it neither decodes nor rewrites it, leaving interpretation to the Upstream.
_Avoid_: attachment, vision input；附件、视觉输入

**Native Multimodal**（原生多模态）:
An Upstream model's ability to interpret an Image Part in the same request as text. A model property, not a Bridge feature: the Bridge's OpenAI-compatible forwarding already exposes it.
_Avoid_: multimodal bridge, image support；多模态桥接、图片支持

**Record**（记录）:
One line in the exchange log (`exchanges.jsonl`). A Record is one of several kinds; a chat Exchange is one kind, and a Conversation rename and a Conversation Folder op are others.
_Avoid_: entry, event, row；条目、事件

**Failure Record**（失败记录）:
A Record kind holding an Upstream error or a locally rejected request, with the raw response body and its source. It is never rendered into a Conversation.
_Avoid_: error log, exception record；错误日志

**Facts Store**（事实源 / 日志）:
The append-only `exchanges.jsonl`. It is the single source of truth: every rendered artifact is reconstructed from it and can be discarded and rebuilt. Nothing else may hold authoritative state.
_Avoid_: database, state file, source；数据库、状态文件

**Conversation**（会话）:
A chronological thread of Exchanges sharing one origin (system + first user message), together with the branching that grows from them. Derived from the Facts Store; never the source of truth.
_Avoid_: chat, thread, session；聊天、线程、会话记录

**Conversation Name**（会话名称）:
The human-readable label identifying a Conversation, shown as the filename of its rendered Markdown. Owned by the human and stored as a Record in the Facts Store — not inferred from message content once set.
_Avoid_: title, filename, slug；标题、文件名

**Conversation Title**（会话标题）:
The name a Conversation shows while it has no Conversation Name: a computed default, not human-owned. A regular Conversation takes it from the first user message; a Save-only Exchange takes it from the last user message, truncated to 60 characters on a word boundary. It is re-derived when a later Save extends the same Conversation, and a Conversation Name always overrides it.
_Avoid_: name, heading；名称、标题字段

**Conversation Identity**（会话标识）:
The pair of a Conversation's **key** and its **branch**, which together address exactly one Conversation. Used when a Conversation must be referenced unambiguously, such as when selecting Conversations to build or rename.
_Avoid_: id, address, ref；编号、地址

**Conversation Folder**（会话文件夹）:
A nested, human-made grouping used to organise Conversations in the GUI. Owned by the human and stored as a Record in the Facts Store — not derived from filenames. A Conversation sits in at most one folder; one with none is Unfiled.
_Avoid_: tag, category, directory；标签、分类、目录

**Render Mode**（渲染模式）:
A per-Conversation-Folder setting controlling how fenced code blocks are shown in the Rendered View: `normal` renders them as code; `plain_code` ignores the ` ``` ` fences and renders the fenced content as ordinary Markdown. Inherited by child folders from their nearest ancestor; Unfiled is always `normal`.
_Avoid_: theme, view, format；主题、视图、格式

**Work Copy**（工作副本）:
An editable, disposable copy of one or more Conversations made for refinement before being packaged into an EPUB. Edits to a Work Copy never change the original Conversations or the Facts Store.
_Avoid_: draft, edit, snippet；草稿、编辑、片段

**Rendered View**（派生视图）:
Any `.md` file produced from the Facts Store — the per-Conversation files and the index. Disposable and rebuildable; their identity is the Conversation they render, not their filename.
_Avoid_: output, export, artifact；输出、导出、产物

**EPUB Pipeline**（EPUB 管线）:
The facility that turns reading material into ebooks tailored for the owner's e-reader — either by converting an existing EPUB, or by packaging selected Conversations into a new one.
_Avoid_: converter, exporter, builder；转换器、导出器

**Production Port / Test Port**（生产端口 / 测试端口）:
The two ports the Bridge can serve on. Production is the port the everyday Client points at; Test is a separate port for experiments, so a trial Client never disturbs real traffic. The Bridge listens on exactly one of them per run.
_Avoid_: main port, dev port；主端口、开发端口

**Save-only Request**（仅记录请求）:
A request that the Bridge records as an Exchange but does not forward to the Upstream, answering with the marker text "saved" (plus an estimated token count) in the Assistant position. Used to persist a Conversation on demand.
_Avoid_: import, offline save；导入、离线保存

**Smart Zone**（智能区 / 有效上下文）:
The span of context within which the model still reasons sharply, expressed as a token budget. The Bridge surfaces each Conversation's latest-turn context size against it so the owner can gauge how close a thread is to degrading.
_Avoid_: context window, max tokens；上下文窗口、最大 token

**Token Estimate**（token 估算）:
A locally computed token count for message text, tool definitions, and an approximate allowance for Image Parts, produced with the DeepSeek tokenizer. It is approximate; the **Usage** reported by the Upstream is authoritative.
_Avoid_: token count, usage；token 数、用量

**Usage**（用量）:
The token counts reported by the Upstream in a response. The authoritative measurement, distinct from a Token Estimate.
_Avoid_: token estimate, count；估算、token 数

**Thought Signature**（思考签名）:
An opaque token emitted by the Upstream alongside a thought or tool call, which the Client must echo back unchanged in later turns for multi-turn tool calling. A signature is compatible only with the **family and tier** of the model that produced it; a Flash-Lite model cannot read a Flash model's signature, and an older family cannot read a newer one's. An incompatible signature does **not** fail the request — the Upstream silently drops that thought from context while keeping visible text and tool calls. Omitting a signature that the current turn requires (Gemini 3+) does fail, with a 400.
_Avoid_: reasoning content, thought token；推理内容

**Model Pool**（模型组）:
A named, configurable set of real models within one family and tier, addressed by a single virtual model name. The Client selects either a real model — forwarded transparently, giving a strictly sticky Conversation — or a Pool, in which case the Bridge picks and may **drift** between pool members as quotas shift. Membership is constrained to one family and tier so that drifting never crosses a thought-signature compatibility boundary. Addressed as `pool:<name>` (rebalance every Request) or `sticky-pool:<name>` (keep the last successful member per Conversation, ADR 0013).
_Avoid_: model group, virtual model, fallback chain；模型组、虚拟模型

**Sticky Pool**（粘性模型组）:
The `sticky-pool:<name>` form of a Model Pool. The first turn balances normally; later turns of the same Conversation prefer the member that last answered it successfully, even when a sibling has lower RPD. The binding is derived from the Facts Store rather than held in a new state file, so it survives a restart. It is a priority, not a lock: a cooling member (ADR 0011) or one behind a local Rate Limit still yields to a sibling, and the binding follows that sibling after it answers.
_Avoid_: sticky session, affinity, pin；粘性会话、亲和

**Quota**（上游配额）:
The Upstream's allowance for a single model, expressed as RPM, TPM, and RPD. Quotas are counted **per model**, independently — different models under the same account do not share one pool. RPD resets at **16:00 Beijing time** (midnight Pacific Time); the Bridge's local RPD day uses the same 16:00–15:59:59 CST boundary. Google charges RPD for a Request that reaches it **even when the answer is a 429/5xx**; the Bridge's local estimate therefore counts both completed chats and upstream refusals, but not local admission walls, transport failures where no HTTP response landed, or 400/401/403 client errors (ADR 0011). Enforced by the Upstream; the Bridge can only observe it indirectly, through refusals and reported Usage. Distinct from a Rate Limit, which is the Bridge's own local and self-imposed check.
_Avoid_: rate limit, budget, 限流

**Rate Limit**（限流）:
The Bridge's pre-forward admission check on a Request, based on what it has admitted in the current window. Distinct from quotas enforced by the Upstream. A refusal reports `retry-after` as the wait until the window can admit this request again, not merely until its oldest event expires.
_Avoid_: throttle, budget, 步数

**Cooldown**（冷却）:
A short, in-memory window during which a Pool member is ranked last for routing because the Upstream just refused it with a 429 or 5xx. A preference, not a wall: if every member is cooling the Pool still attempts one. Distinct from a Rate Limit, which is the Bridge's own admission check, and from a Quota, which is what the Upstream enforces; a Cooldown is the Bridge's opinion about a model's health. In memory only — the refusals that caused it are already Records.
_Avoid_: backoff, circuit breaker, ban；退避、熔断、封禁

**Request Rate**（请求速率）:
The number of Requests the Bridge has admitted within the current window, measured before forwarding rather than reported by the Upstream.
_Avoid_: step, turn, RPM

**Input Token Rate**（输入 token 速率）:
The Bridge's local estimate of input tokens admitted within the current window, computed before forwarding. Distinct from Usage, which the Upstream reports after the fact.
_Avoid_: prompt tokens, TPM
