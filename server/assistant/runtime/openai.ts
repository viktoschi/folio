/**
 * Any endpoint that speaks the OpenAI `chat/completions` shape: a self-hosted
 * vLLM or SGLang, an internal model gateway, or api.openai.com itself. The
 * address is an operator setting (OPENAI_BASE_URL) and never part of a stored
 * credential, so a key cannot point a run at a host the operator did not
 * choose.
 *
 * What this client has to absorb, because such servers differ:
 *   * reasoning arrives as `reasoning_content` (vLLM and the models it serves)
 *     or as `think` tags inside the text, which must be hidden even when a tag
 *     is split across two chunks;
 *   * `stream_options.include_usage` is not accepted everywhere, so a 400 that
 *     names it is retried once without it;
 *   * there is no vendor error envelope: an error is an HTTP status or an
 *     `error` object, nothing else.
 */
import type { ChatDelta, ChatModel, ChatModelSeed, ChatToolCall, ChatToolResult, ChatTurnRequest, ChatTurnResult, ChatUsage } from './agentLoop.js';
import type { ProviderKeyVerdict } from './common.js';
import { providerModels } from '../models.js';

const DEFAULT_BASE_URL = 'https://api.openai.com/v1';
const VERIFY_TIMEOUT_MS = 20_000;
const MAX_ERROR_DETAIL_CHARS = 300;

/** The endpoint this server talks to. Read at call time, so a test can point it elsewhere. */
export function openAiBaseUrl(): string {
  return (process.env.OPENAI_BASE_URL?.trim() || DEFAULT_BASE_URL).replace(/\/+$/, '');
}

/** The first id of OPENAI_MODELS: what `auto` uses and what a key check pings. */
export function defaultOpenAiModel(): string | null {
  return providerModels('openai')[0]?.id ?? null;
}

const LT = String.fromCharCode(60);
const GT = String.fromCharCode(62);
const tag = (name: string): string => LT + name + GT;
const HIDDEN_TAGS = [
  { open: tag('think'), close: tag('/think'), reasoning: true },
  { open: tag('tool_call'), close: tag('/tool_call'), reasoning: false },
] as const;

function partialSuffix(text: string, tag: string): number {
  for (let length = Math.min(tag.length - 1, text.length); length > 0; length -= 1) {
    if (text.endsWith(tag.slice(0, length))) return length;
  }
  return 0;
}

export interface OpenAiStreamFilter {
  /** Feed the next text chunk; returns the visible text and the reasoning found in it. */
  push: (chunk: string) => { text: string; reasoning: string };
  /** Text held back while waiting to see whether it starts a tag. An unclosed hidden block is dropped. */
  flush: () => string;
}

/** Removes hidden blocks from a text stream even when a tag is split across chunks; leading whitespace of the answer is dropped too. */
export function createOpenAiStreamFilter(): OpenAiStreamFilter {
  let inside: (typeof HIDDEN_TAGS)[number] | null = null;
  let pending = '';
  let emitted = false;
  const leadingTrim = (text: string): string => {
    if (emitted) return text;
    const trimmed = text.replace(/^\s+/, '');
    if (trimmed) emitted = true;
    return trimmed;
  };
  return {
    push(chunk) {
      pending += chunk;
      let text = '';
      let reasoning = '';
      while (pending) {
        if (inside) {
          const end = pending.indexOf(inside.close);
          if (end >= 0) {
            if (inside.reasoning) reasoning += pending.slice(0, end);
            pending = pending.slice(end + inside.close.length);
            inside = null;
            continue;
          }
          const hold = partialSuffix(pending, inside.close);
          if (inside.reasoning) reasoning += pending.slice(0, pending.length - hold);
          pending = pending.slice(pending.length - hold);
          break;
        }
        let next: { index: number; tag: (typeof HIDDEN_TAGS)[number] } | null = null;
        for (const tag of HIDDEN_TAGS) {
          const index = pending.indexOf(tag.open);
          if (index >= 0 && (!next || index < next.index)) next = { index, tag };
        }
        if (next) {
          text += pending.slice(0, next.index);
          pending = pending.slice(next.index + next.tag.open.length);
          inside = next.tag;
          continue;
        }
        const hold = Math.max(...HIDDEN_TAGS.map((tag) => partialSuffix(pending, tag.open)));
        text += pending.slice(0, pending.length - hold);
        pending = pending.slice(pending.length - hold);
        break;
      }
      return { text: leadingTrim(text), reasoning };
    },
    flush() {
      const rest = inside ? '' : pending;
      pending = '';
      return leadingTrim(rest);
    },
  };
}

interface OpenAiToolCallDelta {
  index?: number;
  id?: string;
  function?: { name?: string; arguments?: string };
}

interface OpenAiPayload {
  choices?: Array<{
    delta?: { content?: string | null; reasoning_content?: string | null; tool_calls?: OpenAiToolCallDelta[] };
    message?: { content?: string | null };
    finish_reason?: string | null;
  }>;
  usage?: { prompt_tokens?: number; completion_tokens?: number; prompt_tokens_details?: { cached_tokens?: number } };
  error?: { message?: string; type?: string; code?: string | number | null };
}

function redact(text: string, apiKey: string): string {
  return (apiKey ? text.split(apiKey).join('[redacted]') : text).slice(0, MAX_ERROR_DETAIL_CHARS);
}

/** The endpoint's own error text is missing the one thing that matters: it is not the status. */
function statusError(status: number, detail: string, apiKey: string): Error {
  if (status === 401 || status === 403) return new Error(`The OpenAI-compatible endpoint rejected the API key (HTTP ${status})`);
  if (status === 404) return new Error('The OpenAI-compatible endpoint answered 404: check OPENAI_BASE_URL, it must point at the /v1 root');
  if (status === 429) return new Error('The OpenAI-compatible endpoint is rate limiting (HTTP 429)');
  if (status >= 500) return new Error(`The OpenAI-compatible endpoint is unavailable (HTTP ${status})`);
  return new Error(`The OpenAI-compatible endpoint returned HTTP ${status}${detail ? `: ${redact(detail, apiKey)}` : ''}`);
}

function assertNoPayloadError(payload: OpenAiPayload, apiKey: string): void {
  if (payload.error?.message) throw new Error(`The OpenAI-compatible endpoint reported an error: ${redact(payload.error.message, apiKey)}`);
}

/** One SSE line: the parsed frame, 'done' for [DONE], or null for anything else (comments, blank lines, a malformed frame). */
function parseSseLine(rawLine: string): OpenAiPayload | 'done' | null {
  const line = rawLine.replace(/\r$/, '');
  if (!line.startsWith('data:')) return null;
  const data = line.slice('data:'.length).trim();
  if (data === '[DONE]') return 'done';
  if (!data) return null;
  try {
    return JSON.parse(data) as OpenAiPayload;
  } catch {
    return null; // a malformed frame is skipped, the stream goes on
  }
}

async function* readSsePayloads(body: ReadableStream<Uint8Array>): AsyncGenerator<OpenAiPayload> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        // The last frame may come without a trailing newline.
        buffer += decoder.decode();
        const last = parseSseLine(buffer);
        if (last && last !== 'done') yield last;
        return;
      }
      buffer += decoder.decode(value, { stream: true });
      let newline = buffer.indexOf('\n');
      while (newline >= 0) {
        const line = buffer.slice(0, newline);
        buffer = buffer.slice(newline + 1);
        newline = buffer.indexOf('\n');
        const parsed = parseSseLine(line);
        if (parsed === 'done') return;
        if (parsed) yield parsed;
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
}

interface OpenAiMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  tool_call_id?: string;
  tool_calls?: Array<{ id: string; type: 'function'; function: { name: string; arguments: string } }>;
}

interface AccumulatedToolCall {
  id: string;
  name: string;
  args: string;
}

/** The last non-empty line of the reasoning, for a model that stopped with its answer inside it. */
function answerFromReasoning(reasoning: string): string {
  return reasoning.split('\n').map((line) => line.trim()).filter(Boolean).at(-1) ?? '';
}

export function createOpenAiChatModel(options: { apiKey: string; modelId: string; seed: ChatModelSeed }): ChatModel {
  const { apiKey, modelId: model, seed } = options;
  const baseUrl = openAiBaseUrl();
  const tools = seed.tools.map((tool) => ({
    type: 'function' as const,
    function: { name: tool.name, description: tool.description, parameters: tool.inputSchema },
  }));
  const messages: OpenAiMessage[] = [
    { role: 'system', content: [seed.system.stable, seed.system.volatile].filter(Boolean).join('\n\n') },
    ...seed.history.map((row) => ({ role: row.role, content: row.content })),
    { role: 'user', content: seed.userMessage },
  ];

  const body = (withStreamOptions: boolean, toolsEnabled: boolean): string => JSON.stringify({
    model,
    messages,
    stream: true,
    ...(withStreamOptions ? { stream_options: { include_usage: true } } : {}),
    ...(toolsEnabled && tools.length > 0 ? { tools, tool_choice: 'auto' } : {}),
  });
  const post = (payload: string, signal: AbortSignal): Promise<Response> => fetch(`${baseUrl}/chat/completions`, {
    method: 'POST',
    headers: { authorization: `Bearer ${apiKey}`, 'content-type': 'application/json' },
    body: payload,
    signal,
  });

  const streamTurn = async ({ toolsEnabled, signal, onDelta }: ChatTurnRequest): Promise<ChatTurnResult> => {
    let response = await post(body(true, toolsEnabled), signal);
    let detail = response.ok ? '' : await response.text().catch(() => '');
    // A strict server treats `stream_options` as an unknown field. One retry without it is enough.
    if (!response.ok && response.status === 400 && /stream_options|unknown field|extra field/i.test(detail)) {
      response = await post(body(false, toolsEnabled), signal);
      detail = response.ok ? '' : await response.text().catch(() => '');
    }
    if (!response.ok) throw statusError(response.status, detail, apiKey);
    if (!response.body) throw new Error('The OpenAI-compatible endpoint returned an empty body');

    const filter = createOpenAiStreamFilter();
    let visible = '';
    let reasoning = '';
    let finishReason: string | null = null;
    let usage: ChatUsage | undefined;
    const calls = new Map<number, AccumulatedToolCall>();
    const showText = (text: string): void => {
      if (!text) return;
      visible += text;
      onDelta({ type: 'text', text });
    };
    const showReasoning = (text: string): void => {
      if (!text) return;
      reasoning += text;
      onDelta({ type: 'thinking', text });
    };
    const emitToolArgs = (call: AccumulatedToolCall): ChatDelta => ({ type: 'tool-args', callId: call.id || null, name: call.name, args: call.args });

    for await (const payload of readSsePayloads(response.body)) {
      assertNoPayloadError(payload, apiKey);
      if (payload.usage) {
        usage = {
          inputTokens: payload.usage.prompt_tokens ?? 0,
          outputTokens: payload.usage.completion_tokens ?? 0,
          cacheReadTokens: payload.usage.prompt_tokens_details?.cached_tokens ?? 0,
        };
      }
      const choice = payload.choices?.[0];
      if (!choice) continue;
      const delta = choice.delta;
      if (delta?.reasoning_content) showReasoning(delta.reasoning_content);
      if (delta?.content) {
        const split = filter.push(delta.content);
        showReasoning(split.reasoning);
        showText(split.text);
      }
      for (const fragment of delta?.tool_calls ?? []) {
        const index = fragment.index ?? calls.size;
        const call = calls.get(index) ?? { id: '', name: '', args: '' };
        if (fragment.id) call.id = fragment.id;
        if (fragment.function?.name) call.name = fragment.function.name;
        if (fragment.function?.arguments) call.args += fragment.function.arguments;
        calls.set(index, call);
        if (call.name) onDelta(emitToolArgs(call));
      }
      if (choice.finish_reason) finishReason = choice.finish_reason;
    }
    showText(filter.flush());

    // A stream that just stops (a dropped connection) is not a finished answer.
    if (!finishReason) throw new Error('The OpenAI-compatible endpoint ended the response before it was complete');
    if (finishReason === 'length') return { stop: 'max_tokens', toolCalls: [], usage };
    if (finishReason === 'content_filter') return { stop: 'refusal', toolCalls: [], usage };

    const ordered = [...calls.entries()].sort(([left], [right]) => left - right).map(([, call]) => call).filter((call) => call.name);
    if (ordered.length === 0) {
      if (!visible) showText(answerFromReasoning(reasoning));
      return { stop: 'end', toolCalls: [], usage };
    }

    const toolCalls: ChatToolCall[] = ordered.map((call, index) => {
      const id = call.id || `call_${index}`;
      call.id = id;
      if (!call.args.trim()) return { id, name: call.name, input: {} };
      try {
        return { id, name: call.name, input: JSON.parse(call.args) as unknown };
      } catch {
        return { id, name: call.name, input: {}, invalid: JSON.stringify({ INVALID_JSON: call.args.slice(0, 2_000) }) };
      }
    });
    messages.push({
      role: 'assistant',
      content: visible,
      tool_calls: ordered.map((call, index) => ({
        id: call.id,
        type: 'function',
        // Arguments that could not be parsed go back as an empty object: the error result says what was wrong.
        function: { name: call.name, arguments: toolCalls[index]?.invalid ? '{}' : call.args || '{}' },
      })),
    });
    return { stop: 'tool_calls', toolCalls, usage };
  };

  return {
    streamTurn,
    addToolResults(results: ChatToolResult[], notice?: string) {
      for (const result of results) messages.push({ role: 'tool', tool_call_id: result.callId, content: result.content });
      if (notice) messages.push({ role: 'user', content: notice });
    },
  };
}

/**
 * The check before a key is stored. `GET /models` is the cheapest proof that
 * the key reaches this endpoint and needs no model id; a server without that
 * route falls back to a one-token completion, which needs one.
 */
export async function verifyOpenAiKey(apiKey: string): Promise<ProviderKeyVerdict> {
  const baseUrl = openAiBaseUrl();
  try {
    const list = await fetch(`${baseUrl}/models`, {
      headers: { authorization: `Bearer ${apiKey}` },
      signal: AbortSignal.timeout(VERIFY_TIMEOUT_MS),
    });
    if (list.status === 401 || list.status === 403) return 'rejected';
    if (list.ok || list.status === 429) return 'ok';

    const model = defaultOpenAiModel();
    if (!model) return 'unavailable';
    const response = await fetch(`${baseUrl}/chat/completions`, {
      method: 'POST',
      headers: { authorization: `Bearer ${apiKey}`, 'content-type': 'application/json' },
      body: JSON.stringify({ model, messages: [{ role: 'user', content: 'ping' }], max_tokens: 1, stream: false }),
      signal: AbortSignal.timeout(VERIFY_TIMEOUT_MS),
    });
    if (response.status === 401 || response.status === 403) return 'rejected';
    if (response.status === 429) return 'ok';
    if (!response.ok) return 'unavailable';
    const payload = (await response.json().catch(() => ({}))) as OpenAiPayload;
    return payload.error?.message ? 'unavailable' : 'ok';
  } catch {
    return 'unavailable';
  }
}
