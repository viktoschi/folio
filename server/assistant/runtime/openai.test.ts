import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ChatModelSeed } from './agentLoop.js';
import { createOpenAiChatModel, createOpenAiStreamFilter } from './openai.js';

const SEED: ChatModelSeed = {
  system: { stable: 'system', volatile: '' },
  history: [],
  userMessage: 'Find something.',
  tools: [{ name: 'lookup', description: 'Search', inputSchema: { type: 'object' } }],
};

// Built from code points, so a tag never sits in this file as markup.
const LT = String.fromCharCode(60);
const GT = String.fromCharCode(62);
const tag = (name: string, body: string): string => LT + name + GT + body + LT + '/' + name + GT;

function sse(frames: unknown[]): Response {
  const encoder = new TextEncoder();
  const text = `${frames.map((frame) => `data: ${JSON.stringify(frame)}\n\n`).join('')}data: [DONE]\n\n`;
  return new Response(new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(text));
      controller.close();
    },
  }), { headers: { 'content-type': 'text/event-stream' } });
}

function feed(chunks: string[]): { text: string; reasoning: string } {
  const filter = createOpenAiStreamFilter();
  let text = '';
  let reasoning = '';
  for (const chunk of chunks) {
    const out = filter.push(chunk);
    text += out.text;
    reasoning += out.reasoning;
  }
  return { text: text + filter.flush(), reasoning };
}

describe('createOpenAiStreamFilter', () => {
  const source = `  ${tag('think', 'thinking first')}\n\nAnswer one.${tag('tool_call', 'leaked')} End.`;

  it('gives the same result however the text is split across chunks', () => {
    const whole = feed([source]);
    expect(whole).toEqual({ text: 'Answer one. End.', reasoning: 'thinking first' });
    expect(feed(source.split(''))).toEqual(whole);
    for (let cut = 1; cut < source.length; cut += 1) {
      expect(feed([source.slice(0, cut), source.slice(cut)])).toEqual(whole);
    }
  });
});

describe('createOpenAiChatModel', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it('reads reasoning, text and streamed tool calls from one turn', async () => {
    vi.stubEnv('OPENAI_BASE_URL', 'https://llm.example.test/v1/');
    const fetchMock = vi.fn(async () => sse([
      { choices: [{ delta: { reasoning_content: 'thinking ' } }] },
      { choices: [{ delta: { content: 'Let me ' } }] },
      { choices: [{ delta: { content: 'look.' } }] },
      { choices: [{ delta: { tool_calls: [{ index: 0, id: 'call_1', function: { name: 'lookup', arguments: '{"q":"x"}' } }] } }] },
      { choices: [{ delta: {}, finish_reason: 'tool_calls' }], usage: { prompt_tokens: 11, completion_tokens: 5, prompt_tokens_details: { cached_tokens: 3 } } },
    ]));
    vi.stubGlobal('fetch', fetchMock);

    const kinds: string[] = [];
    const model = createOpenAiChatModel({ apiKey: 'secret-key', modelId: 'local-model', seed: SEED });
    const result = await model.streamTurn({
      toolsEnabled: true,
      signal: new AbortController().signal,
      onDelta: (delta) => kinds.push(delta.type),
    });

    expect(result.stop).toBe('tool_calls');
    expect(result.toolCalls).toEqual([{ id: 'call_1', name: 'lookup', input: { q: 'x' } }]);
    expect(result.usage).toEqual({ inputTokens: 11, outputTokens: 5, cacheReadTokens: 3 });
    expect(kinds).toEqual(['thinking', 'text', 'text', 'tool-args']);

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('https://llm.example.test/v1/chat/completions');
    expect(JSON.parse(String(init.body))).toMatchObject({
      model: 'local-model',
      stream: true,
      stream_options: { include_usage: true },
      tool_choice: 'auto',
    });
  });

  it('retries once without stream_options when the endpoint refuses that field', async () => {
    vi.stubEnv('OPENAI_BASE_URL', 'https://llm.example.test/v1');
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response('{"error":{"message":"unknown field stream_options"}}', { status: 400 }))
      .mockResolvedValueOnce(sse([{ choices: [{ delta: { content: 'Done.' }, finish_reason: 'stop' }] }]));
    vi.stubGlobal('fetch', fetchMock);

    const model = createOpenAiChatModel({ apiKey: 'secret-key', modelId: 'local-model', seed: SEED });
    const result = await model.streamTurn({ toolsEnabled: false, signal: new AbortController().signal, onDelta: () => undefined });

    expect(result).toMatchObject({ stop: 'end', toolCalls: [] });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    const second = fetchMock.mock.calls[1] as unknown as [string, RequestInit];
    expect(JSON.parse(String(second[1].body))).not.toHaveProperty('stream_options');
  });

  it('says which address failed and never repeats the key', async () => {
    vi.stubEnv('OPENAI_BASE_URL', 'https://llm.example.test/v1');
    vi.stubGlobal('fetch', vi.fn(async () => new Response('bad key secret-key', { status: 401 })));

    const model = createOpenAiChatModel({ apiKey: 'secret-key', modelId: 'local-model', seed: SEED });
    const error = await model.streamTurn({ toolsEnabled: false, signal: new AbortController().signal, onDelta: () => undefined }).catch((err: unknown) => err);

    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toContain('rejected the API key');
    expect((error as Error).message).not.toContain('secret-key');
  });
});
