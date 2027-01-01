import { describe, expect, it, vi } from 'vitest';
import { embed, generateText } from 'ai';
import {
  createLiteLLM,
  DEFAULT_LITELLM_BASE_URL,
  litellm,
  normalizeBaseURL,
} from '../src/index';

function mockChatResponse(text: string) {
  return new Response(
    JSON.stringify({
      id: 'chatcmpl-test',
      object: 'chat.completion',
      created: 1700000000,
      model: 'openai/gpt-4o-mini',
      choices: [
        {
          index: 0,
          message: { role: 'assistant', content: text },
          finish_reason: 'stop',
        },
      ],
      usage: {
        prompt_tokens: 10,
        completion_tokens: 5,
        total_tokens: 15,
      },
    }),
    {
      status: 200,
      headers: { 'content-type': 'application/json' },
    },
  );
}

describe('normalizeBaseURL', () => {
  it('defaults to local loopback proxy URL when unset', () => {
    const prev = process.env.LITELLM_BASE_URL;
    delete process.env.LITELLM_BASE_URL;
    try {
      expect(normalizeBaseURL()).toBe(DEFAULT_LITELLM_BASE_URL);
    } finally {
      if (prev !== undefined) process.env.LITELLM_BASE_URL = prev;
    }
  });

  it('strips trailing slashes from explicit and env baseURL', () => {
    expect(normalizeBaseURL('https://gateway.example.com/v1///')).toBe(
      'https://gateway.example.com/v1',
    );
  });
});

describe('createLiteLLM', () => {
  it('sends bearer key, x-litellm-tags header, and merged gateway defaults on chat requests', async () => {
    let capturedUrl = '';
    let capturedHeaders: Record<string, string> = {};
    let capturedBody: Record<string, unknown> = {};

    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      capturedUrl = String(input);
      const headers = new Headers(init?.headers);
      headers.forEach((value, key) => {
        capturedHeaders[key.toLowerCase()] = value;
      });
      capturedBody = JSON.parse(String(init?.body ?? '{}'));
      return mockChatResponse('hello from litellm');
    });

    const provider = createLiteLLM({
      baseURL: 'https://gateway.example.com/v1/',
      apiKey: 'sk-virtual-key',
      tags: ['team:frontend', 'env:prod'],
      traceId: 'trace-123',
      metadata: { session_id: 'sess-1' },
      guardrails: ['pii-masking'],
      caching: true,
      user: 'user-42',
      fetch: mockFetch as unknown as typeof fetch,
    });

    const result = await generateText({
      model: provider.chatModel('openai/gpt-4o-mini'),
      prompt: 'Say hi',
    });

    expect(result.text).toBe('hello from litellm');
    expect(capturedUrl).toBe('https://gateway.example.com/v1/chat/completions');
    expect(capturedHeaders.authorization).toBe('Bearer sk-virtual-key');
    expect(capturedHeaders['x-litellm-tags']).toBe('team:frontend,env:prod');
    expect(capturedBody.metadata).toEqual({
      trace_id: 'trace-123',
      session_id: 'sess-1',
    });
    expect(capturedBody.guardrails).toEqual(['pii-masking']);
    expect(capturedBody.caching).toBe(true);
    expect(capturedBody.user).toBe('user-42');
  });

  it('respects explicit x-litellm-tags header override and custom transformRequestBody', async () => {
    let capturedHeaders: Record<string, string> = {};
    let capturedBody: Record<string, unknown> = {};

    const mockFetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers);
      headers.forEach((value, key) => {
        capturedHeaders[key.toLowerCase()] = value;
      });
      capturedBody = JSON.parse(String(init?.body ?? '{}'));
      return mockChatResponse('ok');
    });

    const provider = createLiteLLM({
      baseURL: 'http://127.0.0.1:4000/v1',
      apiKey: 'sk-test',
      tags: ['default-tag'],
      headers: { 'X-LiteLLM-Tags': 'override-tag' },
      caching: false,
      transformRequestBody: (body) => ({ ...body, custom_flag: true }),
      fetch: mockFetch as unknown as typeof fetch,
    });

    await generateText({
      model: provider('anthropic/claude-sonnet-4-5'),
      prompt: 'Ping',
    });

    expect(capturedHeaders['x-litellm-tags']).toBe('override-tag');
    expect(capturedBody.caching).toBe(false);
    expect(capturedBody.custom_flag).toBe(true);
  });

  it('lists models from GET /models with bearer authorization', async () => {
    let capturedUrl = '';
    let capturedAuth = '';

    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      capturedUrl = String(input);
      capturedAuth = new Headers(init?.headers).get('authorization') ?? '';
      return new Response(
        JSON.stringify({
          data: [
            { id: 'openai/gpt-4o-mini', object: 'model' },
            { id: 'anthropic/claude-sonnet-4-5', object: 'model' },
          ],
        }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      );
    });

    const provider = createLiteLLM({
      baseURL: 'http://127.0.0.1:4000/v1',
      apiKey: async () => 'sk-dynamic',
      fetch: mockFetch as unknown as typeof fetch,
    });

    const models = await provider.listModels();
    expect(capturedUrl).toBe('http://127.0.0.1:4000/v1/models');
    expect(capturedAuth).toBe('Bearer sk-dynamic');
    expect(models.map((m) => m.id)).toEqual([
      'openai/gpt-4o-mini',
      'anthropic/claude-sonnet-4-5',
    ]);
  });

  it('reads LITELLM_BASE_URL lazily on the default litellm export', () => {
    const prev = process.env.LITELLM_BASE_URL;
    process.env.LITELLM_BASE_URL = 'https://lazy.example.com/v1/';
    try {
      expect(litellm.baseURL).toBe('https://lazy.example.com/v1');
    } finally {
      if (prev === undefined) delete process.env.LITELLM_BASE_URL;
      else process.env.LITELLM_BASE_URL = prev;
    }
  });
});

describe('gateway defaults on non-chat requests', () => {
  function mockEmbeddingResponse() {
    return new Response(
      JSON.stringify({
        object: 'list',
        data: [{ object: 'embedding', index: 0, embedding: [0.1, 0.2] }],
        model: 'openai/text-embedding-3-small',
        usage: { prompt_tokens: 4, total_tokens: 4 },
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    );
  }

  function captureFetch(response: () => Response) {
    const captured: { url: string; body: Record<string, unknown> } = {
      url: '',
      body: {},
    };
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      captured.url = String(input);
      captured.body = JSON.parse(String(init?.body ?? '{}'));
      return response();
    });
    return { captured, mockFetch };
  }

  it('sends metadata, user and caching defaults on embedding requests', async () => {
    const { captured, mockFetch } = captureFetch(mockEmbeddingResponse);

    const provider = createLiteLLM({
      baseURL: 'http://127.0.0.1:4000/v1',
      apiKey: 'sk-test',
      traceId: 'trace-123',
      metadata: { session_id: 'sess-1' },
      caching: true,
      user: 'user-42',
      fetch: mockFetch as unknown as typeof fetch,
    });

    await embed({
      model: provider.embeddingModel('openai/text-embedding-3-small'),
      value: 'hello',
    });

    expect(captured.url).toBe('http://127.0.0.1:4000/v1/embeddings');
    expect(captured.body.metadata).toEqual({ trace_id: 'trace-123', session_id: 'sess-1' });
    expect(captured.body.user).toBe('user-42');
    expect(captured.body.caching).toBe(true);
    expect(captured.body.input).toEqual(['hello']);
  });

  it('lets a per-request embedding user override the provider default', async () => {
    const { captured, mockFetch } = captureFetch(mockEmbeddingResponse);

    const provider = createLiteLLM({
      baseURL: 'http://127.0.0.1:4000/v1',
      apiKey: 'sk-test',
      user: 'user-42',
      fetch: mockFetch as unknown as typeof fetch,
    });

    await embed({
      model: provider.embeddingModel('openai/text-embedding-3-small'),
      value: 'hello',
      providerOptions: { litellm: { user: 'request-user' } },
    });

    expect(captured.body.user).toBe('request-user');
  });

  it('leaves embedding bodies untouched when no gateway defaults are configured', async () => {
    const { captured, mockFetch } = captureFetch(mockEmbeddingResponse);

    const provider = createLiteLLM({
      baseURL: 'http://127.0.0.1:4000/v1',
      apiKey: 'sk-test',
      fetch: mockFetch as unknown as typeof fetch,
    });

    await embed({
      model: provider.embeddingModel('openai/text-embedding-3-small'),
      value: 'hello',
    });

    expect(Object.keys(captured.body).sort()).toEqual(['encoding_format', 'input', 'model']);
  });

  it('sends metadata and user defaults on image generation requests', async () => {
    const { captured, mockFetch } = captureFetch(
      () =>
        new Response(JSON.stringify({ created: 1700000000, data: [{ b64_json: 'aGVsbG8=' }] }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
    );

    const provider = createLiteLLM({
      baseURL: 'http://127.0.0.1:4000/v1',
      apiKey: 'sk-test',
      metadata: { session_id: 'sess-1' },
      user: 'user-42',
      fetch: mockFetch as unknown as typeof fetch,
    });

    await provider.imageModel('openai/dall-e-3').doGenerate({
      prompt: 'a cat',
      n: 1,
      size: undefined,
      aspectRatio: undefined,
      seed: undefined,
      files: undefined,
      mask: undefined,
      headers: undefined,
      abortSignal: undefined,
      providerOptions: {},
    });

    expect(captured.url).toBe('http://127.0.0.1:4000/v1/images/generations');
    expect(captured.body.metadata).toEqual({ session_id: 'sess-1' });
    expect(captured.body.user).toBe('user-42');
  });

  it('does not re-merge gateway defaults into chat completion requests', async () => {
    const { captured, mockFetch } = captureFetch(() => mockChatResponse('ok'));

    const provider = createLiteLLM({
      baseURL: 'http://127.0.0.1:4000/v1',
      apiKey: 'sk-test',
      metadata: { session_id: 'sess-1' },
      user: 'user-42',
      transformRequestBody: (body) => {
        const next = { ...body };
        delete next.user;
        return next;
      },
      fetch: mockFetch as unknown as typeof fetch,
    });

    await generateText({
      model: provider('openai/gpt-4o-mini'),
      prompt: 'Ping',
    });

    expect(captured.body.user).toBeUndefined();
    expect(captured.body.metadata).toEqual({ session_id: 'sess-1' });
  });
});
