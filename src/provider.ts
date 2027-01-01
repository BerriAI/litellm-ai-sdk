import {
  createOpenAICompatible,
  type OpenAICompatibleProviderSettings,
} from '@ai-sdk/openai-compatible';
import type { FetchFunction, Resolvable } from '@ai-sdk/provider-utils';
import type {
  LiteLLMListModelsOptions,
  LiteLLMModelInfo,
  LiteLLMProvider,
  LiteLLMProviderSettings,
} from './types';

export const DEFAULT_LITELLM_BASE_URL = 'http://127.0.0.1:4000/v1';

function readEnv(key: string): string | undefined {
  if (typeof process === 'undefined' || !process.env) {
    return undefined;
  }
  const value = process.env[key]?.trim();
  return value ? value : undefined;
}

export function normalizeBaseURL(raw?: string): string {
  const candidate = raw?.trim() || readEnv('LITELLM_BASE_URL') || DEFAULT_LITELLM_BASE_URL;
  return candidate.replace(/\/+$/, '');
}

async function resolveApiKey(apiKey?: Resolvable<string>): Promise<string | undefined> {
  if (typeof apiKey === 'function') {
    const resolved = await apiKey();
    return resolved?.trim() || undefined;
  }
  if (apiKey !== undefined) {
    const resolved = await apiKey;
    return resolved?.trim() || undefined;
  }
  return readEnv('LITELLM_API_KEY');
}

function hasHeaderCaseInsensitive(
  headers: Record<string, string> | undefined,
  target: string,
): boolean {
  if (!headers) return false;
  const lower = target.toLowerCase();
  return Object.keys(headers).some((key) => key.toLowerCase() === lower);
}

function buildHeaders(
  settings: Pick<LiteLLMProviderSettings, 'headers' | 'tags'>,
): Record<string, string> | undefined {
  const merged: Record<string, string> = {};

  if (
    settings.tags &&
    settings.tags.length > 0 &&
    !hasHeaderCaseInsensitive(settings.headers, 'x-litellm-tags')
  ) {
    merged['x-litellm-tags'] = settings.tags.join(',');
  }

  if (settings.headers) {
    Object.assign(merged, settings.headers);
  }

  return Object.keys(merged).length > 0 ? merged : undefined;
}

type GatewayDefaultsSettings = Pick<
  LiteLLMProviderSettings,
  'metadata' | 'traceId' | 'guardrails' | 'caching' | 'user'
>;

function hasGatewayDefaults(settings: GatewayDefaultsSettings): boolean {
  return (
    settings.metadata !== undefined ||
    settings.traceId !== undefined ||
    (settings.guardrails !== undefined && settings.guardrails.length > 0) ||
    settings.caching !== undefined ||
    settings.user !== undefined
  );
}

function mergeGatewayDefaultsIntoBody(
  body: Record<string, unknown>,
  settings: GatewayDefaultsSettings,
): Record<string, unknown> {
  const next: Record<string, unknown> = { ...body };

  if (settings.metadata !== undefined || settings.traceId !== undefined) {
    const existingMetadata =
      typeof next.metadata === 'object' && next.metadata !== null && !Array.isArray(next.metadata)
        ? (next.metadata as Record<string, unknown>)
        : {};

    const mergedMetadata: Record<string, unknown> = {
      ...(settings.traceId !== undefined ? { trace_id: settings.traceId } : {}),
      ...(settings.metadata ?? {}),
      ...existingMetadata,
    };
    next.metadata = mergedMetadata;
  }

  if (settings.guardrails && settings.guardrails.length > 0 && next.guardrails === undefined) {
    next.guardrails = [...settings.guardrails];
  }

  if (settings.caching !== undefined && next.caching === undefined) {
    next.caching = settings.caching;
  }

  if (settings.user !== undefined && next.user === undefined) {
    next.user = settings.user;
  }

  return next;
}

function buildTransformRequestBody(
  settings: Pick<
    LiteLLMProviderSettings,
    'metadata' | 'traceId' | 'guardrails' | 'caching' | 'user' | 'transformRequestBody'
  >,
): OpenAICompatibleProviderSettings['transformRequestBody'] {
  if (!hasGatewayDefaults(settings)) {
    return settings.transformRequestBody;
  }

  return (args, warnings) => {
    const next = mergeGatewayDefaultsIntoBody(args, settings);

    return settings.transformRequestBody
      ? settings.transformRequestBody(next, warnings)
      : next;
  };
}

function requestUrlString(input: RequestInfo | URL): string {
  if (typeof input === 'string') return input;
  if (input instanceof URL) return input.href;
  return input.url;
}

/**
 * `@ai-sdk/openai-compatible` only runs `transformRequestBody` for chat
 * completions, so embedding, image and legacy-completion requests would
 * otherwise reach the gateway without the provider-level `metadata`,
 * `guardrails`, `caching` and `user` defaults. This wrapper merges those
 * defaults into any JSON request body except chat completions, where the
 * transform chain (including a caller-supplied transform) already owns them.
 */
function wrapFetchWithGatewayDefaults(
  fetchImpl: FetchFunction,
  settings: GatewayDefaultsSettings,
): FetchFunction {
  return (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = requestUrlString(input);
    const isChatCompletions =
      url.endsWith('/chat/completions') || url.includes('/chat/completions?');
    if (!init || typeof init.body !== 'string' || isChatCompletions) {
      return fetchImpl(input, init);
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(init.body);
    } catch {
      return fetchImpl(input, init);
    }
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
      return fetchImpl(input, init);
    }

    const merged = mergeGatewayDefaultsIntoBody(parsed as Record<string, unknown>, settings);
    return fetchImpl(input, { ...init, body: JSON.stringify(merged) });
  }) as FetchFunction;
}

/**
 * Create a LiteLLM provider instance for the Vercel AI SDK.
 */
export function createLiteLLM(settings: LiteLLMProviderSettings = {}): LiteLLMProvider {
  const baseURL = normalizeBaseURL(settings.baseURL);
  const headers = buildHeaders(settings);
  const transformRequestBody = buildTransformRequestBody(settings);
  const fetchImpl = hasGatewayDefaults(settings)
    ? wrapFetchWithGatewayDefaults(settings.fetch ?? globalThis.fetch, settings)
    : (settings.fetch ?? globalThis.fetch);

  const apiKeyResolvable: Resolvable<string> =
    settings.apiKey !== undefined
      ? settings.apiKey
      : () => readEnv('LITELLM_API_KEY') ?? '';

  const baseProvider = createOpenAICompatible({
    name: (settings.name ?? 'litellm') as 'litellm',
    baseURL,
    apiKey: apiKeyResolvable,
    headers,
    queryParams: settings.queryParams,
    fetch: fetchImpl,
    includeUsage: settings.includeUsage ?? true,
    supportsStructuredOutputs: settings.supportsStructuredOutputs ?? true,
    supportsMultiPartToolContent: settings.supportsMultiPartToolContent,
    supportedUrls: settings.supportedUrls,
    transformRequestBody,
    metadataExtractor: settings.metadataExtractor,
    convertUsage: settings.convertUsage,
  });

  const listModels = async (
    options?: LiteLLMListModelsOptions,
  ): Promise<LiteLLMModelInfo[]> => {
    const requestHeaders: Record<string, string> = {
      ...(headers ?? {}),
    };
    const key = await resolveApiKey(settings.apiKey);
    if (key && !hasHeaderCaseInsensitive(requestHeaders, 'authorization')) {
      requestHeaders.Authorization = `Bearer ${key}`;
    }

    const url = new URL(`${baseURL}/models`);
    if (settings.queryParams) {
      for (const [paramKey, paramValue] of Object.entries(settings.queryParams)) {
        url.searchParams.set(paramKey, paramValue);
      }
    }

    const response = await fetchImpl(url.toString(), {
      method: 'GET',
      headers: requestHeaders,
      signal: options?.signal,
    });

    if (!response.ok) {
      const errorText = await response.text().catch(() => '');
      throw new Error(
        `LiteLLM /models request failed (${response.status} ${response.statusText})${
          errorText ? `: ${errorText}` : ''
        }`,
      );
    }

    const payload = (await response.json()) as { data?: LiteLLMModelInfo[] };
    return Array.isArray(payload.data) ? payload.data : [];
  };

  const provider = Object.assign(
    ((modelId: string) => baseProvider(modelId)) as LiteLLMProvider,
    {
      specificationVersion: baseProvider.specificationVersion,
      languageModel: baseProvider.languageModel.bind(baseProvider),
      chatModel: baseProvider.chatModel.bind(baseProvider),
      completionModel: baseProvider.completionModel.bind(baseProvider),
      embeddingModel: baseProvider.embeddingModel.bind(baseProvider),
      textEmbeddingModel: baseProvider.textEmbeddingModel.bind(baseProvider),
      imageModel: baseProvider.imageModel.bind(baseProvider),
      baseURL,
      listModels,
    },
  );

  return provider;
}

const defaultProvider = Object.assign(
  ((modelId: string) => createLiteLLM()(modelId)) as LiteLLMProvider,
  {
    specificationVersion: 'v4' as const,
    languageModel: (
      modelId: string,
      config?: Parameters<LiteLLMProvider['languageModel']>[1],
    ) => createLiteLLM().languageModel(modelId, config),
    chatModel: (modelId: string) => createLiteLLM().chatModel(modelId),
    completionModel: (modelId: string) => createLiteLLM().completionModel(modelId),
    embeddingModel: (modelId: string) => createLiteLLM().embeddingModel(modelId),
    textEmbeddingModel: (modelId: string) => createLiteLLM().textEmbeddingModel(modelId),
    imageModel: (modelId: string) => createLiteLLM().imageModel(modelId),
    listModels: (options?: LiteLLMListModelsOptions) => createLiteLLM().listModels(options),
  },
);

Object.defineProperty(defaultProvider, 'baseURL', {
  get: () => normalizeBaseURL(),
  enumerable: true,
});

/**
 * Default LiteLLM provider instance.
 * Reads `LITELLM_BASE_URL` (default `http://127.0.0.1:4000/v1`) and `LITELLM_API_KEY` lazily at call time.
 */
export const litellm: LiteLLMProvider = defaultProvider;
