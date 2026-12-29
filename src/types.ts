import type {
  MetadataExtractor,
  OpenAICompatibleProvider,
  OpenAICompatibleProviderSettings,
} from '@ai-sdk/openai-compatible';
import type { FetchFunction, Resolvable } from '@ai-sdk/provider-utils';

export interface LiteLLMMetadata {
  trace_id?: string;
  generation_name?: string;
  session_id?: string;
  trace_user_id?: string;
  tags?: string[];
  [key: string]: unknown;
}

export interface LiteLLMProviderSettings {
  /**
   * LiteLLM Proxy / Gateway OpenAI-compatible base URL (typically ending in `/v1`).
   * Defaults to `process.env.LITELLM_BASE_URL || 'http://127.0.0.1:4000/v1'`.
   */
  baseURL?: string;

  /**
   * LiteLLM virtual key or local master key sent as `Authorization: Bearer <key>`.
   * Defaults to `process.env.LITELLM_API_KEY`.
   */
  apiKey?: Resolvable<string>;

  /**
   * Provider name used in AI SDK telemetry and `providerOptions`.
   * Defaults to `'litellm'`.
   */
  name?: string;

  /**
   * Custom HTTP headers sent on every request.
   */
  headers?: Record<string, string>;

  /**
   * Optional query parameters appended to every request URL.
   */
  queryParams?: Record<string, string>;

  /**
   * Custom `fetch` implementation for middleware, proxies, or testing.
   */
  fetch?: FetchFunction;

  /**
   * Include token usage in streaming responses.
   * Defaults to `true`.
   */
  includeUsage?: boolean;

  /**
   * Enable JSON Schema structured outputs (`Output.object`).
   * Defaults to `true`.
   */
  supportsStructuredOutputs?: boolean;

  /**
   * Enable multi-part tool result content arrays.
   */
  supportsMultiPartToolContent?: boolean;

  /**
   * URLs that models can fetch directly without AI SDK downloading them.
   */
  supportedUrls?: OpenAICompatibleProviderSettings['supportedUrls'];

  /**
   * Optional request body transformer run after LiteLLM gateway defaults are merged.
   */
  transformRequestBody?: OpenAICompatibleProviderSettings['transformRequestBody'];

  /**
   * Optional response metadata extractor.
   */
  metadataExtractor?: MetadataExtractor;

  /**
   * Optional custom usage converter.
   */
  convertUsage?: OpenAICompatibleProviderSettings['convertUsage'];

  /**
   * Default LiteLLM spend/routing tags sent via the `x-litellm-tags` header.
   */
  tags?: string[];

  /**
   * Default LiteLLM request metadata merged into the outgoing JSON body's `metadata` object.
   */
  metadata?: LiteLLMMetadata;

  /**
   * Default LiteLLM guardrails applied to chat requests.
   */
  guardrails?: string[];

  /**
   * Enable or disable LiteLLM proxy response caching by default.
   */
  caching?: boolean;

  /**
   * Default end-user identifier forwarded to LiteLLM spend logs.
   */
  user?: string;

  /**
   * Default trace ID merged into `metadata.trace_id`.
   */
  traceId?: string;
}

export interface LiteLLMModelInfo {
  id: string;
  object?: string;
  created?: number;
  owned_by?: string;
  [key: string]: unknown;
}

export interface LiteLLMListModelsOptions {
  signal?: AbortSignal;
}

export interface LiteLLMProvider
  extends OpenAICompatibleProvider<string, string, string, string, 'litellm'> {
  /**
   * Resolved base URL for this provider instance (no trailing slash).
   */
  readonly baseURL: string;

  /**
   * Fetch available model IDs from `GET <baseURL>/models`.
   */
  listModels(options?: LiteLLMListModelsOptions): Promise<LiteLLMModelInfo[]>;
}
