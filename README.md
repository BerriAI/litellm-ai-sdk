# `@litellm/ai-sdk`

Official [Vercel AI SDK](https://ai-sdk.dev/) provider for [LiteLLM](https://docs.litellm.ai/?utm_source=github&utm_medium=readme&utm_campaign=vercel-ai-sdk-package).

Route `generateText`, `streamText`, tool calling, structured outputs (`Output.object`), embeddings, and image models across 100+ LLM providers (OpenAI, Anthropic, Google Gemini, AWS Bedrock, Azure, DeepSeek, Ollama, and more) through `litellm --local` or a hosted LiteLLM Gateway.

## Install

```bash
npm install @litellm/ai-sdk ai
```

## Quick Start

Start LiteLLM locally with zero config (or set `LITELLM_BASE_URL` to your hosted gateway):

```bash
export OPENAI_API_KEY="sk-your-key"
export LITELLM_MASTER_KEY="sk-local-dev-key"
export LITELLM_API_KEY="$LITELLM_MASTER_KEY"
uvx 'litellm[proxy]' --local
```

Then call any model with the default `litellm` provider (reads `LITELLM_BASE_URL`, defaulting to `http://127.0.0.1:4000/v1`, and `LITELLM_API_KEY` automatically):

```ts
import { generateText, streamText } from 'ai';
import { litellm } from '@litellm/ai-sdk';

const { text } = await generateText({
  model: litellm('openai/gpt-4o-mini'),
  prompt: 'Explain what an AI gateway does in one sentence.',
});

const stream = streamText({
  model: litellm('anthropic/claude-sonnet-4-5'),
  prompt: 'List three reasons to route LLM traffic through one gateway.',
});
```

## Custom Provider Instance & Gateway Options

Use `createLiteLLM` to configure a custom gateway URL, virtual key, spend tags, guardrails, caching, or metadata:

```ts
import { createLiteLLM } from '@litellm/ai-sdk';

const litellm = createLiteLLM({
  baseURL: process.env.LITELLM_BASE_URL, // defaults to http://127.0.0.1:4000/v1
  apiKey: process.env.LITELLM_API_KEY,
  tags: ['team:frontend', 'env:prod'],
  guardrails: ['pii-masking'],
  caching: true,
  metadata: {
    session_id: 'checkout-assistant',
  },
});

// Discover configured models via GET /v1/models
const models = await litellm.listModels();
```

## Links

- [LiteLLM Vercel AI SDK Guide](https://docs.litellm.ai/docs/tutorials/vercel_ai_sdk?utm_source=github&utm_medium=readme&utm_campaign=vercel-ai-sdk-package)
- [LiteLLM Local Quickstart](https://docs.litellm.ai/docs/proxy/local_quick_start?utm_source=github&utm_medium=readme&utm_campaign=vercel-ai-sdk-package)
- [Next.js + Vercel AI SDK Starter Repo](https://github.com/BerriAI/litellm-vercel-ai-sdk-starter)
- [LiteLLM GitHub](https://github.com/BerriAI/litellm)

## License

MIT
