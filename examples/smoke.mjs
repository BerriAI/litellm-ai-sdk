import { generateText, Output, streamText } from 'ai';
import { z } from 'zod';
import { createLiteLLM } from '../dist/index.mjs';

const modelId = process.env.LITELLM_MODEL || 'openai/gpt-4o-mini';
const litellm = createLiteLLM({
  tags: ['source:litellm-ai-sdk-smoke'],
});

console.log(`Using LiteLLM at ${litellm.baseURL} with model ${modelId}`);

const models = await litellm.listModels();
console.log(`Discovered ${models.length} models (first 5):`, models.slice(0, 5).map((m) => m.id));

const { text } = await generateText({
  model: litellm.chatModel(modelId),
  prompt: 'Reply with exactly: LITELLM_AI_SDK_OK',
});
console.log('generateText:', text.trim());

process.stdout.write('streamText: ');
const stream = streamText({
  model: litellm.chatModel(modelId),
  prompt: 'Count from 1 to 3 separated by spaces.',
});
for await (const chunk of stream.textStream) {
  process.stdout.write(chunk);
}
process.stdout.write('\n');

const { output } = await generateText({
  model: litellm.chatModel(modelId),
  output: Output.object({
    schema: z.object({
      provider: z.string(),
      model: z.string(),
      ok: z.boolean(),
    }),
  }),
  prompt: `Return JSON with provider="litellm", model="${modelId}", ok=true.`,
});
console.log('structuredOutput:', JSON.stringify(output));
