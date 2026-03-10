import OpenAI from "openai";
import type { EmbeddingResult, EmbeddingServiceConfig } from "./types.js";

const DEFAULT_MODEL = "text-embedding-3-small";
const MAX_BATCH_SIZE = 100;

/**
 * Generates embeddings using the OpenAI API.
 *
 * Supports single and batch embedding generation with automatic
 * chunking for large batches.
 */
export class EmbeddingService {
  private client: OpenAI;
  private model: string;

  constructor(config: EmbeddingServiceConfig) {
    this.client = new OpenAI({ apiKey: config.apiKey });
    this.model = config.model || DEFAULT_MODEL;
  }

  /** Generate an embedding for a single text */
  async embed(text: string): Promise<EmbeddingResult> {
    const response = await this.client.embeddings.create({
      model: this.model,
      input: text,
    });

    return {
      text,
      embedding: response.data[0].embedding,
      model: this.model,
      tokenCount: response.usage.total_tokens,
    };
  }

  /**
   * Generate embeddings for multiple texts.
   * Automatically batches requests to stay within API limits.
   */
  async embedMany(texts: string[]): Promise<EmbeddingResult[]> {
    const results: EmbeddingResult[] = [];

    for (let i = 0; i < texts.length; i += MAX_BATCH_SIZE) {
      const batch = texts.slice(i, i + MAX_BATCH_SIZE);
      const response = await this.client.embeddings.create({
        model: this.model,
        input: batch,
      });

      const tokensPerItem = Math.ceil(
        response.usage.total_tokens / batch.length
      );

      for (let j = 0; j < response.data.length; j++) {
        results.push({
          text: batch[j],
          embedding: response.data[j].embedding,
          model: this.model,
          tokenCount: tokensPerItem,
        });
      }
    }

    return results;
  }
}
