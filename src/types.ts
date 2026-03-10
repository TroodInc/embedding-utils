/** Result of embedding generation */
export interface EmbeddingResult {
  /** Original text that was embedded */
  text: string;
  /** The embedding vector */
  embedding: number[];
  /** Model used for generation */
  model: string;
  /** Token count consumed */
  tokenCount: number;
}

/** A scored similarity result */
export interface SimilarityResult {
  /** Index in the compared collection */
  index: number;
  /** Cosine similarity score (0..1) */
  score: number;
}

/** Configuration for the embedding service */
export interface EmbeddingServiceConfig {
  /** OpenAI API key */
  apiKey: string;
  /** Model to use (default: text-embedding-3-small) */
  model?: string;
}

/** A cluster of related items */
export interface Cluster {
  /** Cluster ID */
  id: number;
  /** Indices of items in this cluster */
  members: number[];
  /** Centroid embedding */
  centroid: number[];
}
