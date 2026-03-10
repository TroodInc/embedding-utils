import type { SimilarityResult } from "./types.js";

/** Compute the dot product of two vectors */
function dot(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

/** Compute the L2 norm of a vector */
function norm(a: number[]): number {
  return Math.sqrt(dot(a, a));
}

/** Compute cosine similarity between two vectors (0..1 range) */
export function cosineSimilarity(a: number[], b: number[]): number {
  const d = dot(a, b);
  const na = norm(a);
  const nb = norm(b);
  if (na === 0 || nb === 0) return 0;
  return d / (na * nb);
}

/**
 * Find the K nearest neighbors of a query embedding.
 *
 * @param query - The query embedding
 * @param candidates - Array of candidate embeddings
 * @param k - Number of neighbors to return (default 5)
 * @returns Sorted array of similarity results (highest first)
 */
export function nearestNeighbors(
  query: number[],
  candidates: number[][],
  k = 5
): SimilarityResult[] {
  const scored: SimilarityResult[] = candidates.map((c, index) => ({
    index,
    score: cosineSimilarity(query, c),
  }));

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, k);
}

/** Compute the centroid (mean) of a set of embeddings */
export function computeCentroid(embeddings: number[][]): number[] {
  if (embeddings.length === 0) return [];
  const dim = embeddings[0].length;
  const centroid = new Array(dim).fill(0);
  for (const emb of embeddings) {
    for (let i = 0; i < dim; i++) centroid[i] += emb[i];
  }
  for (let i = 0; i < dim; i++) centroid[i] /= embeddings.length;
  return centroid;
}
