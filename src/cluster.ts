import { cosineSimilarity, computeCentroid } from "./similarity.js";
import type { Cluster } from "./types.js";

/**
 * Simple single-pass clustering using cosine similarity threshold.
 *
 * For each item, if it is similar enough to an existing cluster centroid,
 * it joins that cluster. Otherwise, a new cluster is created.
 *
 * This is intentionally simple — suitable for incremental topic discovery
 * without the overhead of k-means or DBSCAN.
 *
 * @param embeddings - Array of embedding vectors
 * @param threshold - Minimum cosine similarity to join a cluster (default 0.75)
 * @returns Array of clusters
 */
export function clusterEmbeddings(
  embeddings: number[][],
  threshold = 0.75
): Cluster[] {
  const clusters: Cluster[] = [];

  for (let i = 0; i < embeddings.length; i++) {
    let bestCluster = -1;
    let bestScore = -1;

    for (let c = 0; c < clusters.length; c++) {
      const score = cosineSimilarity(embeddings[i], clusters[c].centroid);
      if (score > bestScore) {
        bestScore = score;
        bestCluster = c;
      }
    }

    if (bestCluster >= 0 && bestScore >= threshold) {
      clusters[bestCluster].members.push(i);
      // Recompute centroid
      clusters[bestCluster].centroid = computeCentroid(
        clusters[bestCluster].members.map((m) => embeddings[m])
      );
    } else {
      clusters.push({
        id: clusters.length,
        members: [i],
        centroid: [...embeddings[i]],
      });
    }
  }

  return clusters;
}
