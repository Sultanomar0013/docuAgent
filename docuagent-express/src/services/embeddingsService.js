const { pipeline } = require('@xenova/transformers');

/**
 * Handle text embeddings generation using Transformers.js
 */
class EmbeddingsService {
  /**
   * Initialize embeddings model
   * @param {string} modelName - Name of the model to use
   */
  constructor(modelName = 'Xenova/all-MiniLM-L6-v2') {
    this.modelName = modelName;
    this.model = null;
    this.embeddingDimension = 384; // all-MiniLM-L6-v2 has 384 dimensions
  }

  /**
   * Initialize the model (async initialization)
   */
  async initialize() {
    console.log(`Loading embedding model: ${this.modelName}`);
    this.model = await pipeline('feature-extraction', this.modelName);
    console.log(`Embedding model loaded! Dimension: ${this.embeddingDimension}`);
  }

  /**
   * Generate embedding for a single text
   * @param {string} text - Text to embed
   * @returns {Promise<number[]>} Embedding vector as array of floats
   */
  async embedText(text) {
    if (!this.model) {
      await this.initialize();
    }

    const output = await this.model(text, { pooling: 'mean', normalize: true });
    return Array.from(output.data);
  }

  /**
   * Generate embeddings for multiple texts efficiently
   * @param {string[]} texts - List of texts to embed
   * @param {number} batchSize - Number of texts to process at once
   * @returns {Promise<number[][]>} List of embedding vectors
   */
  async embedBatch(texts, batchSize = 32) {
    if (!this.model) {
      await this.initialize();
    }

    const embeddings = [];
    const totalBatches = Math.ceil(texts.length / batchSize);

    console.log(`Processing ${texts.length} texts in ${totalBatches} batches...`);

    for (let i = 0; i < texts.length; i += batchSize) {
      const batch = texts.slice(i, i + batchSize);
      const batchNumber = Math.floor(i / batchSize) + 1;

      console.log(`Processing batch ${batchNumber}/${totalBatches}...`);

      for (const text of batch) {
        const embedding = await this.embedText(text);
        embeddings.push(embedding);
      }
    }

    console.log('Batch processing complete!');
    return embeddings;
  }

  /**
   * Get the dimension of the embedding vectors
   * @returns {number} Embedding dimension
   */
  getEmbeddingDimension() {
    return this.embeddingDimension;
  }
}

module.exports = EmbeddingsService;
