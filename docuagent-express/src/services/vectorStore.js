const { ChromaClient } = require('chromadb');
const { v4: uuidv4 } = require('uuid');

/**
 * Handle ChromaDB operations for vector storage and retrieval
 */
class VectorStore {
  /**
   * Initialize ChromaDB vector store
   * @param {string} persistDirectory - Directory to persist the database
   * @param {string} collectionName - Name of the collection to use
   */
  constructor(persistDirectory = './data/chroma_db', collectionName = 'documents') {
    this.persistDirectory = persistDirectory;
    this.collectionName = collectionName;
    this.client = null;
    this.collection = null;
  }

  /**
   * Initialize the ChromaDB client and collection
   */
  async initialize() {
    // Initialize ChromaDB client
    this.client = new ChromaClient({
      path: this.persistDirectory
    });

    // Get or create collection
    try {
      this.collection = await this.client.getOrCreateCollection({
        name: this.collectionName,
        metadata: { 'hnsw:space': 'cosine' } // Use cosine similarity
      });

      const count = await this.collection.count();
      console.log(`Vector store initialized. Collection '${this.collectionName}' ready.`);
      console.log(`Current documents in collection: ${count}`);
    } catch (error) {
      console.error('Error initializing vector store:', error);
      throw error;
    }
  }

  /**
   * Add document chunks with embeddings to the vector store
   * @param {Array<{content: string, metadata: object}>} chunks - List of chunk dictionaries
   * @param {number[][]} embeddings - List of embedding vectors
   * @param {string} documentName - Name of the source document
   */
  async addDocuments(chunks, embeddings, documentName) {
    if (!this.collection) {
      await this.initialize();
    }

    if (chunks.length !== embeddings.length) {
      throw new Error('Number of chunks must match number of embeddings');
    }

    // ChromaDB has a batch size limit, so we'll process in batches
    const batchSize = 100; // Safe batch size for ChromaDB
    const totalChunks = chunks.length;

    for (let i = 0; i < totalChunks; i += batchSize) {
      const batchEnd = Math.min(i + batchSize, totalChunks);
      const batchChunks = chunks.slice(i, batchEnd);
      const batchEmbeddings = embeddings.slice(i, batchEnd);

      // Prepare data for ChromaDB
      const ids = [];
      const documents = [];
      const metadatas = [];

      for (let idx = 0; idx < batchChunks.length; idx++) {
        const chunk = batchChunks[idx];
        const globalIdx = i + idx;

        // Generate unique ID with global index
        const chunkId = `${documentName}_${globalIdx}_${uuidv4().substring(0, 8)}`;
        ids.push(chunkId);

        // Extract content
        documents.push(chunk.content);

        // Prepare metadata
        const metadata = { ...chunk.metadata };
        metadata.document_name = documentName;
        metadata.chunk_id = globalIdx;
        metadatas.push(metadata);
      }

      // Add batch to collection
      await this.collection.add({
        ids: ids,
        embeddings: batchEmbeddings,
        documents: documents,
        metadatas: metadatas
      });

      console.log(
        `  → Added batch ${Math.floor(i / batchSize) + 1}: chunks ${i + 1}-${batchEnd} of ${totalChunks}`
      );
    }

    const count = await this.collection.count();
    console.log(`✅ Added ${totalChunks} chunks from '${documentName}' to vector store`);
    console.log(`📊 Total documents in collection: ${count}`);
  }

  /**
   * Search for similar documents using query embedding
   * @param {number[]} queryEmbedding - Embedding vector of the query
   * @param {number} topK - Number of top results to return
   * @returns {Promise<{results: Array, count: number}>} Dictionary with search results
   */
  async search(queryEmbedding, topK = 3) {
    if (!this.collection) {
      await this.initialize();
    }

    const results = await this.collection.query({
      queryEmbeddings: [queryEmbedding],
      nResults: topK
    });

    // Format results
    const formattedResults = [];

    if (results && results.documents && results.documents.length > 0) {
      for (let idx = 0; idx < results.documents[0].length; idx++) {
        formattedResults.push({
          content: results.documents[0][idx],
          metadata: results.metadatas[0][idx],
          distance: results.distances ? results.distances[0][idx] : null,
          id: results.ids[0][idx]
        });
      }
    }

    return {
      results: formattedResults,
      count: formattedResults.length
    };
  }

  /**
   * Delete all chunks from a specific document
   * @param {string} documentName - Name of the document to delete
   */
  async deleteDocument(documentName) {
    if (!this.collection) {
      await this.initialize();
    }

    // Query for all chunks with this document name
    const results = await this.collection.get({
      where: { document_name: documentName }
    });

    if (results && results.ids && results.ids.length > 0) {
      await this.collection.delete({
        ids: results.ids
      });
      console.log(`Deleted ${results.ids.length} chunks from '${documentName}'`);
    } else {
      console.log(`No chunks found for document '${documentName}'`);
    }
  }

  /**
   * Get statistics about the collection
   * @returns {Promise<{total_documents: number, collection_name: string}>} Collection statistics
   */
  async getCollectionStats() {
    if (!this.collection) {
      await this.initialize();
    }

    const count = await this.collection.count();
    return {
      total_documents: count,
      collection_name: this.collectionName
    };
  }

  /**
   * Delete all documents from the collection
   */
  async resetCollection() {
    if (!this.client) {
      await this.initialize();
    }

    await this.client.deleteCollection({
      name: this.collectionName
    });

    this.collection = await this.client.getOrCreateCollection({
      name: this.collectionName,
      metadata: { 'hnsw:space': 'cosine' }
    });

    console.log(`Collection '${this.collectionName}' has been reset`);
  }
}

module.exports = VectorStore;
