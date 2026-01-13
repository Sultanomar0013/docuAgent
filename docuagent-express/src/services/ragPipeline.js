/**
 * Complete RAG pipeline: Retrieve + Generate
 */
class RAGPipeline {
  /**
   * Initialize RAG pipeline
   * @param {EmbeddingsService} embeddingsService - Service for generating embeddings
   * @param {VectorStore} vectorStore - Vector store for retrieval
   * @param {LLMService} llmService - LLM for generation
   */
  constructor(embeddingsService, vectorStore, llmService) {
    this.embeddingsService = embeddingsService;
    this.vectorStore = vectorStore;
    this.llmService = llmService;
    console.log('✅ RAG Pipeline initialized');
  }

  /**
   * Complete RAG query: retrieve relevant docs and generate answer
   * @param {string} question - User's question
   * @param {number} topK - Number of documents to retrieve
   * @param {number} maxLength - Maximum length of generated answer
   * @param {number} temperature - Sampling temperature for generation
   * @returns {Promise<{answer: string, sources: Array, context_used: string}>} Dictionary with answer and sources
   */
  async query(question, topK = 3, maxLength = 512, temperature = 0.7) {
    console.log(`\n🔍 RAG Query: '${question}'`);

    // Step 1: Generate query embedding
    console.log('1️⃣ Generating query embedding...');
    const queryEmbedding = await this.embeddingsService.embedText(question);

    // Step 2: Retrieve relevant documents
    console.log(`2️⃣ Retrieving top ${topK} relevant documents...`);
    const searchResults = await this.vectorStore.search(queryEmbedding, topK);

    if (!searchResults.results || searchResults.results.length === 0) {
      return {
        answer: "I couldn't find any relevant information to answer your question.",
        sources: [],
        context_used: ''
      };
    }

    // Step 3: Prepare context from retrieved documents
    console.log('3️⃣ Preparing context...');
    const context = this._prepareContext(searchResults.results);

    // Step 4: Generate answer using LLM
    console.log('4️⃣ Generating answer with LLM...');
    const answer = await this.llmService.generateResponse(
      question,
      context,
      maxLength,
      temperature
    );

    // Step 5: Format sources
    const sources = this._formatSources(searchResults.results);

    console.log('✅ RAG query complete!');

    return {
      answer: answer,
      sources: sources,
      context_used: context
    };
  }

  /**
   * Prepare context string from retrieved documents
   * @param {Array<{content: string, metadata: object}>} retrievedDocs - List of retrieved document chunks
   * @returns {string} Formatted context string
   */
  _prepareContext(retrievedDocs) {
    const contextParts = [];

    retrievedDocs.forEach((doc, index) => {
      const content = doc.content;
      const page = doc.metadata.page || 'Unknown';

      contextParts.push(`[Source ${index + 1} - Page ${page}]\n${content}\n`);
    });

    return contextParts.join('\n');
  }

  /**
   * Format source information for response
   * @param {Array<{content: string, metadata: object, distance: number}>} retrievedDocs - List of retrieved document chunks
   * @returns {Array<{content: string, page: number, document: string, relevance_score: number}>} List of formatted source dictionaries
   */
  _formatSources(retrievedDocs) {
    const sources = [];

    for (const doc of retrievedDocs) {
      sources.push({
        content:
          doc.content.length > 200 ? doc.content.substring(0, 200) + '...' : doc.content,
        page: doc.metadata.page,
        document: doc.metadata.document_name,
        relevance_score: 1 - (doc.distance || 0) // Convert distance to similarity
      });
    }

    return sources;
  }
}

module.exports = RAGPipeline;
