const { RecursiveCharacterTextSplitter } = require('langchain/text_splitter');

/**
 * Handle text chunking for RAG
 */
class TextChunker {
  /**
   * Initialize text chunker
   * @param {number} chunkSize - Maximum size of each chunk in characters
   * @param {number} chunkOverlap - Number of overlapping characters between chunks
   */
  constructor(chunkSize = 1000, chunkOverlap = 200) {
    this.chunkSize = chunkSize;
    this.chunkOverlap = chunkOverlap;

    // Initialize the text splitter
    this.textSplitter = new RecursiveCharacterTextSplitter({
      chunkSize: chunkSize,
      chunkOverlap: chunkOverlap,
      lengthFunction: (text) => text.length,
      separators: ['\n\n', '\n', ' ', ''] // Try to split on paragraphs first
    });
  }

  /**
   * Clean extracted text from PDF
   * @param {string} text - Raw text from PDF
   * @returns {string} Cleaned text
   */
  cleanText(text) {
    // Remove multiple spaces
    text = text.replace(/ +/g, ' ');

    // Remove multiple newlines (keep max 2)
    text = text.replace(/\n{3,}/g, '\n\n');

    // Fix common PDF extraction issues
    // Fix hyphenated words split across lines
    text = text.replace(/(\w)-\s+(\w)/g, '$1$2');

    return text.trim();
  }

  /**
   * Check if chunk contains meaningful content
   * @param {string} text - Chunk text
   * @returns {boolean} True if chunk is meaningful, False otherwise
   */
  isMeaningfulChunk(text) {
    // Skip very short chunks
    if (text.length < 50) {
      return false;
    }

    // Skip chunks that are mostly copyright/legal boilerplate
    const copyrightKeywords = [
      'copyright',
      '©',
      'all rights reserved',
      'license notice',
      'legal responsibility',
      'terms and conditions'
    ];
    const textLower = text.toLowerCase();
    const copyrightCount = copyrightKeywords.filter(
      (keyword) => textLower.includes(keyword)
    ).length;

    // If more than 2 copyright keywords, likely boilerplate
    if (copyrightCount > 2) {
      return false;
    }

    return true;
  }

  /**
   * Split pages into smaller chunks
   * @param {Array<{page: number, content: string}>} pagesContent - List of objects with 'page' and 'content' keys
   * @returns {Promise<Array<{content: string, metadata: object}>>} List of chunks with metadata
   */
  async chunkPages(pagesContent) {
    const allChunks = [];
    let globalChunkIdx = 0;

    for (const pageData of pagesContent) {
      const pageNum = pageData.page;
      const content = pageData.content;

      // Clean the text first
      const cleanedContent = this.cleanText(content);

      // Skip empty pages
      if (!cleanedContent) {
        continue;
      }

      // Split the page content into chunks
      const chunks = await this.textSplitter.splitText(cleanedContent);

      // Add metadata to each chunk
      for (let chunkIdx = 0; chunkIdx < chunks.length; chunkIdx++) {
        const chunkText = chunks[chunkIdx];
        if (this.isMeaningfulChunk(chunkText)) {
          allChunks.push({
            content: chunkText,
            metadata: {
              page: pageNum,
              chunk_index: globalChunkIdx,
              page_chunk_index: chunkIdx,
              source: 'pdf',
              char_count: chunkText.length
            }
          });
          globalChunkIdx++;
        }
      }
    }

    return allChunks;
  }

  /**
   * Chunk a single text string
   * @param {string} text - Text to chunk
   * @param {object} metadata - Optional metadata to attach to chunks
   * @returns {Promise<Array<{content: string, metadata: object}>>} List of chunks with metadata
   */
  async chunkText(text, metadata = null) {
    const chunks = await this.textSplitter.splitText(text);

    const result = [];
    for (let idx = 0; idx < chunks.length; idx++) {
      const chunk = chunks[idx];
      const chunkData = {
        content: chunk,
        metadata: {
          chunk_index: idx,
          ...(metadata || {})
        }
      };
      result.push(chunkData);
    }

    return result;
  }

  /**
   * Get statistics about the chunks
   * @param {Array<{content: string, metadata: object}>} chunks - List of chunk dictionaries
   * @returns {object} Dictionary with chunk statistics
   */
  getChunkStats(chunks) {
    console.log('Hello from get_chunk_stats');

    if (!chunks || chunks.length === 0) {
      return {
        total_chunks: 0,
        avg_chunk_size: 0,
        min_chunk_size: 0,
        max_chunk_size: 0
      };
    }

    const chunkSizes = chunks.map((chunk) => chunk.content.length);

    return {
      total_chunks: chunks.length,
      avg_chunk_size: chunkSizes.reduce((a, b) => a + b, 0) / chunkSizes.length,
      min_chunk_size: Math.min(...chunkSizes),
      max_chunk_size: Math.max(...chunkSizes)
    };
  }
}

module.exports = TextChunker;
