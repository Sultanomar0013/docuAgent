const { pipeline } = require('@xenova/transformers');

/**
 * Handle LLM inference for RAG using Transformers.js
 */
class LLMService {
  /**
   * Initialize LLM model
   * @param {string} modelName - Name of the model to use
   */
  constructor(modelName = 'Xenova/TinyLlama-1.1B-Chat-v1.0') {
    this.modelName = modelName;
    this.generator = null;
  }

  /**
   * Initialize the model (async initialization)
   */
  async initialize() {
    console.log(`🤖 Loading LLM model: ${this.modelName}`);
    console.log('⚠️  This may take a few minutes on first download...');

    try {
      this.generator = await pipeline('text-generation', this.modelName);
      console.log('✅ LLM model loaded successfully');
    } catch (error) {
      console.error('❌ Error loading LLM model:', error);
      throw error;
    }
  }

  /**
   * Generate response using RAG context
   * @param {string} query - User's question
   * @param {string} context - Retrieved context from vector store
   * @param {number} maxLength - Maximum length of generated response
   * @param {number} temperature - Sampling temperature (higher = more creative)
   * @returns {Promise<string>} Generated response
   */
  async generateResponse(query, context, maxLength = 512, temperature = 0.7) {
    if (!this.generator) {
      await this.initialize();
    }

    // Create prompt with context
    const prompt = this._createPrompt(query, context);

    try {
      // Generate with appropriate settings for TinyLlama
      const outputs = await this.generator(prompt, {
        max_new_tokens: Math.min(maxLength, 256), // TinyLlama works better with shorter outputs
        temperature: temperature,
        top_p: 0.95,
        top_k: 40,
        do_sample: true,
        repetition_penalty: 1.3,
        num_return_sequences: 1
      });

      let fullResponse = outputs[0].generated_text;

      // Extract only the answer part (remove the prompt)
      const answer = this._extractAnswer(fullResponse, prompt);

      return answer;
    } catch (error) {
      console.error('Error generating response:', error);
      return "I couldn't generate a proper answer based on the context provided.";
    }
  }

  /**
   * Create a prompt for the LLM with context
   * @param {string} query - User's question
   * @param {string} context - Retrieved context
   * @returns {string} Formatted prompt
   */
  _createPrompt(query, context) {
    // TinyLlama format - simpler is better
    const prompt = `<|system|>
You are a helpful assistant. Answer the question based on the context provided. Keep your answer concise and accurate.</s>
<|user|>
Context: ${context}

Question: ${query}</s>
<|assistant|>
`;

    return prompt;
  }

  /**
   * Extract the answer from the full model response
   * @param {string} fullResponse - Complete response from model
   * @param {string} prompt - Original prompt
   * @returns {string} Extracted answer
   */
  _extractAnswer(fullResponse, prompt) {
    let answer = fullResponse;

    // TinyLlama: Look for content after <|assistant|>
    if (answer.includes('<|assistant|>')) {
      answer = answer.split('<|assistant|>').pop();
    }

    // Remove special tokens
    answer = answer
      .replace(/<\/s>/g, '')
      .replace(/<\|system\|>/g, '')
      .replace(/<\|user\|>/g, '')
      .replace(/<\|assistant\|>/g, '');

    // Remove any remaining prompt text
    if (answer.includes('Context:') && answer.includes('Question:')) {
      // If the answer still contains the prompt, extract only what comes after
      const lines = answer.split('\n');
      const answerLines = [];
      let foundQuestion = false;

      for (const line of lines) {
        if (line.includes('Question:')) {
          foundQuestion = true;
          continue;
        }
        if (foundQuestion && line.trim()) {
          answerLines.push(line);
        }
      }

      if (answerLines.length > 0) {
        answer = answerLines.join('\n');
      }
    }

    // Final cleanup
    answer = answer.trim();

    // If we still have a messy answer, just take the first clean sentences
    if (answer.length > 500 || answer.includes('Context:')) {
      const sentences = answer.split('.');
      const cleanSentences = sentences
        .map((s) => s.trim())
        .filter((s) => s && !s.includes('Context') && !s.includes('Question'));

      if (cleanSentences.length > 0) {
        answer = cleanSentences.slice(0, 3).join('. ') + '.';
      }
    }

    return answer || "I couldn't generate a proper answer based on the context provided.";
  }
}

module.exports = LLMService;
