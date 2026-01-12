const express = require('express');
const cors = require('cors');
const multer = require('multer');
const path = require('path');
const fs = require('fs').promises;
const fsSync = require('fs');
require('dotenv').config();

// Import services
const PDFProcessor = require('./services/pdfProcessor');
const TextChunker = require('./services/textChunker');
const EmbeddingsService = require('./services/embeddingsService');
const VectorStore = require('./services/vectorStore');
const LLMService = require('./services/llmService');
const RAGPipeline = require('./services/ragPipeline');

// Create Express app
const app = express();
const PORT = process.env.PORT || 3000;

// Middleware
app.use(cors());
app.use(express.json());

// Configure multer for file uploads
const upload = multer({
  storage: multer.memoryStorage(),
  fileFilter: (req, file, cb) => {
    if (file.originalname.endsWith('.pdf')) {
      cb(null, true);
    } else {
      cb(new Error('Only PDF files are allowed'), false);
    }
  }
});

// Initialize services
let pdfProcessor;
let textChunker;
let embeddingsService;
let vectorStore;
let llmService;
let ragPipeline;
let servicesInitialized = false;

async function initializeServices() {
  console.log('Initializing services...');

  pdfProcessor = new PDFProcessor('./data/uploads');
  textChunker = new TextChunker(800, 150); // chunk_size=800, chunk_overlap=150
  embeddingsService = new EmbeddingsService('Xenova/all-MiniLM-L6-v2');
  vectorStore = new VectorStore('./data/chroma_db', 'documents');

  console.log('\n⚠️  Loading LLM - This may take 2-3 minutes on first run...');
  llmService = new LLMService('Xenova/TinyLlama-1.1B-Chat-v1.0');

  // Initialize async services
  await embeddingsService.initialize();
  await vectorStore.initialize();
  await llmService.initialize();

  // Initialize RAG pipeline
  ragPipeline = new RAGPipeline(embeddingsService, vectorStore, llmService);

  servicesInitialized = true;
  console.log('\n✅ All services initialized and ready!');
  console.log('🚀 RAG Chatbot is ready to answer questions!\n');
}

// Middleware to check if services are initialized
const checkServicesInitialized = (req, res, next) => {
  if (!servicesInitialized) {
    return res.status(503).json({
      error: 'Services are still initializing. Please wait a moment and try again.'
    });
  }
  next();
};

// Routes

// Health check endpoints
app.get('/', (req, res) => {
  res.json({
    message: 'RAG Chatbot API is running!',
    status: 'healthy'
  });
});

app.get('/health', (req, res) => {
  res.json({ status: 'ok' });
});

// Upload PDF endpoint
app.post('/upload', checkServicesInitialized, upload.single('file'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No file uploaded' });
    }

    const filename = req.file.originalname;
    console.log(`\n📄 Processing: ${filename}`);

    // Save file
    const filePath = await pdfProcessor.saveUploadedFile(req.file.buffer, filename);
    console.log('✅ File saved');

    // Get PDF info
    const pdfInfo = await pdfProcessor.getPdfInfo(filePath);

    // Extract text
    const pagesContent = await pdfProcessor.extractText(filePath);
    console.log(`✅ Extracted text from ${pagesContent.length} pages`);

    // Chunk the text
    const chunks = await textChunker.chunkPages(pagesContent);
    const stats = textChunker.getChunkStats(chunks);
    console.log(`✅ Created ${stats.total_chunks} chunks`);

    // Generate embeddings
    console.log('🧠 Generating embeddings...');
    const chunkTexts = chunks.map((chunk) => chunk.content);
    const embeddings = await embeddingsService.embedBatch(chunkTexts);
    console.log(`✅ Generated ${embeddings.length} embeddings`);

    // Store in vector database
    console.log('💾 Storing in vector database...');
    await vectorStore.addDocuments(chunks, embeddings, filename);
    console.log('✅ Stored in ChromaDB');

    res.json({
      filename: filename,
      status: 'success',
      num_pages: pdfInfo.num_pages,
      num_chunks: stats.total_chunks,
      message: `Successfully processed ${pagesContent.length} pages into ${stats.total_chunks} chunks and stored in vector DB`
    });
  } catch (error) {
    console.error(`❌ Error: ${error.message}`);
    res.status(500).json({ error: error.message });
  }
});

// Get document content
app.get('/document/:filename', checkServicesInitialized, async (req, res) => {
  try {
    const filePath = path.join(pdfProcessor.uploadDir, req.params.filename);

    if (!fsSync.existsSync(filePath)) {
      return res.status(404).json({ error: 'Document not found' });
    }

    const pagesContent = await pdfProcessor.extractText(filePath);
    res.json(pagesContent);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// List all documents
app.get('/documents', checkServicesInitialized, async (req, res) => {
  try {
    const files = await fs.readdir(pdfProcessor.uploadDir);
    const pdfFiles = files.filter((f) => f.endsWith('.pdf'));
    res.json({ documents: pdfFiles, count: pdfFiles.length });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Get document chunks
app.get('/document/:filename/chunks', checkServicesInitialized, async (req, res) => {
  try {
    const filePath = path.join(pdfProcessor.uploadDir, req.params.filename);

    if (!fsSync.existsSync(filePath)) {
      return res.status(404).json({ error: 'Document not found' });
    }

    // Extract text from PDF
    const pagesContent = await pdfProcessor.extractText(filePath);

    // Chunk the text
    const chunks = await textChunker.chunkPages(pagesContent);

    res.json(chunks);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Search documents
app.post('/search', checkServicesInitialized, async (req, res) => {
  try {
    const { query, top_k = 3 } = req.body;

    if (!query) {
      return res.status(400).json({ error: 'Query is required' });
    }

    console.log(`\n🔍 Searching for: '${query}'`);

    // Generate embedding for the query
    const queryEmbedding = await embeddingsService.embedText(query);
    console.log('✅ Query embedding generated');

    // Search in vector store
    const searchResults = await vectorStore.search(queryEmbedding, top_k);
    console.log(`✅ Found ${searchResults.count} results`);

    res.json({
      query: query,
      results: searchResults.results,
      count: searchResults.count
    });
  } catch (error) {
    console.error(`❌ Search error: ${error.message}`);
    res.status(500).json({ error: error.message });
  }
});

// Get vector store stats
app.get('/vector-store/stats', checkServicesInitialized, async (req, res) => {
  try {
    const stats = await vectorStore.getCollectionStats();
    res.json(stats);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Reset vector store
app.delete('/vector-store/reset', checkServicesInitialized, async (req, res) => {
  try {
    await vectorStore.resetCollection();
    res.json({ status: 'success', message: 'Vector store has been reset' });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Chat endpoint
app.post('/chat', checkServicesInitialized, async (req, res) => {
  try {
    const { question, top_k = 3, max_length = 512, temperature = 0.7 } = req.body;

    if (!question) {
      return res.status(400).json({ error: 'Question is required' });
    }

    // Check if vector store has documents
    const stats = await vectorStore.getCollectionStats();
    if (stats.total_documents === 0) {
      return res.status(400).json({
        error: 'No documents uploaded yet. Please upload a PDF first.'
      });
    }

    console.log(`\n💬 Chat request received: '${question}'`);

    // Use RAG pipeline to get answer
    const result = await ragPipeline.query(question, top_k, max_length, temperature);

    res.json({
      question: question,
      answer: result.answer,
      sources: result.sources
    });
  } catch (error) {
    console.error(`❌ Chat error: ${error.message}`);
    res.status(500).json({ error: error.message });
  }
});

// Error handling middleware
app.use((error, req, res, next) => {
  console.error('Error:', error);
  res.status(500).json({ error: error.message || 'Internal server error' });
});

// Start server
async function startServer() {
  try {
    await initializeServices();

    app.listen(PORT, () => {
      console.log(`\n🌐 Server is running on http://localhost:${PORT}`);
      console.log(`📚 API Documentation:`);
      console.log(`   - GET  /              - Health check`);
      console.log(`   - POST /upload        - Upload PDF`);
      console.log(`   - GET  /documents     - List documents`);
      console.log(`   - GET  /document/:filename - Get document content`);
      console.log(`   - POST /search        - Search documents`);
      console.log(`   - POST /chat          - RAG chat`);
      console.log(`   - GET  /vector-store/stats - Get vector store stats`);
    });
  } catch (error) {
    console.error('Failed to start server:', error);
    process.exit(1);
  }
}

startServer();
