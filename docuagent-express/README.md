# DocuAgent Express - RAG Chatbot API

A Node.js/Express implementation of a RAG (Retrieval-Augmented Generation) chatbot API, converted from the original Python FastAPI version. This application allows you to upload PDF documents, process them into chunks, and ask questions about their content using semantic search and LLM-powered answer generation.

## Features

- **PDF Processing**: Upload and extract text from PDF files
- **Text Chunking**: Split documents into optimal chunks for RAG
- **Embeddings Generation**: Generate semantic embeddings using sentence transformers
- **Vector Storage**: Store and retrieve document chunks using ChromaDB
- **Semantic Search**: Find relevant document sections based on queries
- **RAG Chat**: Ask questions and get AI-powered answers based on your documents
- **LLM Integration**: Uses TinyLlama for fast, efficient text generation

## Architecture

### Services

- **PDFProcessor**: Handles PDF text extraction using `pdf-parse`
- **TextChunker**: Splits text into chunks with overlap using LangChain
- **EmbeddingsService**: Generates embeddings using Transformers.js (all-MiniLM-L6-v2)
- **VectorStore**: Manages ChromaDB operations for vector storage and retrieval
- **LLMService**: Handles LLM inference using Transformers.js (TinyLlama-1.1B)
- **RAGPipeline**: Orchestrates the complete RAG workflow

## Prerequisites

- Node.js 18+ (recommended)
- npm or yarn
- At least 4GB RAM (8GB recommended for better performance)
- ~2GB disk space for models on first run

## Installation

1. Navigate to the project directory:
```bash
cd docuagen-express
```

2. Install dependencies:
```bash
npm install
```

3. Create environment file (optional):
```bash
cp .env.example .env
```

4. Ensure data directories exist:
```bash
mkdir -p data/uploads data/chroma_db
```

## Running the Application

### Development mode (with auto-reload):
```bash
npm run dev
```

### Production mode:
```bash
npm start
```

The server will start on `http://localhost:3000` (or the port specified in your `.env` file).

**Note**: On first run, the application will download the required ML models (~1-2GB). This may take several minutes depending on your internet connection.

## API Endpoints

### Health Check
- `GET /` - Root health check
- `GET /health` - Health status

### Document Management
- `POST /upload` - Upload a PDF file
  - Body: `multipart/form-data` with `file` field
  - Returns: Processing status and statistics

- `GET /documents` - List all uploaded documents
  - Returns: Array of document names

- `GET /document/:filename` - Get extracted text from a document
  - Returns: Array of page contents

- `GET /document/:filename/chunks` - Get text chunks from a document
  - Returns: Array of chunks with metadata

### Search & Vector Store
- `POST /search` - Semantic search across documents
  - Body: `{ "query": "your search query", "top_k": 3 }`
  - Returns: Relevant document chunks

- `GET /vector-store/stats` - Get vector store statistics
  - Returns: Document count and collection info

- `DELETE /vector-store/reset` - Clear all documents from vector store
  - Returns: Success status

### RAG Chat
- `POST /chat` - Ask questions about your documents
  - Body:
    ```json
    {
      "question": "What is this document about?",
      "top_k": 3,
      "max_length": 512,
      "temperature": 0.7
    }
    ```
  - Returns: AI-generated answer with sources

## Usage Example

### 1. Upload a PDF document:
```bash
curl -X POST http://localhost:3000/upload \
  -F "file=@/path/to/your/document.pdf"
```

### 2. Ask a question:
```bash
curl -X POST http://localhost:3000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the main topics covered in this document?",
    "top_k": 3
  }'
```

### 3. Search documents:
```bash
curl -X POST http://localhost:3000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "specific topic",
    "top_k": 5
  }'
```

## Configuration

### Environment Variables

Create a `.env` file in the root directory:

```env
PORT=3000
```

### Model Configuration

The application uses the following models by default:

- **Embeddings**: `Xenova/all-MiniLM-L6-v2` (384 dimensions)
- **LLM**: `Xenova/TinyLlama-1.1B-Chat-v1.0`

These can be modified in `src/app.js` if you want to use different models.

### Chunking Configuration

Default settings (in `src/app.js`):
- Chunk size: 800 characters
- Chunk overlap: 150 characters

These can be adjusted when initializing the `TextChunker` service.

## Project Structure

```
docuagen-express/
├── src/
│   ├── app.js                    # Main Express application
│   ├── models/
│   │   └── schemas.js            # Zod validation schemas
│   └── services/
│       ├── pdfProcessor.js       # PDF text extraction
│       ├── textChunker.js        # Text chunking logic
│       ├── embeddingsService.js  # Embeddings generation
│       ├── vectorStore.js        # ChromaDB operations
│       ├── llmService.js         # LLM inference
│       └── ragPipeline.js        # RAG orchestration
├── data/
│   ├── uploads/                  # Uploaded PDF files
│   └── chroma_db/                # ChromaDB persistent storage
├── package.json
├── .env.example
├── .gitignore
└── README.md
```

## Differences from Python Version

This Node.js/Express version maintains functional parity with the original Python FastAPI implementation, with the following key differences:

1. **Web Framework**: FastAPI → Express.js
2. **PDF Processing**: `pypdf` → `pdf-parse`
3. **Embeddings**: `sentence-transformers` → `@xenova/transformers`
4. **LLM**: `transformers` (PyTorch) → `@xenova/transformers` (ONNX)
5. **Validation**: Pydantic → Zod
6. **File Uploads**: `python-multipart` → `multer`

## Performance Considerations

- **First Run**: Models will be downloaded and cached (~1-2GB)
- **Memory**: Expect 1-3GB RAM usage depending on model size
- **CPU vs GPU**: Transformers.js runs on CPU; for GPU acceleration, consider the Python version
- **Chunking**: Larger chunk sizes = more context but slower processing
- **LLM Temperature**: Higher values (0.8-1.0) = more creative, lower (0.3-0.5) = more focused

## Troubleshooting

### Models not downloading
- Check your internet connection
- Ensure you have enough disk space
- Models are cached in `~/.cache/huggingface/` (Linux/Mac) or `%USERPROFILE%\.cache\huggingface\` (Windows)

### Out of memory errors
- Reduce chunk size or batch size
- Process fewer documents at once
- Consider increasing Node.js heap size: `node --max-old-space-size=4096 src/app.js`

### ChromaDB errors
- Delete `data/chroma_db/` and restart to reset the database
- Ensure the directory has write permissions

## Development

To modify or extend the application:

1. Services are modular and can be replaced independently
2. Add new routes in `src/app.js`
3. Validation schemas are in `src/models/schemas.js`
4. Each service is self-contained in `src/services/`

## License

ISC

## Credits

Converted from the original Python FastAPI implementation to Node.js/Express.
