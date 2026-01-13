const fs = require('fs').promises;
const fsSync = require('fs');
const path = require('path');
const pdfParse = require('pdf-parse');

/**
 * Handle PDF text extraction
 */
class PDFProcessor {
  constructor(uploadDir = './data/uploads') {
    this.uploadDir = uploadDir;
    // Create upload directory if it doesn't exist
    if (!fsSync.existsSync(uploadDir)) {
      fsSync.mkdirSync(uploadDir, { recursive: true });
    }
  }

  /**
   * Extract text from PDF file
   * @param {string} pdfPath - Path to the PDF file
   * @returns {Promise<Array<{page: number, content: string}>>} List of objects with page number and text content
   */
  async extractText(pdfPath) {
    try {
      const dataBuffer = await fs.readFile(pdfPath);
      const data = await pdfParse(dataBuffer);

      const pagesContent = [];

      // pdf-parse doesn't split by pages by default, so we need to use a workaround
      // or handle it differently. For now, we'll use the whole text as one page
      // If you need per-page extraction, consider using pdf-lib or pdfjs-dist

      // Simple approach: split by page breaks (form feed character)
      const pages = data.text.split('\f');

      pages.forEach((pageText, index) => {
        const trimmedText = pageText.trim();
        if (trimmedText) {
          pagesContent.push({
            page: index + 1,
            content: trimmedText
          });
        }
      });

      // If no pages were found (no form feed), use the entire text as one page
      if (pagesContent.length === 0 && data.text.trim()) {
        pagesContent.push({
          page: 1,
          content: data.text.trim()
        });
      }

      return pagesContent;
    } catch (error) {
      throw new Error(`Error extracting text from PDF: ${error.message}`);
    }
  }

  /**
   * Save uploaded file to disk
   * @param {Buffer} fileContent - File content as buffer
   * @param {string} filename - Name of the file
   * @returns {Promise<string>} Path where file was saved
   */
  async saveUploadedFile(fileContent, filename) {
    const filePath = path.join(this.uploadDir, filename);
    await fs.writeFile(filePath, fileContent);
    return filePath;
  }

  /**
   * Get basic info about the PDF
   * @param {string} pdfPath - Path to the PDF file
   * @returns {Promise<{num_pages: number, metadata: object, file_size: number}>} Dictionary with PDF metadata
   */
  async getPdfInfo(pdfPath) {
    try {
      const dataBuffer = await fs.readFile(pdfPath);
      const data = await pdfParse(dataBuffer);
      const stats = await fs.stat(pdfPath);

      return {
        num_pages: data.numpages,
        metadata: data.info || {},
        file_size: stats.size
      };
    } catch (error) {
      throw new Error(`Error getting PDF info: ${error.message}`);
    }
  }
}

module.exports = PDFProcessor;
