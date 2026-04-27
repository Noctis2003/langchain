# LangChain RAG Pipeline with Web Scraper

A complete RAG (Retrieval-Augmented Generation) pipeline that combines Selenium web scraping, text standardization with pandas, LangChain, Google Generative AI, and Pinecone vector database.

## Project Structure

```
.
├── main.py                    # Core RAG pipeline (PDF + Standardization)
├── scraper.py                 # Selenium web scraper
├── integrated_pipeline.py      # Combined scraper + RAG pipeline
└── chroma_db/                 # ChromaDB storage (legacy)
```

## Features

### 1. **Web Scraping (scraper.py)**
- Selenium-based web scraper for loading and extracting content from websites
- Supports both basic scraping and dynamic content (with scrolling)
- Headless mode for efficiency
- Extracts clean text from HTML
- Returns LangChain Document objects

**Key Methods:**
- `scrape_url(url, wait_for_element)` - Scrape a single URL
- `scrape_multiple_urls(urls)` - Scrape multiple URLs
- `scrape_with_scrolling(url, scroll_count)` - Scrape with scrolling for lazy-loaded content

### 2. **Text Standardization (main.py)**
- Uses pandas for batch text processing
- Standardizes dates (MM/DD/YYYY → YYYY-MM-DD)
- Cleans whitespace and punctuation
- Normalizes quotation marks
- Removes duplicates and extra formatting

### 3. **RAG Pipeline**
- **Embedding**: Google Generative AI (Gemini) embeddings
- **Vector Store**: Pinecone for distributed vector search
- **LLM**: Google Generative AI (Gemini 2.5 Flash)
- **Framework**: LangChain with LCEL (LangChain Expression Language)

## Installation

1. **Clone/Setup Project**
```bash
cd c:\Users\ogera\Desktop\langchain
```

2. **Install Dependencies**
```bash
pip install selenium webdriver-manager langchain-pinecone pinecone-client pandas python-dotenv langchain-google-genai langchain-community
```

3. **Setup Environment Variables**
Create a `.env` file in the project root:
```
GOOGLE_API_KEY=your_google_api_key
PINECONE_API_KEY=your_pinecone_api_key
```

## Usage

### Option 1: Basic Web Scraper
```python
from scraper import SeleniumScraper

scraper = SeleniumScraper(headless=True, wait_time=10)

try:
    # Single URL
    doc = scraper.scrape_url("https://example.com")
    print(doc.page_content)
    
    # Multiple URLs
    docs = scraper.scrape_multiple_urls([
        "https://example.com",
        "https://python.org"
    ])
    
    # With scrolling (for dynamic content)
    doc = scraper.scrape_with_scrolling("https://example.com", scroll_count=5)
    
finally:
    scraper.close_driver()
```

### Option 2: Full Integrated Pipeline
```python
from integrated_pipeline import full_pipeline

urls = [
    "https://example.com",
    "https://python.org",
]

queries = [
    "What is the main topic?",
    "What are the key features?",
]

# Run complete pipeline: Scrape → Standardize → Embed → Store → Query
full_pipeline(urls, queries=queries, scroll=False)
```

### Option 3: Step-by-Step Control
```python
from integrated_pipeline import (
    scrape_and_process_websites,
    process_documents_to_pinecone,
    create_rag_chain,
    query_rag_chain
)

# Step 1: Scrape and standardize
urls = ["https://example.com"]
documents = scrape_and_process_websites(urls, standardize=True, scroll=False)

# Step 2: Process and store in Pinecone
vectorstore = process_documents_to_pinecone(documents)

# Step 3: Create RAG chain
chain = create_rag_chain(vectorstore)

# Step 4: Query
answer = query_rag_chain(chain, "What is this about?")
```

### Option 4: PDF Processing (Original)
```python
from main import run_rag_on_pdf

run_rag_on_pdf("your_file.pdf")
```

## Configuration

### Scraper Options
```python
scraper = SeleniumScraper(
    headless=True,      # Run without GUI
    wait_time=10        # Max wait for elements (seconds)
)
```

### Text Splitter
```python
chunk_size=1000         # Characters per chunk
chunk_overlap=100       # Overlap between chunks
```

### Retriever
```python
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}  # Retrieve top 3 results
)
```

## API Keys Required

1. **Google API Key** (Gemini)
   - Get from: https://ai.google.dev

2. **Pinecone API Key**
   - Get from: https://www.pinecone.io

## Pipeline Flow

```
Web URLs → Selenium Scraper → Clean HTML
    ↓
Documents → Pandas Standardization → Standardized Text
    ↓
Text → RecursiveCharacterSplitter → Chunks
    ↓
Chunks → Google Embeddings → Vectors
    ↓
Vectors → Pinecone VectorStore → Indexed Vectors
    ↓
User Query → Retriever → Top-K Results
    ↓
Results + Query → Prompt Template → LLM
    ↓
LLM Output → Streamed Response → User
```

## Advanced Features

### Waiting for Dynamic Content
```python
from selenium.webdriver.common.by import By

# Wait for specific element before scraping
doc = scraper.scrape_url(
    "https://example.com",
    wait_for_element=(By.ID, "main-content")
)
```

### Custom Text Standardization
Edit the `standardize_dates()` and `standardize_text()` functions in `main.py` to add custom rules.

### Custom Prompts
Modify the template in `integrated_pipeline.py`:
```python
template = """Your custom prompt here with {context} and {question}"""
```

## Troubleshooting

### ChromeDriver Issues
- Install `webdriver-manager`: `pip install webdriver-manager`
- It will automatically download the correct version

### Pinecone Connection Error
- Verify `PINECONE_API_KEY` in `.env`
- Check Pinecone index name and namespace settings

### Memory Issues with Large Documents
- Reduce `chunk_size` in the text splitter
- Scrape fewer URLs at once
- Clear Pinecone index between runs

### Slow Scraping
- Enable headless mode (already default)
- Disable images: `chrome_options.add_argument("--disable-images")`
- Reduce `scroll_count` for scrolling

## Example: Scraping News and Asking Questions

```python
from integrated_pipeline import full_pipeline

news_urls = [
    "https://news.example.com/article1",
    "https://news.example.com/article2",
]

questions = [
    "What are the main news stories?",
    "What events happened today?",
    "Who are the key people mentioned?",
]

full_pipeline(news_urls, queries=questions, scroll=True)
```

## Dependencies

- `selenium` - Web scraping
- `webdriver-manager` - ChromeDriver management
- `langchain` - LLM framework
- `langchain-pinecone` - Pinecone integration
- `langchain-google-genai` - Google Generative AI
- `pinecone-client` - Pinecone vector DB
- `pandas` - Data standardization
- `python-dotenv` - Environment variables

## License

MIT

## Support

For issues with:
- **Selenium**: Check Selenium docs
- **Pinecone**: Visit https://docs.pinecone.io
- **LangChain**: Visit https://python.langchain.com
