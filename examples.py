"""
Utility functions and example scripts for the LangChain RAG + Scraper pipeline
"""

from scraper import SeleniumScraper
from integrated_pipeline import full_pipeline, scrape_and_process_websites
import json


def simple_scrape_demo(urls):
    """Simple demo to scrape URLs and see the content"""
    print("Simple Web Scraper Demo")
    print("=" * 60)
    
    scraper = SeleniumScraper(headless=True)
    
    try:
        for url in urls:
            print(f"\nScraping: {url}")
            doc = scraper.scrape_url(url)
            if doc:
                print(f"Content length: {len(doc.page_content)} characters")
                print(f"Preview: {doc.page_content[:200]}...\n")
    finally:
        scraper.close_driver()


def news_scraper_example():
    """Example: Scrape news websites and ask questions"""
    print("News Scraper + RAG Example")
    print("=" * 60)
    
    urls = [
        "https://news.ycombinator.com",  # Tech news
        "https://example.com",            # Replace with actual news site
    ]
    
    questions = [
        "What are the main topics discussed?",
        "What companies are mentioned?",
        "What are the trending topics?",
    ]
    
    full_pipeline(urls, queries=questions, scroll=False)


def product_research_example():
    """Example: Scrape product pages and compare"""
    print("Product Research Example")
    print("=" * 60)
    
    product_urls = [
        "https://example.com/product1",
        "https://example.com/product2",
        "https://example.com/product3",
    ]
    
    questions = [
        "What are the main features of each product?",
        "How do the prices compare?",
        "What are the customer reviews saying?",
        "What are the key differences?",
    ]
    
    full_pipeline(product_urls, queries=questions, scroll=True)


def documentation_scraper_example():
    """Example: Scrape documentation and create searchable knowledge base"""
    print("Documentation Scraper Example")
    print("=" * 60)
    
    doc_urls = [
        "https://docs.python.org/3/library/",
        "https://example.com/docs",
    ]
    
    questions = [
        "What are the main topics covered?",
        "How do I get started?",
        "What are the best practices?",
        "How do I troubleshoot common issues?",
    ]
    
    full_pipeline(doc_urls, queries=questions, scroll=False)


def batch_scrape_and_export(urls, output_file="scraped_data.json"):
    """
    Scrape multiple URLs and export to JSON
    
    Args:
        urls (list): List of URLs to scrape
        output_file (str): Output JSON file path
    """
    print(f"Batch Scraping {len(urls)} URLs...")
    print("=" * 60)
    
    documents = scrape_and_process_websites(urls, standardize=True, scroll=False)
    
    # Convert to dict for JSON export
    data = []
    for doc in documents:
        data.append({
            "source": doc.metadata.get("source"),
            "type": doc.metadata.get("type"),
            "content_length": len(doc.page_content),
            "content": doc.page_content[:1000] + "..." if len(doc.page_content) > 1000 else doc.page_content
        })
    
    # Export to JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"\nExported {len(data)} documents to {output_file}")
    return data


def scrape_with_custom_wait(urls, element_selectors):
    """
    Scrape URLs waiting for specific elements to load
    
    Args:
        urls (list): List of URLs
        element_selectors (list): List of (By, selector) tuples for each URL
    
    Example:
        from selenium.webdriver.common.by import By
        
        urls = ["https://example.com/page1", "https://example.com/page2"]
        selectors = [
            (By.ID, "main-content"),
            (By.CLASS_NAME, "article-body")
        ]
        
        docs = scrape_with_custom_wait(urls, selectors)
    """
    scraper = SeleniumScraper(headless=True, wait_time=15)
    documents = []
    
    try:
        for url, selector in zip(urls, element_selectors):
            print(f"Scraping {url} waiting for {selector}...")
            doc = scraper.scrape_url(url, wait_for_element=selector)
            if doc:
                documents.append(doc)
    finally:
        scraper.close_driver()
    
    return documents


def quick_start(urls):
    """Quick start function - minimal configuration needed"""
    print("Quick Start Pipeline")
    print("=" * 60)
    print(f"Scraping {len(urls)} URLs...\n")
    
    # Use default settings
    full_pipeline(urls, queries=[
        "What is the main topic?",
        "Summarize the key points"
    ], scroll=False)


# ============================================================================
# PRE-BUILT EXAMPLE PIPELINES
# ============================================================================

EXAMPLE_PIPELINES = {
    "news": {
        "description": "Scrape tech news and analyze",
        "urls": [
            "https://news.ycombinator.com",
        ],
        "queries": [
            "What are the top stories?",
            "What technologies are trending?",
        ]
    },
    "documentation": {
        "description": "Create searchable knowledge base from docs",
        "urls": [
            "https://python.langchain.com/docs/",
        ],
        "queries": [
            "What are the core concepts?",
            "How do I get started?",
            "What are common use cases?",
        ]
    },
    "research": {
        "description": "Gather info from multiple sources",
        "urls": [
            "https://example.com/article1",
            "https://example.com/article2",
        ],
        "queries": [
            "What are the main findings?",
            "What are the conclusions?",
        ]
    }
}


def run_example(example_name):
    """Run a pre-built example pipeline"""
    if example_name not in EXAMPLE_PIPELINES:
        print(f"Available examples: {', '.join(EXAMPLE_PIPELINES.keys())}")
        return
    
    example = EXAMPLE_PIPELINES[example_name]
    print(f"\nRunning: {example['description']}")
    print("=" * 60)
    
    full_pipeline(
        urls=example["urls"],
        queries=example["queries"],
        scroll=False
    )


if __name__ == "__main__":
    # ============================================================================
    # QUICK START OPTIONS
    # ============================================================================
    
    # Option 1: Simple scrape
    # simple_scrape_demo(["https://example.com"])
    
    # Option 2: Full pipeline with default questions
    # quick_start(["https://example.com", "https://python.org"])
    
    # Option 3: Run pre-built example
    # run_example("news")
    # run_example("documentation")
    # run_example("research")
    
    # Option 4: Batch scrape and export to JSON
    # batch_scrape_and_export(["https://example.com", "https://python.org"])
    
    # Option 5: Custom wait for elements
    # from selenium.webdriver.common.by import By
    # docs = scrape_with_custom_wait(
    #     ["https://example.com"],
    #     [(By.ID, "main-content")]
    # )
    
    print("Utility functions and examples loaded!")
    print("\nAvailable functions:")
    print("- simple_scrape_demo(urls)")
    print("- quick_start(urls)")
    print("- run_example(example_name)")
    print("- batch_scrape_and_export(urls, output_file)")
    print("- scrape_with_custom_wait(urls, element_selectors)")
    print("\nAvailable examples:")
    for name in EXAMPLE_PIPELINES.keys():
        print(f"  - {name}")
