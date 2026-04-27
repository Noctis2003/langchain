import os
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from langchain_core.documents import Document
import time
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SeleniumScraper:
    """Selenium-based web scraper for loading and extracting content from websites"""
    
    def __init__(self, headless=True, wait_time=10):
        """
        Initialize the Selenium scraper
        
        Args:
            headless (bool): Run browser in headless mode (no GUI)
            wait_time (int): Max wait time for page elements to load (seconds)
        """
        self.headless = headless
        self.wait_time = wait_time
        self.driver = None
    
    def initialize_driver(self):
        """Initialize Chrome WebDriver with appropriate options"""
        chrome_options = Options()
        
        if self.headless:
            chrome_options.add_argument("--headless")
        
        # Disable various unneeded features to speed up loading
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-gpu")
        chrome_options.add_argument("--disable-images")  # Don't load images
        chrome_options.add_argument("--disable-javascript")  # Optional: disable JS for faster loading
        
        # Set a user agent to avoid blocking
        chrome_options.add_argument(
            "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        )
        
        try:
            self.driver = webdriver.Chrome(options=chrome_options)
            logger.info("Chrome WebDriver initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize WebDriver: {e}")
            raise
    
    def close_driver(self):
        """Close the WebDriver"""
        if self.driver:
            self.driver.quit()
            logger.info("WebDriver closed")
    
    def scrape_url(self, url, wait_for_element=None):
        """
        Scrape content from a single URL
        
        Args:
            url (str): The URL to scrape
            wait_for_element (tuple): Optional (By, selector) to wait for element before extracting
        
        Returns:
            Document: LangChain Document object with page content
        """
        if not self.driver:
            self.initialize_driver()
        
        try:
            logger.info(f"Loading URL: {url}")
            self.driver.get(url)
            
            # Wait for page to load
            if wait_for_element:
                try:
                    WebDriverWait(self.driver, self.wait_time).until(
                        EC.presence_of_element_located(wait_for_element)
                    )
                    logger.info(f"Element loaded: {wait_for_element}")
                except TimeoutException:
                    logger.warning(f"Timeout waiting for element: {wait_for_element}")
            else:
                # Default wait for body to load
                time.sleep(2)
            
            # Extract text content
            content = self._extract_text()
            
            # Create Document object
            doc = Document(
                page_content=content,
                metadata={
                    "source": url,
                    "type": "web_scrape"
                }
            )
            
            logger.info(f"Successfully scraped {len(content)} characters from {url}")
            return doc
            
        except Exception as e:
            logger.error(f"Error scraping {url}: {e}")
            return None
    
    def scrape_multiple_urls(self, urls, wait_for_element=None):
        """
        Scrape content from multiple URLs
        
        Args:
            urls (list): List of URLs to scrape
            wait_for_element (tuple): Optional (By, selector) to wait for element
        
        Returns:
            list: List of Document objects
        """
        documents = []
        
        for url in urls:
            doc = self.scrape_url(url, wait_for_element)
            if doc:
                documents.append(doc)
            
            # Be polite - add delay between requests
            time.sleep(1)
        
        return documents
    
    def _extract_text(self):
        """Extract and clean text from the current page"""
        try:
            # Remove script and style elements
            script_tags = self.driver.find_elements(By.TAG_NAME, "script")
            for script in script_tags:
                self.driver.execute_script("""
                    const element = arguments[0];
                    element.parentNode.removeChild(element);
                """, script)
            
            # Remove style tags
            style_tags = self.driver.find_elements(By.TAG_NAME, "style")
            for style in style_tags:
                self.driver.execute_script("""
                    const element = arguments[0];
                    element.parentNode.removeChild(element);
                """, style)
            
            # Extract text from body
            body = self.driver.find_element(By.TAG_NAME, "body")
            text = body.text
            
            # Clean up whitespace
            text = " ".join(text.split())
            
            return text
            
        except Exception as e:
            logger.error(f"Error extracting text: {e}")
            return ""
    
    def scrape_with_scrolling(self, url, scroll_count=3, wait_for_element=None):
        """
        Scrape content from URL with scrolling for lazy-loaded content
        
        Args:
            url (str): The URL to scrape
            scroll_count (int): Number of times to scroll
            wait_for_element (tuple): Optional (By, selector) to wait for element
        
        Returns:
            Document: LangChain Document object
        """
        if not self.driver:
            self.initialize_driver()
        
        try:
            logger.info(f"Loading URL with scrolling: {url}")
            self.driver.get(url)
            
            if wait_for_element:
                WebDriverWait(self.driver, self.wait_time).until(
                    EC.presence_of_element_located(wait_for_element)
                )
            else:
                time.sleep(2)
            
            # Scroll to load lazy-loaded content
            for i in range(scroll_count):
                self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                time.sleep(1)
                logger.info(f"Scrolled {i+1}/{scroll_count}")
            
            # Scroll back to top
            self.driver.execute_script("window.scrollTo(0, 0);")
            
            # Extract content
            content = self._extract_text()
            
            doc = Document(
                page_content=content,
                metadata={
                    "source": url,
                    "type": "web_scrape_scrolled"
                }
            )
            
            logger.info(f"Successfully scraped (with scrolling) {len(content)} characters from {url}")
            return doc
            
        except Exception as e:
            logger.error(f"Error scraping with scrolling {url}: {e}")
            return None


def demo_scraper():
    """Demo function showing how to use the scraper"""
    
    # Example URLs to scrape
    urls = [
        "https://example.com",
        "https://www.python.org",
    ]
    
    # Initialize scraper
    scraper = SeleniumScraper(headless=True, wait_time=10)
    
    try:
        # Scrape multiple URLs
        print("Scraping URLs...")
        documents = scraper.scrape_multiple_urls(urls)
        
        # Display results
        for doc in documents:
            if doc:
                print(f"\n{'='*60}")
                print(f"Source: {doc.metadata['source']}")
                print(f"Content length: {len(doc.page_content)} characters")
                print(f"Preview: {doc.page_content[:200]}...")
        
    finally:
        scraper.close_driver()


if __name__ == "__main__":
    demo_scraper()
