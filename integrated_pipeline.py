"""
Integrated pipeline combining Selenium web scraper with RAG and LangChain
"""

import os
import pandas as pd
import re
from datetime import datetime
from dotenv import load_dotenv
from scraper import SeleniumScraper
from main import (
    run_rag_on_pdf,
    standardize_text_with_pandas,
)

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

# Load environment variables
load_dotenv()

PINECONE_INDEX_NAME = "langchain-index"
PINECONE_NAMESPACE = "default"


def scrape_and_process_websites(urls, standardize=True, scroll=False):
    """
    Scrape websites and prepare them for RAG pipeline
    
    Args:
        urls (list): List of URLs to scrape
        standardize (bool): Whether to standardize text with pandas
        scroll (bool): Whether to scroll for lazy-loaded content
    
    Returns:
        list: List of processed Document objects
    """
    print(f"\n{'='*60}")
    print("STEP 1: Web Scraping")
    print(f"{'='*60}\n")
    
    scraper = SeleniumScraper(headless=True, wait_time=10)
    documents = []
    
    try:
        if scroll:
            print("Scraping with scrolling for dynamic content...")
            for url in urls:
                doc = scraper.scrape_with_scrolling(url, scroll_count=3)
                if doc:
                    documents.append(doc)
        else:
            print(f"Scraping {len(urls)} URLs...")
            documents = scraper.scrape_multiple_urls(urls)
    
    finally:
        scraper.close_driver()
    
    if not documents:
        print("No documents scraped!")
        return []
    
    print(f"Successfully scraped {len(documents)} pages")
    
    # Standardize text if requested
    if standardize:
        print(f"\n{'='*60}")
        print("STEP 2: Text Standardization")
        print(f"{'='*60}\n")
        
        documents = standardize_text_with_pandas(documents)
        print("Text standardization complete")
    
    return documents


def process_documents_to_pinecone(documents):
    """
    Process documents and store them in Pinecone
    
    Args:
        documents (list): List of Document objects
    """
    print(f"\n{'='*60}")
    print("STEP 3: Text Splitting")
    print(f"{'='*60}\n")
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    
    print(f"\n{'='*60}")
    print("STEP 4: Vectorization and Pinecone Storage")
    print(f"{'='*60}\n")
    
    # Generate embeddings and store in Pinecone
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    vectorstore = PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME,
        namespace=PINECONE_NAMESPACE
    )
    
    print(f"Stored {len(chunks)} chunks in Pinecone")
    return vectorstore


def create_rag_chain(vectorstore):
    """
    Create a RAG chain for querying
    
    Args:
        vectorstore: Pinecone vectorstore
    
    Returns:
        chain: LCEL chain for RAG
    """
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    template = """Answer the question based on the following context:

{context}

Question: {question}

Provide a clear and concise answer."""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
    )
    
    return chain


def query_rag_chain(chain, question):
    """
    Query the RAG chain
    
    Args:
        chain: RAG chain
        question (str): Question to ask
    
    Returns:
        str: Answer from the chain
    """
    print(f"\nQuestion: {question}\n")
    print("Answer: ", end="", flush=True)
    
    response = ""
    for chunk in chain.stream(question):
        print(chunk.content, end="", flush=True)
        response += chunk.content
    print("\n")
    
    return response


def full_pipeline(urls, queries=None, scroll=False):
    """
    Full pipeline: Scrape -> Standardize -> Split -> Embed -> Store -> Query
    
    Args:
        urls (list): List of URLs to scrape
        queries (list): List of questions to ask (optional)
        scroll (bool): Whether to scroll for dynamic content
    """
    print("\n" + "="*60)
    print("WEB SCRAPER + RAG PIPELINE")
    print("="*60)
    
    # Step 1-2: Scrape and standardize
    documents = scrape_and_process_websites(urls, standardize=True, scroll=scroll)
    
    if not documents:
        print("Pipeline failed: No documents to process")
        return
    
    # Step 3-4: Process and store
    vectorstore = process_documents_to_pinecone(documents)
    
    # Step 5: Create RAG chain
    print(f"\n{'='*60}")
    print("STEP 5: RAG Chain Setup")
    print(f"{'='*60}\n")
    
    chain = create_rag_chain(vectorstore)
    print("RAG chain created successfully")
    
    # Step 6: Query if provided
    if queries:
        print(f"\n{'='*60}")
        print("STEP 6: Querying")
        print(f"{'='*60}")
        
        for query in queries:
            query_rag_chain(chain, query)
    
    print("\n" + "="*60)
    print("Pipeline Complete!")
    print("="*60 + "\n")


if __name__ == "__main__":
    # Example usage
    urls = [
        "https://example.com",
        "https://www.python.org",
    ]
    
    queries = [
        "What is the main topic of these websites?",
        "What are the key features mentioned?",
    ]
    
    # Run the full pipeline
    full_pipeline(urls, queries=queries, scroll=False)
