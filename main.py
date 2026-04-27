import os
import pandas as pd
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

# ------------------ LOAD ENV VARIABLES ------------------
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

PINECONE_INDEX_NAME = "langchain-index"
PINECONE_NAMESPACE = "default"


def run_rag_on_pdf(pdf_path):
    # ------------------ STEP 1: LOAD PDF ------------------
    print("Loading PDF...")
    loader = PyPDFLoader(pdf_path)
    data = loader.load()

    # ------------------ STEP 2: SPLIT TEXT ------------------
    print("Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(data)

    # ------------------ STEP 3: USE PANDAS ------------------
    print("Processing with pandas...")

    df = pd.DataFrame([{
        "text": doc.page_content,
        "page": doc.metadata.get("page", 0)
    } for doc in chunks])

    # Clean text
    df["text"] = df["text"].str.replace("\n", " ", regex=False)
    df["text"] = df["text"].str.strip()

    # Remove empty rows
    df = df[df["text"] != ""]

    # Add analytics (INTERVIEW BONUS)
    df["length"] = df["text"].apply(len)

    print("\nChunk Statistics:")
    print(df["length"].describe())

    # ------------------ STEP 4: CONVERT BACK ------------------
    cleaned_docs = [
        Document(
            page_content=row["text"],
            metadata={"page": row["page"]}
        )
        for _, row in df.iterrows()
    ]

    # ------------------ STEP 5: EMBEDDINGS ------------------
    print("Generating embeddings...")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    vectorstore = PineconeVectorStore.from_documents(
        documents=cleaned_docs,
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME,
        namespace=PINECONE_NAMESPACE
    )

    # ------------------ STEP 6: LLM + RETRIEVER ------------------
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    template = """
Answer the question based only on the context below:

Context:
{context}

Question:
{question}
"""

    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    # ------------------ STEP 7: QUERY LOOP ------------------
    print("\nRAG system ready! Type 'exit' to quit.\n")

    while True:
        query = input("Ask a question: ")

        if query.lower() == "exit":
            break

        print("\nAnswer:\n", end="", flush=True)

        for chunk in chain.stream(query):
            print(chunk.content, end="", flush=True)

        print("\n" + "-" * 50)


# ------------------ RUN ------------------
if __name__ == "__main__":
    run_rag_on_pdf("your_pdf_file.pdf")