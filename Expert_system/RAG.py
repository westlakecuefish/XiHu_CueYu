import os
import hashlib
import pickle
from openai import OpenAI
from langchain_community.document_loaders import WebBaseLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

def create_rag_from_file(file_path, query, api_key=None, base_url=None):
    """
    Retrieve relevant information from a single file
    
    Parameters:
        file_path (str): File path
        query (str): Query question
        api_key (str): API key
        base_url (str): API base URL
    """
    if not api_key or not base_url:
        raise ValueError("Please provide API key and base_url")
    
    # 1. Load document based on file type
    if file_path.startswith(('http://', 'https://')):
        # Web URL
        loader = WebBaseLoader(file_path)
    elif file_path.endswith('.pdf'):
        # Local PDF file
        loader = PyPDFLoader(file_path)
    else:
        # Default to text file
        loader = TextLoader(file_path)
    
    documents = loader.load()
    
    # 2. Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    # 3. Create embeddings and vector store
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large",
        openai_api_key=api_key,
        openai_api_base=base_url
    )
    
    # 4. Create vector database from documents using Chroma instead of FAISS
    db = Chroma.from_documents(chunks, embeddings)
    
    # 5. Retrieve relevant documents based on query
    retriever = db.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(query)
    
    # 6. Format retrieved context
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    return context

def create_rag_from_multiple_files(file_paths, query, persist_directory="chroma_db", api_key=None, base_url=None):
    """
    Retrieve relevant information from multiple PDF files (with vector database persistence)
    
    Parameters:
        file_paths (list): PDF file path list
        query (str): Query question
        persist_directory (str): Persistence directory
        api_key (str): API key
        base_url (str): API base URL
        
    Returns:
        context (str): Retrieved relevant context
    """
    if not api_key or not base_url:
        raise ValueError("Please provide API key and base_url")
    # Create persistence directory
    os.makedirs(persist_directory, exist_ok=True)
    
    # Create file list hash (for determining whether to reload)
    files_hash = hashlib.md5("|".join(sorted(file_paths)).encode()).hexdigest()
    cache_file = os.path.join(persist_directory, f"chunks_cache_{files_hash}.pkl")
    db_path = os.path.join(persist_directory, f"chroma_db_{files_hash}")
    
    # Check if documents need to be reloaded
    if os.path.exists(db_path):
        print(f"📦 Loading vector database from cache: {db_path}")
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-large",
            openai_api_key=api_key,
            openai_api_base=base_url
        )
        db = Chroma(persist_directory=db_path, embedding_function=embeddings)
    else:
        print("🔄 First time loading documents, building vector database...")
        all_chunks = []
        
        # Process each PDF file
        for file_path in file_paths:
            if file_path.endswith('.pdf'):
                print(f"  📄 Loading: {os.path.basename(file_path)}")
                loader = PyPDFLoader(file_path)
                documents = loader.load()
                
                # Split documents
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = text_splitter.split_documents(documents)
                all_chunks.extend(chunks)
                print(f"    Split into {len(chunks)} document chunks")
        
        if not all_chunks:
            print("⚠️ No document chunks found")
            return ""
        
        # Save document chunks to cache
        with open(cache_file, 'wb') as f:
            pickle.dump(all_chunks, f)
        
        # Create embeddings and vector store
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-large",
            openai_api_key=api_key,
            openai_api_base=base_url
        )
        
        # Create vector database and persist
        db = Chroma.from_documents(
            documents=all_chunks, 
            embedding=embeddings,
            persist_directory=db_path
        )
        db.persist()
        print(f"✅ Vector database saved to: {db_path}")
    
    # Retrieve relevant documents
    retriever = db.as_retriever(search_kwargs={"k": 5})  # Increase retrieval count
    relevant_docs = retriever.invoke(query)
    
    # Format retrieved context
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    return context

if __name__ == "__main__":
    # Example: Need to set API configuration
    api_key = "your-api-key-here"  # Please replace with your API key
    base_url = "https://your-api-url/v1/"  # Please replace with your API URL
    
    # Define PV technical material PDF file paths
    pdf_files = [
        # Please enter your PDF file paths here
        # r"D:\path\to\file1.pdf",
        # r"D:\path\to\file2.pdf"
    ]
    
    if not pdf_files:
        print("⚠️ Please set PDF file paths first")
    else:
        user_query = "PV components have hot spot faults, how should they be repaired?"  # Example query
        
        # Retrieve relevant information from multiple PDF files
        print("Retrieving relevant information from PV technical material library...")
        context = create_rag_from_multiple_files(pdf_files, user_query, api_key=api_key, base_url=base_url)
        print("Successfully retrieved relevant context!")
        
        # Create system message
        system_message = """You are a professional PV system fault diagnosis expert with rich maintenance experience. Please provide accurate and practical maintenance recommendations and solutions based on detection results and relevant technical materials."""
        
        if context:
            system_message += f"\n\nThe following is relevant information retrieved from technical materials:\n{context}"
        
        # Call large language model
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers={"x-foo": "true"}
        )
        stream = client.chat.completions.create(
            model="gpt-4.1-nano",  # Please modify model name according to your needs
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": [{"type": "text", "text": user_query}]}
            ],
            stream=True
        )
        
        # Output response
        print("\nAI Expert Recommendations:")
        for chunk in stream:
            if chunk.choices and len(chunk.choices) > 0:
                if chunk.choices[0].delta and hasattr(chunk.choices[0].delta, 'content'):
                    if chunk.choices[0].delta.content:
                        print(chunk.choices[0].delta.content, end="", flush=True)
        print()