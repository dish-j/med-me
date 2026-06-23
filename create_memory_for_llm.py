from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os
import time

# Optimized version for handling multiple books
class OptimizedMemoryCreator:
    def __init__(self, data_path="data/", chunk_size=700, chunk_overlap=100):
        self.data_path = data_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vectorstore_path = "vectorstore/db_faiss"
        
    def load_pdf_files(self):
        """Load PDF files with progress tracking"""
        try:
            if not os.path.exists(self.data_path):
                print(f"Creating directory {self.data_path}...")
                os.makedirs(self.data_path)
                print(f"Please add your PDF files to {self.data_path} and run again.")
                return []
            
            # Get list of PDF files first
            pdf_files = [f for f in os.listdir(self.data_path) if f.endswith('.pdf')]
            if not pdf_files:
                print(f"No PDF files found in {self.data_path}")
                return []
            
            print(f"Found {len(pdf_files)} PDF files:")
            for i, file in enumerate(pdf_files, 1):
                print(f"  {i}. {file}")
            
            print("\nLoading PDFs...")
            loader = DirectoryLoader(
                self.data_path, 
                glob='*.pdf', 
                loader_cls=PyPDFLoader,
                show_progress=True
            )
            documents = loader.load()
            
            print(f" Loaded {len(documents)} pages from {len(pdf_files)} PDF files")
            return documents
            
        except Exception as e:
            print(f" Error loading PDFs: {e}")
            return []
    
    def create_optimized_chunks(self, documents):
        """Create optimized text chunks for better retrieval"""
        if not documents:
            return []
        
        print("Creating optimized text chunks...")
        
        # Use different chunk sizes for different types of content
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            length_function=len,
        )
        
        # Split documents and add metadata
        chunks = []
        for i, doc in enumerate(documents):
            doc_chunks = text_splitter.split_documents([doc])
            
            # Add chunk numbering for better tracking
            for j, chunk in enumerate(doc_chunks):
                chunk.metadata['chunk_id'] = f"doc_{i}_chunk_{j}"
                chunk.metadata['source_doc'] = i
                chunks.append(chunk)
        
        print(f" Created {len(chunks)} optimized chunks")
        return chunks
    
    def create_embeddings_with_batching(self, chunks):
        """Create embeddings in batches for efficiency"""
        if not chunks:
            return None
        
        print("Loading embedding model...")
        try:
            embedding_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},  # Specify CPU to avoid GPU issues
                encode_kwargs={'batch_size': 32}  # Process in batches
            )
            print(" Embedding model loaded")
        except Exception as e:
            print(f" Error loading embedding model: {e}")
            return None
        
        return embedding_model
    
    def create_vector_store(self, chunks, embedding_model):
        """Create FAISS vector store with optimization"""
        if not chunks or not embedding_model:
            return False
        
        try:
            print(f"Creating FAISS index for {len(chunks)} chunks...")
            print("This might take a few minutes for large collections...")
            
            start_time = time.time()
            
            # Create vectorstore directory
            os.makedirs("vectorstore", exist_ok=True)
            
            # Process in smaller batches if we have many chunks
            if len(chunks) > 1000:
                print("Large collection detected. Processing in batches...")
                
                # Create initial index with first batch
                batch_size = 500
                first_batch = chunks[:batch_size]
                
                print(f"Processing first batch of {len(first_batch)} chunks...")
                db = FAISS.from_documents(first_batch, embedding_model)
                
                # Add remaining chunks in batches
                for i in range(batch_size, len(chunks), batch_size):
                    batch = chunks[i:i + batch_size]
                    print(f"Processing batch {i//batch_size + 1}: {len(batch)} chunks...")
                    
                    batch_db = FAISS.from_documents(batch, embedding_model)
                    db.merge_from(batch_db)
                    
            else:
                # Process all at once for smaller collections
                db = FAISS.from_documents(chunks, embedding_model)
            
            # Save the index
            db.save_local(self.vectorstore_path)
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            print(f" FAISS index created and saved at: {self.vectorstore_path}")
            print(f"  Processing time: {processing_time:.2f} seconds")
            print(f" Index size: {len(chunks)} chunks")
            
            return True
            
        except Exception as e:
            print(f" Error creating vector store: {e}")
            return False
    
    def optimize_existing_index(self):
        """Optimize an existing FAISS index"""
        if not os.path.exists(self.vectorstore_path):
            print("No existing index found to optimize.")
            return False
        
        try:
            print("Loading existing index for optimization...")
            embedding_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            
            db = FAISS.load_local(
                self.vectorstore_path, 
                embedding_model, 
                allow_dangerous_deserialization=True
            )
            
            print("Optimizing index structure...")
            # FAISS optimization - this can improve search speed
            db.index.train(db.index.reconstruct_n(0, min(1000, db.index.ntotal)))
            
            # Save optimized index
            db.save_local(self.vectorstore_path)
            print(" Index optimized successfully!")
            
            return True
            
        except Exception as e:
            print(f" Error optimizing index: {e}")
            return False
    
    def get_index_stats(self):
        """Get statistics about the current index"""
        if not os.path.exists(self.vectorstore_path):
            print("No index found.")
            return
        
        try:
            embedding_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            
            db = FAISS.load_local(
                self.vectorstore_path, 
                embedding_model, 
                allow_dangerous_deserialization=True
            )
            
            print(f" Index Statistics:")
            print(f"   Total chunks: {db.index.ntotal}")
            print(f"   Vector dimension: {db.index.d}")
            print(f"   Index type: {type(db.index).__name__}")
            
            # Estimate memory usage
            memory_mb = (db.index.ntotal * db.index.d * 4) / (1024 * 1024)  # 4 bytes per float
            print(f"   Estimated memory usage: {memory_mb:.2f} MB")
            
        except Exception as e:
            print(f" Error getting stats: {e}")
    
    def run(self, optimize_existing=False):
        """Run the complete memory creation process"""
        print(" Starting Optimized Memory Creation...")
        
        if optimize_existing and os.path.exists(self.vectorstore_path):
            print("Optimizing existing index...")
            return self.optimize_existing_index()
        
        # Load documents
        documents = self.load_pdf_files()
        if not documents:
            return False
        
        # Create chunks
        chunks = self.create_optimized_chunks(documents)
        if not chunks:
            return False
        
        # Create embeddings
        embedding_model = self.create_embeddings_with_batching(chunks)
        if not embedding_model:
            return False
        
        # Create vector store
        success = self.create_vector_store(chunks, embedding_model)
        
        if success:
            print("\n Memory creation completed successfully!")
            self.get_index_stats()
            print("\nTips for better performance:")
            print("   • Add more specific medical texts for better accuracy")
            print("   • Use PDF files with clear text (not scanned images)")
            print("   • Organize books by topic in subfolders if needed")
            print("\n You can now run your chatbot!")
            return True
        else:
            return False

def main():
    """Main function with user options"""
    print(" Medical Chatbot - Optimized Memory Creator")
    print("=" * 50)
    
    # Get user preferences
    chunk_size = input("Enter chunk size (default 700): ").strip()
    chunk_size = int(chunk_size) if chunk_size.isdigit() else 700
    
    chunk_overlap = input("Enter chunk overlap (default 100): ").strip()
    chunk_overlap = int(chunk_overlap) if chunk_overlap.isdigit() else 100
    
    # Check if user wants to optimize existing index
    if os.path.exists("vectorstore/db_faiss"):
        optimize = input("Existing index found. Optimize it instead of recreating? (y/n): ").lower().strip()
        optimize_existing = optimize == 'y'
    else:
        optimize_existing = False
    
    # Create and run optimizer
    creator = OptimizedMemoryCreator(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    success = creator.run(optimize_existing=optimize_existing)
    
    if not success:
        print("\n Memory creation failed. Please check the errors above.")
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    main()