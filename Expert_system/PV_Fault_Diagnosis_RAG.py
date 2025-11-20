"""
PV Fault Diagnosis RAG Enhancement System
Combines Document Retrieval Augmented Generation (RAG) and Large Language Model
"""

from RAG import create_rag_from_multiple_files
from LLM import query_qianfan
import os
import hashlib

class PVFaultDiagnosisRAG:
    """PV Fault Diagnosis RAG Enhancement Class"""
    
    def __init__(self, pdf_files=None, persist_directory="chroma_db", api_key=None, base_url=None):
        """
        Initialize PV fault diagnosis system
        
        Parameters:
            pdf_files (list): PDF file path list for building knowledge base
            persist_directory (str): Vector database persistence directory
            api_key (str): API key
            base_url (str): API base URL
        """
        self.pdf_files = pdf_files if pdf_files else []
        self.knowledge_base_ready = False
        self.persist_directory = persist_directory
        self.api_key = api_key
        self.base_url = base_url
        
    def set_knowledge_base(self, pdf_files):
        """
        Set knowledge base files
        
        Parameters:
            pdf_files (list): PDF file path list
        """
        self.pdf_files = pdf_files
        print(f"✅ Set {len(pdf_files)} knowledge base files")
    
    def get_cache_status(self):
        """
        Check vector database cache status
        
        Returns:
            dict: Cache status information
        """
        
        if not self.pdf_files:
            return {"status": "no_files", "message": "Knowledge base files not set"}
        
        files_hash = hashlib.md5("|".join(sorted(self.pdf_files)).encode()).hexdigest()
        db_path = os.path.join(self.persist_directory, f"chroma_db_{files_hash}")
        
        if os.path.exists(db_path):
            return {
                "status": "cached",
                "message": "Vector database cached",
                "path": db_path,
                "exists": True
            }
        else:
            return {
                "status": "not_cached",
                "message": "Vector database not cached, will build on first run",
                "path": db_path,
                "exists": False
            }
    
    def diagnose_with_rag(self, query, use_rag=True, model="gpt-5-pro"):
        """
        Perform PV fault diagnosis using RAG enhancement
        
        Parameters:
            query (str): User query question
            use_rag (bool): Whether to use RAG retrieval enhancement
            model (str): Model name to use
            
        Returns:
            str: Diagnosis result
        """
        if not self.api_key or not self.base_url:
            raise ValueError("Please set API key and base_url first")
        
        context = None
        
        if use_rag and self.pdf_files:
            print("🔍 Retrieving relevant information from knowledge base...")
            try:
                context = create_rag_from_multiple_files(
                    self.pdf_files, 
                    query, 
                    persist_directory=self.persist_directory,
                    api_key=self.api_key,
                    base_url=self.base_url
                )
                print("✅ Successfully retrieved relevant context")
            except Exception as e:
                print(f"⚠️ Error occurred during retrieval: {e}")
                context = None
        
        # Call LLM for diagnosis
        print("🤖 Calling expert system for diagnosis analysis...")
        response = query_qianfan(query, model=model, context=context, api_key=self.api_key, base_url=self.base_url)
        
        return response
    
    def diagnose_batch(self, queries, use_rag=True, model="gpt-5-mini"):
        """
        Batch diagnose multiple questions
        
        Parameters:
            queries (list): Question list
            use_rag (bool): Whether to use RAG
            model (str): Model to use
            
        Returns:
            dict: {question: diagnosis result}
        """
        results = {}
        for i, query in enumerate(queries, 1):
            print(f"\n{'='*60}")
            print(f"Question {i}/{len(queries)}: {query}")
            print(f"{'='*60}")
            
            result = self.diagnose_with_rag(query, use_rag=use_rag, model=model)
            results[query] = result
            print(f"\n📋 Diagnosis result:\n{result}\n")
        
        return results


def main():
    """Main function - Demo RAG-enhanced PV fault diagnosis system"""
    
    # 1. Initialize diagnosis system
    diagnosis_system = PVFaultDiagnosisRAG()
    
    # 2. Set knowledge base (modify according to actual file paths)
    pdf_files = [
        
    ]
    
    # Check if files exist
    existing_files = [f for f in pdf_files if os.path.exists(f)]
    if existing_files:
        diagnosis_system.set_knowledge_base(existing_files)
        
        # Check cache status
        cache_status = diagnosis_system.get_cache_status()
        print(f"📊 Cache status: {cache_status['message']}")
        if cache_status['status'] == 'cached':
            print(f"   Storage path: {cache_status['path']}")
    else:
        print("⚠️ Warning: Specified PDF files not found, will use non-retrieval mode")
    
    # 3. Test cases
    print("\n" + "="*60)
    print("🌞 PV Fault Diagnosis RAG Enhancement System")
    print("="*60 + "\n")
    
    # Case 1: Single question diagnosis - PV defect hot spot fault
    query1 = "PV components have hot spot faults, how should they be diagnosed and repaired?"
    
    print("\n[Case 1] Using RAG retrieval enhancement - PV defect hot spot fault")
    result1 = diagnosis_system.diagnose_with_rag(query1, use_rag=True)
    print(f"\n{'='*60}")
    print("🔍 Diagnosis result:")
    print(f"{'='*60}")
    print(result1)
    
    # Case 2: Combined with YOLO detection results
    yolo_results = """According to YOLOv13 detection results, the following PV component defects were found:
    
1. Crack fault: 3 items, average confidence 0.85
2. Hot spot fault: 1 item, confidence 0.92
3. Grid fault: 2 items, average confidence 0.78

Please provide professional diagnosis analysis and repair recommendations."""
    
    print("\n\n[Case 2] Combined with detection results (hot spot fault)")
    result2 = diagnosis_system.diagnose_with_rag(yolo_results, use_rag=True)
    print(f"\n{'='*60}")
    print("🔍 Diagnosis result:")
    print(f"{'='*60}")
    print(result2)
    
    # Case 3: Without RAG (only using model's own knowledge) - Compare RAG effect
    print("\n\n[Case 3] Without RAG (comparison effect)")
    result3 = diagnosis_system.diagnose_with_rag(query1, use_rag=False)
    print(f"\n{'='*60}")
    print("🔍 Diagnosis result:")
    print(f"{'='*60}")
    print(result3)


if __name__ == "__main__":
    main()
