"""
RAG Vector Database Cache Management Tool
Used to manage vectorized cache of PDF documents to avoid duplicate processing
"""

import os
import hashlib
import shutil
from pathlib import Path
from RAG import create_rag_from_multiple_files

class RAGCacheManager:
    """RAG Cache Manager"""
    
    def __init__(self, persist_directory="chroma_db"):
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)
    
    def get_cache_info(self, pdf_files):
        """
        Get cache information
        
        Parameters:
            pdf_files (list): PDF file path list
            
        Returns:
            dict: Cache information
        """
        if not pdf_files:
            return {"status": "no_files", "message": "No PDF files provided"}
        
        # Generate file list hash
        files_hash = hashlib.md5("|".join(sorted(pdf_files)).encode()).hexdigest()
        db_path = os.path.join(self.persist_directory, f"chroma_db_{files_hash}")
        cache_file = os.path.join(self.persist_directory, f"chunks_cache_{files_hash}.pkl")
        
        # Check if files exist and are complete
        files_exist = all(os.path.exists(f) for f in pdf_files)
        cache_exists = os.path.exists(db_path) and os.path.exists(cache_file)
        
        # Check file modification time
        cache_newer = True
        if cache_exists and files_exist:
            cache_time = max(
                os.path.getmtime(db_path),
                os.path.getmtime(cache_file)
            )
            for pdf_file in pdf_files:
                if os.path.getmtime(pdf_file) > cache_time:
                    cache_newer = False
                    break
        
        if not files_exist:
            return {
                "status": "files_missing",
                "message": "Some PDF files do not exist",
                "missing_files": [f for f in pdf_files if not os.path.exists(f)]
            }
        elif cache_exists and cache_newer:
            return {
                "status": "cached",
                "message": "Vector database cached and up to date",
                "path": db_path,
                "files_hash": files_hash,
                "size_mb": self._get_directory_size(db_path) / (1024 * 1024)
            }
        elif cache_exists and not cache_newer:
            return {
                "status": "outdated",
                "message": "Vector database expired, needs update",
                "path": db_path,
                "files_hash": files_hash
            }
        else:
            return {
                "status": "not_cached",
                "message": "Vector database not cached, needs to be built",
                "path": db_path,
                "files_hash": files_hash
            }
    
    def _get_directory_size(self, directory):
        """Get directory size (in bytes)"""
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(directory):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
        return total_size
    
    def build_cache(self, pdf_files, force_rebuild=False):
        """
        Build vector database cache
        
        Parameters:
            pdf_files (list): PDF file path list
            force_rebuild (bool): Whether to force rebuild
            
        Returns:
            dict: Build result
        """
        cache_info = self.get_cache_info(pdf_files)
        
        if cache_info["status"] == "files_missing":
            return {
                "success": False,
                "message": f"PDF files missing: {cache_info['missing_files']}"
            }
        
        if cache_info["status"] == "cached" and not force_rebuild:
            return {
                "success": True,
                "message": "Using existing cache",
                "path": cache_info["path"]
            }
        
        if cache_info["status"] == "outdated" or force_rebuild:
            print("🔄 Cache expired or forced rebuild detected, updating...")
            # Delete old cache
            if os.path.exists(cache_info["path"]):
                shutil.rmtree(cache_info["path"])
            if os.path.exists(os.path.join(self.persist_directory, f"chunks_cache_{cache_info['files_hash']}.pkl")):
                os.remove(os.path.join(self.persist_directory, f"chunks_cache_{cache_info['files_hash']}.pkl"))
        
        try:
            print("🔄 Building vector database...")
            # Use RAG module to build cache
            context = create_rag_from_multiple_files(
                pdf_files, 
                "test query",  # This is just to trigger cache building
                persist_directory=self.persist_directory
            )
            
            return {
                "success": True,
                "message": "Vector database built successfully",
                "path": cache_info["path"]
            }
        except Exception as e:
            return {
                "success": False,
                "message": f"Build failed: {e}"
            }
    
    def clear_cache(self, pdf_files=None):
        """
        Clear cache
        
        Parameters:
            pdf_files (list, optional): Cache for specified PDF files, None means clear all cache
        """
        if pdf_files:
            cache_info = self.get_cache_info(pdf_files)
            if cache_info["status"] in ["cached", "outdated"]:
                db_path = cache_info["path"]
                cache_file = os.path.join(self.persist_directory, f"chunks_cache_{cache_info['files_hash']}.pkl")
                
                if os.path.exists(db_path):
                    shutil.rmtree(db_path)
                if os.path.exists(cache_file):
                    os.remove(cache_file)
                print(f"✅ Cleared cache for specified PDF files")
            else:
                print("ℹ️ No cache to clear for specified PDF files")
        else:
            # Clear all cache
            if os.path.exists(self.persist_directory):
                shutil.rmtree(self.persist_directory)
                os.makedirs(self.persist_directory, exist_ok=True)
                print("✅ Cleared all cache")
    
    def list_caches(self):
        """List all caches"""
        caches = []
        if os.path.exists(self.persist_directory):
            for item in os.listdir(self.persist_directory):
                if item.startswith("chroma_db_"):
                    cache_path = os.path.join(self.persist_directory, item)
                    if os.path.isdir(cache_path):
                        caches.append({
                            "name": item,
                            "path": cache_path,
                            "size_mb": self._get_directory_size(cache_path) / (1024 * 1024)
                        })
        return caches

def main():
    """Cache management main function"""
    manager = RAGCacheManager()
    
    # Example PDF files
    pdf_files = [
        # Please replace with your PDF file paths
        # r"D:\path\to\file1.pdf",
        # r"D:\path\to\file2.pdf"
    ]
    
    print("🔧 RAG Cache Management Tool")
    print("="*50)
    
    # Check cache status
    cache_info = manager.get_cache_info(pdf_files)
    print(f"📊 Cache status: {cache_info['message']}")
    
    if cache_info["status"] == "cached":
        print(f"   - Cache path: {cache_info['path']}")
        print(f"   - Cache size: {cache_info['size_mb']:.2f} MB")
    elif cache_info["status"] == "outdated":
        print(f"   - Expired cache path: {cache_info['path']}")
        print("   - Suggestion: Cache will be automatically updated at runtime")
    elif cache_info["status"] == "not_cached":
        print(f"   - Will build to: {cache_info['path']}")
    
    # List all caches
    caches = manager.list_caches()
    if caches:
        print(f"\n📁 Existing caches ({len(caches)} items):")
        for cache in caches:
            print(f"   - {cache['name']}: {cache['size_mb']:.2f} MB")
    else:
        print("\n📁 No existing cache")

if __name__ == "__main__":
    main()



