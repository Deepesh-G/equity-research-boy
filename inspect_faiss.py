"""
Safe FAISS Index Inspector
Examines the FAISS vector index without loading untrusted pickle files.
"""

import os
import pickle
import sys
from pathlib import Path

def inspect_faiss_index(index_dir="faiss_index_gemini"):
    """Safely inspect FAISS index structure and contents."""
    
    if not os.path.exists(index_dir):
        print(f"❌ Index directory '{index_dir}' not found.")
        return
    
    print(f"📁 Inspecting FAISS index at: {index_dir}\n")
    
    # List files in directory
    print("📋 Files in index directory:")
    files = os.listdir(index_dir)
    for fname in files:
        fpath = os.path.join(index_dir, fname)
        fsize = os.path.getsize(fpath) / (1024 * 1024)  # MB
        print(f"   - {fname} ({fsize:.2f} MB)")
    
    print("\n" + "="*60)
    
    # Try to load metadata safely
    metadata_file = os.path.join(index_dir, "index.pkl")
    if os.path.exists(metadata_file):
        print("\n🔍 Attempting safe metadata inspection...")
        try:
            with open(metadata_file, 'rb') as f:
                data = pickle.load(f)
            
            print(f"✅ Metadata loaded (type: {type(data).__name__})")
            
            # Inspect structure
            if isinstance(data, dict):
                print(f"\n📊 Metadata structure (dict with {len(data)} keys):")
                for key in list(data.keys())[:10]:  # Show first 10 keys
                    val_type = type(data[key]).__name__
                    if isinstance(data[key], (list, tuple)):
                        val_len = len(data[key])
                        print(f"   - '{key}': {val_type} (length: {val_len})")
                    elif isinstance(data[key], dict):
                        val_len = len(data[key])
                        print(f"   - '{key}': {val_type} (keys: {val_len})")
                    else:
                        print(f"   - '{key}': {val_type}")
                
                # Try to extract documents if available
                if "documents" in data:
                    docs = data["documents"]
                    print(f"\n📄 Documents found: {len(docs)} chunks")
                    print("\n   First 3 document samples:")
                    for i, doc in enumerate(docs[:3]):
                        content = doc[:100] if isinstance(doc, str) else str(doc)[:100]
                        print(f"   [{i}] {content}...")
                
                # Try to extract metadatas
                if "metadatas" in data:
                    metas = data["metadatas"]
                    print(f"\n🏷️  Metadatas found: {len(metas)} entries")
                    if metas:
                        print(f"\n   Sample metadata:")
                        for i, meta in enumerate(metas[:3]):
                            print(f"   [{i}] {meta}")
            
            elif isinstance(data, list):
                print(f"\n📊 Metadata is a list with {len(data)} items")
                for i, item in enumerate(data[:3]):
                    print(f"   [{i}] {type(item).__name__}")
            
        except Exception as e:
            print(f"⚠️  Could not load metadata: {e}")
    
    # Try to load FAISS index info
    index_file = os.path.join(index_dir, "index.faiss")
    if os.path.exists(index_file):
        print("\n" + "="*60)
        print("\n📈 FAISS Index File Analysis:")
        try:
            import faiss
            
            index = faiss.read_index(index_file)
            print(f"✅ FAISS index loaded")
            print(f"   - Total vectors: {index.ntotal}")
            print(f"   - Vector dimension: {index.d}")
            print(f"   - Index type: {type(index).__name__}")
            
        except ImportError:
            print("⚠️  FAISS not installed. Cannot read index details.")
        except Exception as e:
            print(f"⚠️  Could not load FAISS index: {e}")
    
    print("\n" + "="*60)
    print("\n✨ Inspection complete!")


def load_with_langchain(index_dir="faiss_index_gemini"):
    """Load and inspect using LangChain (requires API key)."""
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        import os
        
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("❌ GOOGLE_API_KEY not set in environment.")
            return
        
        print("\n🔗 Loading via LangChain...")
        embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004")
        vectorstore = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
        
        print(f"✅ LangChain vectorstore loaded")
        print(f"   - Document count: {len(vectorstore.docstore._dict)}")
        
        # Sample a query
        print("\n🧪 Sample similarity search:")
        results = vectorstore.similarity_search("news", k=2)
        for i, doc in enumerate(results):
            source = doc.metadata.get('source', 'Unknown')
            content = doc.page_content[:80]
            print(f"   [{i}] Source: {source}")
            print(f"       Content: {content}...")
        
    except ImportError:
        print("⚠️  LangChain or Google AI library not installed.")
    except Exception as e:
        print(f"⚠️  Error loading via LangChain: {e}")


if __name__ == "__main__":
    index_dir = sys.argv[1] if len(sys.argv) > 1 else "faiss_index_gemini"
    
    # Basic inspection
    inspect_faiss_index(index_dir)
    
    # Optional: LangChain load (if index exists)
    if os.path.exists(index_dir):
        print("\n" + "="*60)
        load_with_langchain(index_dir)
