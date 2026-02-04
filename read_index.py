"""
Simple script to read and display FAISS index files
"""

import pickle
import faiss
import os

index_dir = "faiss_index_gemini"

print("=" * 70)
print("📖 READING FAISS INDEX FILES")
print("=" * 70)

# Read index.pkl
print("\n1️⃣  Reading index.pkl...")
print("-" * 70)

pkl_file = os.path.join(index_dir, "index.faiss")
try:
    with open(pkl_file, 'rb') as f:
        pkl_data = pickle.load(f)
    
    print(f"✅ Loaded successfully!")
    print(f"Type: {type(pkl_data)}")
    print(f"Content:\n{pkl_data}")
except Exception as e:
    print(f"❌ Error: {e}")

# Read index.faiss
print("\n\n2️⃣  Reading index.faiss...")
print("-" * 70)

faiss_file = os.path.join(index_dir, "index.faiss")
try:
    index = faiss.read_index(faiss_file)
    
    print(f"✅ Loaded successfully!")
    print(f"Type: {type(index).__name__}")
    print(f"Total vectors: {index.ntotal}")
    print(f"Vector dimension: {index.d}")
    
    # Show the vectors
    if index.ntotal > 0:
        print(f"\nVectors in index:")
        vectors = index.reconstruct_n(0, index.ntotal)
        for i in range(min(index.ntotal, 5)):  # Show first 5
            print(f"  Vector {i}: {vectors[i][:10]}... (first 10 dims)")
    
except Exception as e:
    print(f"❌ Error: {e}")

print("\n" + "=" * 70)
