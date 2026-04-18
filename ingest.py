from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

print("🚀 Starting ingestion pipeline...\n")

# Load document
loader = TextLoader("data/example.txt")
documents = loader.load()

print(f"📄 Loaded {len(documents)} document(s)")
print("---- RAW DOCUMENT ----")
print(documents[0].page_content[:300], "...\n")

# Split into chunks
splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
docs = splitter.split_documents(documents)

print(f"📦 Split into {len(docs)} chunk(s)\n")

# Show chunks
for i, doc in enumerate(docs):
    print(f"🔹 Chunk {i+1}:")
    print(doc.page_content[:200])
    print("------\n")

# Embeddings
print("🧠 Creating embeddings using OpenAI...\n")
embeddings = OpenAIEmbeddings(api_key="")

# Store in FAISS
print("💾 Storing in FAISS vector database...\n")
vectorstore = FAISS.from_documents(docs, embeddings)
vectorstore.save_local("vectorstore")

print("✅ Documents ingested successfully!")
#----------------------  db content verification ----------------------
db = FAISS.load_local("vectorstore", embeddings, allow_dangerous_deserialization=True)

print("📚 Stored documents:\n")

for i, doc in enumerate(db.docstore._dict.values()):
    print(f"🔹 Doc {i+1}:")
    print(doc.page_content[:200])
    print("------\n")
#----------------------  db embedding verification ----------------------
import numpy as np

index = db.index

print(f"🔢 Total vectors: {index.ntotal}")

# Get first vector
vector = index.reconstruct(0)

print("\n📐 First vector (first 10 values):")
print(vector[:])