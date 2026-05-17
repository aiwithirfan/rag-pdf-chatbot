from pinecone import Pinecone, ServerlessSpec
import os
from dotenv import load_dotenv

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

index_name = "rag-project"

indexes = [i.name for i in pc.list_indexes()]

if index_name not in indexes:
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

index = pc.Index(index_name)

def upload_to_pinecone(vectors, chunks):
    data = []

    for i, (vec, chunk) in enumerate(zip(vectors, chunks)):
        data.append((
            str(i),
            vec,
            {"text": chunk}
        ))

    index.upsert(vectors=data)
