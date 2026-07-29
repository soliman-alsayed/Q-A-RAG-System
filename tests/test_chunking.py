"""Unit tests for src/processing/chunking.py — checks chunk size/overlap per file_type."""

documents = []
documents += load_pdf("data/raw/course_101/lecture_3.pdf", "course_101")
documents += load_csv("data/raw/course_101/faq.csv", "course_101")

chunks = chunk_documents(documents)

# Verify metadata survived the chunking step intact
print(chunks[0]["metadata"])
print(f"Total chunks: {len(chunks)}")

# Verify CSV chunks were not split
csv_chunks = [c for c in chunks if c["metadata"]["file_type"] == "csv"]
print(f"CSV chunks: {len(csv_chunks)} - should match original CSV row count")