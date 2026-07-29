"""
Splits loaded documents into chunks. Strategy differs by file_type
(e.g. paragraph-based for docx/pdf, row-based for csv/faq).

"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents, chunk_size=500, chunk_overlap=50):
    """
    Takes a list of documents (each with text + metadata)
    and returns a list of chunks ready for embedding.

    CSV rows are kept as single chunks (no splitting), since a row
    is already a complete unit of information. PDF/DOCX/TXT get
    split with RecursiveCharacterTextSplitter to preserve
    sentence/paragraph boundaries as much as possible.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    for doc in documents:
        file_type = doc["metadata"]["file_type"]

        if file_type == "csv":
            # Row is already a complete unit - no splitting needed
            chunk_text = doc["text"]
            all_chunks.append({
                "text": chunk_text,
                "metadata": {
                    **doc["metadata"],
                    "chunk_index": 0,
                    "total_chunks": 1
                }
            })

        else:
            # PDF, DOCX, TXT - split with the recursive splitter
            text_pieces = splitter.split_text(doc["text"])

            for idx, piece in enumerate(text_pieces):
                all_chunks.append({
                    "text": piece,
                    "metadata": {
                        **doc["metadata"],
                        "chunk_index": idx,
                        "total_chunks": len(text_pieces)
                    }
                })

    return all_chunks