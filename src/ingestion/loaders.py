"""
Per-file-type loaders. Each function takes a file path and returns
raw text (or a list of raw text blocks, e.g. one per PDF page/row).

Functions:
    load_pdf(path: str) -> list[str]
    load_docx(path: str) -> str
    load_csv(path: str) -> list[dict]
    load_txt(path: str) -> str
"""

from pypdf import PdfReader

def load_pdf(file_path, course_id):
    reader = PdfReader(file_path)
    documents = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text.strip():  # تجاهل الصفحات الفاضية
            documents.append({
                "text": text,
                "metadata": {
                    "course_id": course_id,
                    "source_file": file_path.split("/")[-1],
                    "file_type": "pdf",
                    "page_number": page_num
                }
            })
    return documents


from docx import Document as DocxDocument

def load_docx(file_path, course_id):
    doc = DocxDocument(file_path)
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return [{
        "text": full_text,
        "metadata": {
            "course_id": course_id,
            "source_file": file_path.split("/")[-1],
            "file_type": "docx",
            "page_number": None  # DOCX مفيهاش مفهوم "صفحة" ثابت
        }
    }]

def load_md(file_path, course_id):
    """
    Loads a Markdown file as a single document.
    Markdown files are treated as plain text - the recursive splitter
    handles paragraph/header boundaries well without extra parsing.
    """
    with open(file_path, encoding="utf-8") as f:
        text = f.read()

    return [{
        "text": text,
        "metadata": {
            "course_id": course_id,
            "source_file": file_path.split("/")[-1],
            "file_type": "md",
            "page_number": None
        }
    }]

import csv

def load_csv(file_path, course_id):
    documents = []
    with open(file_path, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row_num, row in enumerate(reader, start=1):
            text = " | ".join(f"{k}: {v}" for k, v in row.items())
            documents.append({
                "text": text,
                "metadata": {
                    "course_id": course_id,
                    "source_file": file_path.split("/")[-1],
                    "file_type": "csv",
                    "row_number": row_num
                }
            })
    return documents


def load_txt(file_path, course_id):
    with open(file_path, encoding='utf-8') as f:
        text = f.read()
    return [{
        "text": text,
        "metadata": {
            "course_id": course_id,
            "source_file": file_path.split("/")[-1],
            "file_type": "txt",
            "page_number": None
        }
    }]



# عشان نوحدهم مع بعض

def load_document(file_path, course_id):
    ext = file_path.split(".")[-1].lower()
    
    loaders = {
        "pdf": load_pdf,
        "csv": load_csv,
        "docx": load_docx,
        "txt": load_txt
    }
    
    if ext not in loaders:
        raise ValueError(f"No loader, File Kind: {ext}")
    
    return loaders[ext](file_path, course_id)


