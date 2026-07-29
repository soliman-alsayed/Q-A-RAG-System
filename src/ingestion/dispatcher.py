"""
Router that picks the right loader based on file extension.

Functions:
    load_document(path: str) -> dict
        Returns {"text": ..., "metadata": {"source": path, "file_type": ...}}
"""
from .loaders import load_pdf, load_docx, load_csv, load_txt, load_md

LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".csv": load_csv,
    ".txt": load_txt,
}


def load_document(file_path, course_id):
    ext = file_path.split(".")[-1].lower()

    loaders = {
        "pdf": load_pdf,
        "csv": load_csv,
        "docx": load_docx,
        "txt": load_txt,
        "md": load_md
    }

    if ext not in loaders:
        raise ValueError(f"No loader available for file type: {ext}")

    return loaders[ext](file_path, course_id)