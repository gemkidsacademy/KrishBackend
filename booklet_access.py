"""Which booklets a student may use.

The chatbot's answers, its booklet links and the booklet viewer must all follow
the same rule, or a student is given a link that the viewer then refuses.
The rule itself (class -> year -> current term) lives in
get_allowed_pdfs_for_student in main.py; these helpers apply it.

No third-party imports, so the tests run without the rest of the app.
"""
import re

_DRIVE_ID_PATTERNS = (
    r"/d/([a-zA-Z0-9_-]+)",
    r"[?&]id=([a-zA-Z0-9_-]+)",
)


def find_term_folder(list_subfolders, root_id, class_names, year, term):
    """Find the Drive folder for a student: root -> class -> year -> term.

    list_subfolders(folder_id) returns [{"id", "name"}, ...]. Only the folders
    on the student's own path are listed, because each listing is a slow call
    to Google. Returns (folder_id, class_name), or (None, None).
    """
    def children(folder_id):
        return {
            folder["name"].strip().lower(): folder["id"]
            for folder in list_subfolders(folder_id)
        }

    class_folders = children(root_id)

    for class_name in class_names:
        class_id = class_folders.get(class_name)
        if not class_id:
            print(f"WARNING: No Drive folder for class '{class_name}'.")
            continue

        year_id = children(class_id).get(year)
        if not year_id:
            print(f"WARNING: No '{year}' folder in class '{class_name}'.")
            continue

        term_id = children(year_id).get(term)
        if not term_id:
            print(f"WARNING: No '{term}' folder in '{class_name}' -> '{year}'.")
            continue

        return term_id, class_name

    return None, None


def _file_id(url):
    for pattern in _DRIVE_ID_PATTERNS:
        match = re.search(pattern, url or "")
        if match:
            return match.group(1)
    return None


def match_chunks_to_booklets(chunks, allowed_files, normalize_name):
    """Map the position of each usable chunk to the booklet it comes from.

    A booklet is matched by its Drive file id. Only when no chunk has that id
    (the file was uploaded again, or the link is missing) is its name used.
    Chunks from any other booklet are left out.
    """
    by_id = {}
    by_name = {}
    for position, chunk in enumerate(chunks or []):
        by_id.setdefault(_file_id(chunk.get("pdf_link")), []).append(position)
        by_name.setdefault(
            normalize_name(chunk.get("pdf_name") or ""), []
        ).append(position)

    matched = {}
    for booklet in allowed_files:
        positions = by_id.get(booklet["id"]) or by_name.get(
            normalize_name(booklet.get("name") or ""), []
        )
        for position in positions:
            matched.setdefault(position, booklet)
    return matched
