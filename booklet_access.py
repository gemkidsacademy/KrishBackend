"""Which booklets a student may use, and which ones they mean.

Rules, set by Gem on 24 Dec 2026:
- Answers may explain from the booklets of every term of the student's own
  class and year, and name the booklet they used.
- A student may open only the current term's booklets. The viewer and every
  link follow this, or a student is given a link that the viewer refuses.
- When a student asks for a booklet without naming a term, they mean the
  current term's booklet.

No third-party imports, so the tests run without the rest of the app.
"""
import re

_DRIVE_ID_PATTERNS = (
    r"/d/([a-zA-Z0-9_-]+)",
    r"[?&]id=([a-zA-Z0-9_-]+)",
)


def _term_number(text):
    match = re.search(r"\bterm\s*(\d+)", (text or "").lower())
    return int(match.group(1)) if match else None


def find_term_folders(list_subfolders, root_id, class_names, year, current_term):
    """Find a student's term folders: root -> class -> year -> every term.

    list_subfolders(folder_id) returns [{"id", "name"}, ...]. Only the folders
    on the student's own path are listed, because each listing is a slow call
    to Google. Folders that are not terms are left out.

    Returns ({folder_id: term_name}, class_name) for the first class that has
    the current term, else the first that has any term, else ({}, None).
    """
    def children(folder_id):
        return {
            folder["name"].strip().lower(): folder["id"]
            for folder in list_subfolders(folder_id)
        }

    class_folders = children(root_id)
    fallback = ({}, None)

    for class_name in class_names:
        class_id = class_folders.get(class_name)
        year_id = children(class_id).get(year) if class_id else None
        if not year_id:
            print(f"WARNING: No Drive folder for '{class_name}' -> '{year}'.")
            continue

        terms = {
            folder_id: name
            for name, folder_id in children(year_id).items()
            if name == current_term or re.fullmatch(r"term\s*\d+", name)
        }
        if current_term in terms.values():
            return terms, class_name

        print(f"WARNING: No '{current_term}' folder in '{class_name}' -> '{year}'.")
        if terms and not fallback[0]:
            fallback = (terms, class_name)

    return fallback


def _wanted_term(query, current_term):
    """The number of the term a request names, or None if it names none."""
    number = _term_number(query)
    if number is None and re.search(r"\b(last|previous) term\b", query.lower()):
        return (_term_number(current_term) or 0) - 1
    return number


def names_a_term(query):
    """True if the student said which term they mean."""
    return _wanted_term(query, "") is not None


def names_another_term(query, current_term):
    """True if the student asked for a term other than the current one."""
    return _wanted_term(query, current_term) not in (None, _term_number(current_term))


def current_term_booklets(booklets, current_term):
    """The booklets a student may open."""
    current = current_term.strip().lower()
    return [b for b in booklets if b["term"] == current]


def booklets_for_request(query, booklets, current_term):
    """The booklets a request is about: the term it names, else the current one.

    Each booklet carries the "term" of the Drive folder it is in, so this does
    not depend on how the file is named.
    """
    wanted = _wanted_term(query, current_term)
    if wanted is None:
        return current_term_booklets(booklets, current_term)
    return [b for b in booklets if _term_number(b["term"]) == wanted]


def _file_id(url):
    for pattern in _DRIVE_ID_PATTERNS:
        match = re.search(pattern, url or "")
        if match:
            return match.group(1)
    return None


def match_chunks_to_booklets(chunks, allowed_files, normalize_name):
    """Map the position of each usable chunk to the booklet it comes from.

    A booklet is matched by its Drive file id. Only when no chunk has that id
    (the file was uploaded again, or the link is missing) is its name used,
    and then never for a chunk whose id is another of the student's booklets.
    Chunks from any other booklet are left out.
    """
    allowed_ids = {booklet["id"] for booklet in allowed_files}
    by_id = {}
    by_name = {}
    for position, chunk in enumerate(chunks or []):
        file_id = _file_id(chunk.get("pdf_link"))
        if file_id in allowed_ids:
            by_id.setdefault(file_id, []).append(position)
        else:
            name = normalize_name(chunk.get("pdf_name") or "")
            by_name.setdefault(name, []).append(position)

    matched = {}
    for booklet in allowed_files:
        positions = by_id.get(booklet["id"]) or by_name.get(
            normalize_name(booklet.get("name") or ""), []
        )
        for position in positions:
            matched.setdefault(position, booklet)
    return matched
