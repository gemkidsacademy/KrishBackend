"""Which booklets a student may use, and which ones they mean.

Rules, set by Gem on 24 Dec 2026:
- Answers may explain from the booklets of every term of the student's own
  class and year, and name the booklet they used.
- A student may open only the current term's booklets. The viewer and every
  link follow this, or a student is given a link that the viewer refuses.
- When a student asks for a booklet without naming a term, they mean the
  current term's booklet.
- Teachers may open the current term's booklets of every class and year. For a
  booklet from another term they ask their centre admins, whose approval opens
  that one booklet for 7 days. Answers may explain from every term.

No third-party imports, so the tests run without the rest of the app.
"""
import re
from datetime import timedelta

ACCESS_DAYS = 7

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


def access_end(approved_at):
    """When access to a requested booklet ends."""
    return approved_at + timedelta(days=ACCESS_DAYS)


def access_is_open(access, now):
    """True while a teacher may open a booklet they asked for."""
    return access.status == "approved" and now < access.expires_at


def access_has_ended(access, now):
    return access.status == "approved" and now >= access.expires_at


def _named_weeks(text):
    """Week numbers in a question or a file name: "Weeks 1 and 2", "(T3, W1)"."""
    weeks = set()
    for first, second in re.findall(
        r"(?:\bweeks?|\bwk|(?<![a-z])w)[\s_-]*(\d+)(?:\s*(?:,|&|and)\s*(\d+)\b)?",
        (text or "").lower(),
    ):
        weeks.update(int(number) for number in (first, second) if number)
    return weeks


def asks_what_is_covered(query):
    """True for "what topics are covered in term 3 week 1?" and the like.

    These are answered from the whole booklet. No single page looks like the
    question, so a search for similar text finds the wrong booklet.
    """
    text = query.lower()
    if not (names_a_term(query) or _named_weeks(query)):
        return False
    if re.search(r"\b(fetch|open|download|send|links?|pdfs?|pages?|questions?)\b", text):
        return False
    return bool(re.search(
        r"\b(topics?|cover(s|ed|ing)?|contents?|overview|summar\w+|syllabus"
        r"|learn(s|t|ed|ing)?|taught"
        r"|about (the )?(term|week|booklet))\b",
        text,
    ))


def booklets_for_question(query, booklets, current_term):
    """The booklets to answer a question from.

    All of them, unless the question names a term, or asks what a week covers.
    A week without a term means the current term, as it does for requests. When
    no booklet fits, a "what is covered" question gets none, so that another
    week is never described instead. Other questions then get all of them.
    """
    overview = asks_what_is_covered(query)
    if not overview and not names_a_term(query):
        return booklets

    found = booklets_for_request(query, booklets, current_term)
    weeks = _named_weeks(query)
    if weeks:
        found = [b for b in found if weeks & _named_weeks(b["name"])]
    return found if found or overview else booklets


def names_a_booklet(query, booklets):
    """True if a question says which booklet it means, by term or week, or by a
    class or year that the given booklets have."""
    return bool(
        names_a_term(query)
        or _named_weeks(query)
        or len(named_class_and_year(query, booklets)) < len(booklets)
    )


def booklets_for_page(query, booklets, current_term):
    """The booklets "explain page 5 of the week 2 booklet" can mean."""
    found = booklets_for_request(query, booklets, current_term)
    weeks = _named_weeks(query)
    return [b for b in found if weeks & _named_weeks(b["name"])] if weeks else found


def wants_page_explained(query):
    """True for "explain page 5 of the week 2 booklet", which isn't a fetch."""
    text = query.lower()
    return bool(
        re.search(r"\b(page|pg|p\.)\s*\d+", text)
        and re.search(r"\b(explain|summar\w+|describe|tell me about|what('s| is) on)\b", text)
        and not re.search(r"\b(fetch|open|download|send|links?)\b", text)
    )


def booklet_overview(chunks_by_booklet, max_characters=40000):
    """Text that shows what each booklet covers: the start of all its pages.

    chunks_by_booklet is [(name, chunks)]. The space is shared equally, so one
    long booklet can't push out the others.
    """
    parts = []
    for name, chunks in chunks_by_booklet:
        pages = {}
        for chunk in sorted(
            chunks, key=lambda c: (c.get("page_number") or 0, c.get("chunk_index") or 0)
        ):
            pages.setdefault(chunk.get("page_number"), chunk.get("chunk_text") or "")
        space = max_characters // len(chunks_by_booklet)
        per_page = max(200, space // max(len(pages), 1))
        text = "\n".join(
            f"Page {number}: {page[:per_page]}" for number, page in pages.items()
        )
        parts.append(f"BOOKLET: {name}\n{text[:space]}")
    return "\n\n".join(parts)


def all_term_booklets(folders, files, root_id):
    """Every booklet at root -> class -> year -> term, for teachers.

    folders and files are flat lists from Drive with "id", "name" and
    "parents", so that all of them can be read in a few calls instead of one
    call for each folder. Anything outside a "Term N" folder is left out.
    """
    by_id = {folder["id"]: folder for folder in folders}

    def parent(item):
        ids = item.get("parents") or []
        return by_id.get(ids[0]) if ids else None

    booklets = []
    for pdf in files:
        term = parent(pdf)
        year = parent(term) if term else None
        class_folder = parent(year) if year else None
        if not class_folder or root_id not in (class_folder.get("parents") or []):
            continue

        term_name = term["name"].strip().lower()
        if not re.fullmatch(r"term\s*\d+", term_name):
            continue

        place = [f["name"].strip() for f in (class_folder, year, term)]
        booklets.append({
            "id": pdf["id"],
            "name": pdf["name"],
            "class": place[0].lower(),
            "year": place[1].lower(),
            "term": term_name,
            "label": f"{', '.join(place)}: {pdf['name']}",
        })
    return booklets


def booklet_folders(folders, root_id):
    """The terms that have a folder, for each class and year with a folder.

    Students find their booklets by class and year name, so this shows an
    admin which names will work. folders is a flat list from Drive, as in
    all_term_booklets.
    """
    inside = {}
    for folder in folders:
        for parent_id in folder.get("parents") or []:
            inside.setdefault(parent_id, []).append(folder)
    return [
        {
            "program": program["name"].strip(),
            "year": year["name"].strip(),
            "terms": sorted(
                term["name"].strip() for term in inside.get(year["id"], [])
                if re.fullmatch(r"term\s*\d+", term["name"].strip().lower())
            ),
        }
        for program in inside.get(root_id, [])
        for year in inside.get(program["id"], [])
    ]


def named_class_and_year(query, booklets):
    """Keep the booklets of the class and year a teacher names, if any."""
    text = query.lower()

    def names(values):
        found = {v for v in values if re.search(rf"\b{re.escape(v)}\b", text)}
        # "Selective Writing" also contains "Selective"; keep the longer name
        return {v for v in found if not any(v != o and v in o for o in found)}

    classes = names({b["class"] for b in booklets})
    if classes:
        booklets = [b for b in booklets if b["class"] in classes]

    number = re.search(r"\b(?:year|yr|y)\s*(\d+)\b", text)
    if number:
        return [
            b for b in booklets
            if re.fullmatch(rf"year\s*{number.group(1)}", b["year"])
        ]
    years = names({b["year"] for b in booklets})
    return [b for b in booklets if b["year"] in years] if years else booklets


def teacher_booklets_for_question(query, booklets, current_term):
    """The booklets to answer a teacher from: all, unless they narrow it."""
    return booklets_for_question(
        query, named_class_and_year(query, booklets), current_term
    )


def teacher_booklets_for_request(query, booklets, current_term):
    """The booklets a teacher asks for, by class, year, term and week."""
    booklets = booklets_for_request(
        query, named_class_and_year(query, booklets), current_term
    )
    week = re.search(r"\bweek\s*(\d+)", query.lower())
    if week:
        booklets = [
            b for b in booklets
            if week.group(1) in re.findall(
                r"(?:week|w)\s*[_-]*\s*(\d+)", b["name"].lower()
            )
        ]
    return booklets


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
