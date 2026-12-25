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

Set by Gem on 25 Dec 2026:
- Each country has one main folder, shared by its states.
- A state can have its own version of a class, year or term folder, named with
  its short code: "Selective-VIC", "Year 3-VIC". Its centres use that one, and
  the plain folder where there is none. Other states never see it. Gem AI shows
  the plain names only.

Imports nothing from the rest of the app, so the tests run without it.
"""
import re
from datetime import timedelta

from centre_place import AUSTRALIAN_STATES, US_STATES

ACCESS_DAYS = 7

_DRIVE_ID_PATTERNS = (
    r"/d/([a-zA-Z0-9_-]+)",
    r"[?&]id=([a-zA-Z0-9_-]+)",
)


def _term_number(text):
    match = re.search(r"\bterm\s*(\d+)", (text or "").lower())
    return int(match.group(1)) if match else None


def main_folders(settings, australia):
    """The main booklet folder of each country, by country code.

    Another country's folder comes from a setting such as BOOKLETS_FOLDER_US,
    which holds the folder's link or id.
    """
    folders = {"AU": australia}
    for name, value in settings.items():
        country = re.fullmatch(r"BOOKLETS_FOLDER_([A-Z]{2})", name)
        folder = re.search(r"(?:/folders/|^)([\w-]{10,})", value.strip())
        if country and folder:
            folders[country.group(1)] = folder.group(1)
    return folders


def split_state(name):
    """("Year 3", "VIC") for "Year 3-VIC", and ("Year 3", "") for "Year 3"."""
    name = name.strip()
    found = re.fullmatch(r"(.*\S)\s*[-\u2013]\s*([A-Za-z]{2,3})", name)
    code = found.group(2).upper() if found else ""
    if code in AUSTRALIAN_STATES or code in US_STATES:
        return found.group(1), code
    return name, ""


def find_term_folders(list_subfolders, root_id, class_names, year, current_term, state=""):
    """Find a student's term folders: root -> class -> year -> every term.

    list_subfolders(folder_id) returns [{"id", "name"}, ...]. Only the folders
    on the student's own path are listed, because each listing is a slow call
    to Google. Folders that are not terms are left out.

    Returns ({folder_id: term_name}, class_name) for the first class that has
    the current term, else the first that has any term, else ({}, None). A term
    can have several folders; the state's own ones come first.
    """
    def children(folder_ids):
        found = {}
        for folder_id in folder_ids:
            folders = [(*split_state(f["name"]), f["id"]) for f in list_subfolders(folder_id)]
            for wanted in dict.fromkeys((state, "")):
                for name, folder_state, child_id in folders:
                    if folder_state == wanted:
                        found.setdefault(name.lower(), []).append(child_id)
        return found

    class_folders = children([root_id] if root_id else [])
    year = split_state(year)[0]
    fallback = ({}, None)

    for class_name in class_names:
        years = children(class_folders.get(split_state(class_name)[0], []))
        if year not in years:
            print(f"WARNING: No Drive folder for '{class_name}' -> '{year}'.")
            continue

        terms = {
            folder_id: name
            for name, folder_ids in children(years[year]).items()
            if name == current_term or re.fullmatch(r"term\s*\d+", name)
            for folder_id in folder_ids
        }
        if current_term in terms.values():
            return terms, class_name

        print(f"WARNING: No '{current_term}' folder in '{class_name}' -> '{year}'.")
        if terms and not fallback[0]:
            fallback = (terms, class_name)

    return fallback


def booklets_in_folders(files, term_folders):
    """The booklets of each term, from its first folder that has any.

    files are Drive items with "parents", term_folders as find_term_folders
    returns it. Returns the booklets, and the ids of the files passed over
    because the state has its own.
    """
    in_folder = {}
    for pdf in files:
        folder_id = next(p for p in pdf["parents"] if p in term_folders)
        in_folder.setdefault(folder_id, set()).add(pdf["id"])

    chosen = {}
    for folder_id, term in term_folders.items():
        if folder_id in in_folder and term not in chosen.values():
            chosen[folder_id] = term
    used = {
        file_id: term for folder_id, term in chosen.items() for file_id in in_folder[folder_id]
    }
    booklets = [
        {"id": f["id"], "name": f["name"], "mimeType": f["mimeType"], "term": used[f["id"]]}
        for f in files if f["id"] in used
    ]
    return booklets, {f["id"] for f in files} - set(used)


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


def all_term_booklets(folders, files, root_id, state=""):
    """Every booklet at root -> class -> year -> term, for teachers.

    folders and files are flat lists from Drive with "id", "name" and
    "parents", so that all of them can be read in a few calls instead of one
    call for each folder. Anything outside a "Term N" folder is left out, and
    so is another state's version, or a plain one that the state has its own of.
    """
    by_id = {folder["id"]: folder for folder in folders}

    def parent(item):
        ids = item.get("parents") or []
        return by_id.get(ids[0]) if ids else None

    booklets = []
    best = {}  # the most state-specific folder of each class, year and term
    for pdf in files:
        term = parent(pdf)
        year = parent(term) if term else None
        class_folder = parent(year) if year else None
        if not class_folder or root_id not in (class_folder.get("parents") or []):
            continue

        place, states = zip(*(split_state(f["name"]) for f in (class_folder, year, term)))
        term_name = place[2].lower()
        if not re.fullmatch(r"term\s*\d+", term_name) or set(states) - {"", state}:
            continue

        key = tuple(name.lower() for name in place)
        own = tuple(bool(folder_state) for folder_state in states)
        best[key] = max(own, best.get(key, own))
        booklets.append((key, own, {
            "id": pdf["id"],
            "name": pdf["name"],
            "class": key[0],
            "year": key[1],
            "term": term_name,
            "label": f"{', '.join(place)}: {pdf['name']}",
        }))
    return [booklet for key, own, booklet in booklets if own == best[key]]


def booklet_folders(folders, root_id, state=""):
    """The terms that have a folder, for each class and year with a folder.

    Students find their booklets by class and year name, so this shows an
    admin which names will work. folders is a flat list from Drive, as in
    all_term_booklets. A state's own folders are listed under the plain name.
    """
    inside = {}
    for folder in folders:
        name, folder_state = split_state(folder["name"])
        if folder_state in ("", state):
            for parent_id in folder.get("parents") or []:
                inside.setdefault(parent_id, []).append((name, folder["id"]))

    found = {}
    for program, program_id in inside.get(root_id, []):
        for year, year_id in inside.get(program_id, []):
            entry = found.setdefault(
                (program.lower(), year.lower()), {"program": program, "year": year, "terms": set()}
            )
            entry["terms"].update(
                term for term, _ in inside.get(year_id, [])
                if re.fullmatch(r"term\s*\d+", term.lower())
            )
    return [{**entry, "terms": sorted(entry["terms"])} for entry in found.values()]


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


def match_chunks_to_booklets(chunks, allowed_files, normalize_name, other_ids=()):
    """Map the position of each usable chunk to the booklet it comes from.

    A booklet is matched by its Drive file id. Only when no chunk has that id
    (the file was uploaded again, or the link is missing) is its name used,
    and then never for a chunk whose id is another of the student's booklets.
    Chunks from any other booklet are left out. other_ids are files that are
    known to be other booklets, such as another state's with the same name.
    """
    allowed_ids = {booklet["id"] for booklet in allowed_files}
    by_id = {}
    by_name = {}
    for position, chunk in enumerate(chunks or []):
        file_id = _file_id(chunk.get("pdf_link"))
        if file_id in allowed_ids:
            by_id.setdefault(file_id, []).append(position)
        elif file_id not in other_ids:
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
