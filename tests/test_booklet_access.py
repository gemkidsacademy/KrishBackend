"""Chatbot answers and links must only use booklets the viewer will open."""
import ast
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from booklet_access import (
    access_end,
    access_has_ended,
    access_is_open,
    all_term_booklets,
    booklet_folders,
    asks_what_is_covered,
    booklet_overview,
    booklets_for_page,
    booklets_for_question,
    booklets_for_request,
    booklets_in_folders,
    current_term_booklets,
    find_term_folders,
    main_folders,
    match_chunks_to_booklets,
    names_a_booklet,
    names_another_term,
    split_state,
    teacher_booklets_for_question,
    teacher_booklets_for_request,
    wants_page_explained,
)

MAIN = Path(__file__).resolve().parents[1] / "main.py"

DRIVE = {
    "root": [("foundational", "Foundational "), ("selective", "Selective")],
    "foundational": [("f-y1", "Year 1"), ("f-y2", "Year 2")],
    "selective": [("s-y5", "Year 5")],
    "f-y1": [("f-y1-t3", "Term 3"), ("f-y1-t4", "Term 4"),
             ("f-y1-answers", "Teacher answers")],
    "f-y2": [("f-y2-t4", "Term 4")],
    "s-y5": [("s-y5-t4", "Term 4")],
}


class FakeDrive:
    def __init__(self):
        self.listed = []

    def __call__(self, folder_id):
        self.listed.append(folder_id)
        return [{"id": i, "name": n} for i, n in DRIVE.get(folder_id, [])]


def test_finds_every_term_of_the_students_class_and_year():
    found = find_term_folders(FakeDrive(), "root", ["foundational"], "year 1", "term 4")
    assert found == ({"f-y1-t3": "term 3", "f-y1-t4": "term 4"}, "foundational")


def test_folders_that_are_not_terms_stay_closed():
    # Year 1 also holds a "Teacher answers" folder.
    terms, _ = find_term_folders(
        FakeDrive(), "root", ["foundational"], "year 1", "term 4"
    )
    assert "f-y1-answers" not in terms


def test_lists_only_the_students_own_folders():
    # Each listing is a slow call to Google, so other classes are not walked.
    drive = FakeDrive()
    find_term_folders(drive, "root", ["foundational"], "year 1", "term 4")
    assert drive.listed == ["root", "foundational", "f-y1"]


def test_tries_the_next_class_when_one_has_no_folder():
    found = find_term_folders(
        FakeDrive(), "root", ["chess", "foundational", "selective"], "year 5", "term 4"
    )
    assert found == ({"s-y5-t4": "term 4"}, "selective")


def test_other_terms_still_open_before_the_new_terms_folder_exists():
    found = find_term_folders(FakeDrive(), "root", ["foundational"], "year 2", "term 1")
    assert found == ({"f-y2-t4": "term 4"}, "foundational")


def test_no_folders_for_an_unknown_year():
    found = find_term_folders(FakeDrive(), "root", ["foundational"], "year 9", "term 4")
    assert found == ({}, None)


BOOKLETS = [
    {"id": "t3w1", "name": "Week 1.pdf", "term": "term 3"},
    {"id": "t4w1", "name": "Week 1.pdf", "term": "term 4"},
]


@pytest.mark.parametrize(
    "query, wanted",
    [
        ("week 1 booklet", "t4w1"),  # Gem's rule: no term named, so current term
        ("give me the term 3 week 1 booklet", "t3w1"),
        ("Term4 week 1", "t4w1"),
        ("last term's week 1 booklet", "t3w1"),
    ],
)
def test_booklet_requests_mean_the_current_term_unless_one_is_named(query, wanted):
    assert [b["id"] for b in booklets_for_request(query, BOOKLETS, "Term 4")] == [wanted]


def test_students_open_only_the_current_term():
    opened = current_term_booklets(BOOKLETS, "Term 4")
    assert [b["id"] for b in opened] == ["t4w1"]


@pytest.mark.parametrize(
    "query, another",
    [
        ("week 1 booklet", False),
        ("term 4 week 1 booklet", False),
        ("term 3 week 1 booklet", True),
        ("last term's week 1 booklet", True),
    ],
)
def test_spots_a_request_for_another_term(query, another):
    assert names_another_term(query, "Term 4") is another


def test_a_term_without_booklets_is_not_swapped_for_another():
    assert booklets_for_request("term 2 week 1", BOOKLETS, "Term 4") == []
    assert booklets_for_request("week 1", BOOKLETS, "Term 1") == []


def link(file_id):
    return f"https://drive.google.com/file/d/{file_id}/view?usp=drivesdk"


def chunk(file_id, name):
    return {"pdf_name": name.lower(), "pdf_link": link(file_id) if file_id else ""}


TERM_4 = {"id": "t4-file", "name": "Y1 Term 4.pdf"}


def test_booklet_the_student_may_not_open_is_not_used():
    # Gem's report, 24 Dec 2026: an answer linked a booklet the viewer refused.
    chunks = [chunk("t3-file", "Y1 Term 3.pdf"), chunk("t4-file", "Y1 Term 4.pdf")]
    assert match_chunks_to_booklets(chunks, [TERM_4], str.lower) == {1: TERM_4}


def test_same_named_booklet_of_another_class_is_not_used():
    chunks = [chunk("other-class", "Y1 Term 4.pdf"), chunk("t4-file", "Y1 Term 4.pdf")]
    assert match_chunks_to_booklets(chunks, [TERM_4], str.lower) == {1: TERM_4}


def test_booklet_uploaded_again_is_matched_by_name():
    for old_id in ("old-file", None):
        chunks = [chunk(old_id, "Y1 Term 4.pdf")]
        assert match_chunks_to_booklets(chunks, [TERM_4], str.lower) == {0: TERM_4}


def test_same_named_booklets_of_two_terms_are_kept_apart():
    chunks = [{"pdf_name": "week 1.pdf", "pdf_link": link("t3w1")}]
    matched = match_chunks_to_booklets(chunks, BOOKLETS[::-1], str.lower)
    assert matched == {0: BOOKLETS[0]}


def test_nothing_is_usable_without_booklets_or_an_index():
    assert match_chunks_to_booklets([chunk("a", "a.pdf")], [], str.lower) == {}
    assert match_chunks_to_booklets(None, [TERM_4], str.lower) == {}


def search_source():
    source = MAIN.read_text(encoding="utf-8")
    return next(
        ast.get_source_segment(source, node)
        for node in ast.parse(source).body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "search_pdfs"
    )


def test_search_does_not_list_all_of_drive():
    # That made the first question after a restart take most of a minute.
    assert "list_pdfs(" not in search_source()


def test_search_is_limited_to_the_students_booklets():
    source = search_source()
    assert "params=faiss.SearchParameters(sel=allowed_positions)" in source
    assert "for position, booklet in allowed_chunks.items():" in source


def test_viewer_and_fetches_get_only_the_current_term():
    source = MAIN.read_text(encoding="utf-8")
    assert '"files": current_term_booklets(pdf_files, current_term),' in source
    # Links are built only from "files"; every term is used only to explain.
    assert "booklets_for_request(query, allowed_pdf_files, current_term):" in source
    assert "if can_open:" in source


FOLDERS = [
    {"id": "root", "name": "Booklets"},
    {"id": "f", "name": "Foundational", "parents": ["root"]},
    {"id": "s", "name": "Selective", "parents": ["root"]},
    {"id": "sw", "name": "Selective Writing", "parents": ["root"]},
    {"id": "f1", "name": "Year 1", "parents": ["f"]},
    {"id": "s5", "name": "Year 5", "parents": ["s"]},
    {"id": "sw5", "name": "Year 5", "parents": ["sw"]},
    {"id": "f1t3", "name": "Term 3", "parents": ["f1"]},
    {"id": "f1t4", "name": "Term 4", "parents": ["f1"]},
    {"id": "f1x", "name": "Teacher answers", "parents": ["f1"]},
    {"id": "s5t4", "name": "Term 4", "parents": ["s5"]},
    {"id": "sw5t4", "name": "Term 4", "parents": ["sw5"]},
    {"id": "other", "name": "Term 4"},
]
FILES = [
    {"id": f"{folder}w{week}", "name": f"Week {week}.pdf", "parents": [folder]}
    for folder in ("f1t3", "f1t4", "f1x", "s5t4", "sw5t4", "other")
    for week in (1, 2)
] + [{"id": "loose", "name": "Week 1.pdf"}]


def teacher_ids(query, pick=teacher_booklets_for_request):
    booklets = all_term_booklets(FOLDERS, FILES, "root")
    return {b["id"] for b in pick(query, booklets, "Term 4")}


def test_teachers_get_every_class_year_and_term_folder_only():
    booklets = all_term_booklets(FOLDERS, FILES, "root")
    assert {b["id"][:-2] for b in booklets} == {"f1t3", "f1t4", "s5t4", "sw5t4"}
    assert booklets[0]["label"] == "Foundational, Year 1, Term 3: Week 1.pdf"


@pytest.mark.parametrize(
    "query, wanted",
    [
        ("week 1 booklet", {"f1t4w1", "s5t4w1", "sw5t4w1"}),
        ("year 1 week 1 booklet", {"f1t4w1"}),
        ("yr 1 term 3 week 2 booklet", {"f1t3w2"}),
        ("selective week 1 booklet", {"s5t4w1"}),
        ("selective writing year 5 week 1 booklet", {"sw5t4w1"}),
        ("year 9 week 1 booklet", set()),
    ],
)
def test_teacher_requests_use_the_class_year_and_term_they_name(query, wanted):
    assert teacher_ids(query) == wanted


def test_teacher_questions_use_everything_unless_narrowed():
    everything = teacher_ids("explain fractions", teacher_booklets_for_question)
    assert len(everything) == 8
    narrowed = teacher_ids("explain fractions for year 1", teacher_booklets_for_question)
    assert narrowed == {"f1t3w1", "f1t3w2", "f1t4w1", "f1t4w2"}


def test_teacher_access_needs_a_signed_teacher_login():
    source = MAIN.read_text(encoding="utf-8")
    functions = {
        node.name: ast.get_source_segment(source, node)
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    check = functions["get_logged_in_teacher"]
    assert 'getattr(request.state, "auth", None)' in check
    assert 'claims.get("kind") != "teacher"' in check
    assert "get_logged_in_teacher(request, db)" in functions["teacher_session"]
    for name in ("student_pdf_page", "student_pdf_search", "student_pdf_meta", "student_pdf"):
        assert "get_openable_booklets(request, student_id, db)" in functions[name]


def test_every_login_replaces_the_last_ones_token():
    # The website keeps the old token when a login returns none, so a student
    # who used an email code after a teacher was given the teacher's booklets.
    tree = ast.parse(MAIN.read_text(encoding="utf-8"))
    logins = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(
            isinstance(d, ast.Call) and d.args
            and getattr(d.args[0], "value", None)
            in {"/verify-otp", "/login", "/login-GemKidsAcademyChatbot"}
            for d in node.decorator_list
        )
    ]
    assert len(logins) == 3
    for login in logins:
        # A reply to a login is a dict with a "message"
        replies = [
            {key.value for key in node.keys if isinstance(key, ast.Constant)}
            for node in ast.walk(login) if isinstance(node, ast.Dict)
        ]
        replies = [reply for reply in replies if "message" in reply]
        assert replies
        assert all("access_token" in reply for reply in replies), login.name


def test_a_teacher_login_counts_only_for_the_teacher():
    source = MAIN.read_text(encoding="utf-8")
    assert "if teacher and student_id == teacher.username:" in source
    assert "if teacher and user_id != teacher.full_name:" in search_source()


def test_approved_access_lasts_seven_days():
    approved_at = datetime(2026, 12, 24, 7, 0)
    access = SimpleNamespace(status="approved", expires_at=access_end(approved_at))
    almost = approved_at + timedelta(days=7, seconds=-1)
    week_later = approved_at + timedelta(days=7)
    assert access_is_open(access, approved_at) and access_is_open(access, almost)
    assert not access_is_open(access, week_later)
    assert access_has_ended(access, week_later) and not access_has_ended(access, almost)


@pytest.mark.parametrize("status", ["pending", "declined"])
def test_only_an_approval_opens_a_booklet(status):
    access = SimpleNamespace(status=status, expires_at=None)
    assert not access_is_open(access, datetime(2026, 12, 24))


def test_teachers_open_the_current_term_and_ask_for_the_rest():
    functions = {
        node.name: ast.get_source_segment(MAIN.read_text(encoding="utf-8"), node)
        for node in ast.parse(MAIN.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef)
    }
    assert '"files": booklets,' not in functions["get_booklets_for_teacher"]
    assert "access_is_open(access, now)" in functions["get_booklets_for_teacher"]
    # Only an admin of the teacher's own centre sees and answers a request
    for name in ("list_booklet_access_requests", "decide_booklet_access"):
        assert "get_logged_in_centre_admin(request, db)" in functions[name]
        assert "BookletAccessRequest.center_code == admin.center_code" in functions[name]
    assert "get_logged_in_teacher(request, db)" in functions["request_booklet_access"]


@pytest.mark.parametrize("query", [
    "what topic are civered for term 3 week 1 ?",
    "What topics are covered in the term 3 week 1 booklet?",
    "summarise week 2",
    "what will I learn in week 5",
    "tell me about term 2",
])
def test_recognises_a_question_about_what_is_covered(query):
    assert asks_what_is_covered(query)


@pytest.mark.parametrize("query", [
    "fetch term 3 week 1 booklet",
    "week 1 booklet",
    "send me the pdf that covers week 1",
    "summarise page 5 of week 1",
    "explain question 3 from term 3 week 1",
    "what topics are there in fractions?",
    "Tom saves $5 in week 1 and $7 in week 2. How much is that?",
])
def test_leaves_other_questions_alone(query):
    assert not asks_what_is_covered(query)


NAMED = [
    {"id": f"t{term}w{week}{subject}", "term": f"term {term}",
     "name": f"Year 6 Foundational -{subject} (T{term}, W{week})_teacher copy.pdf"}
    for term in (3, 4) for week in (1, 3, 11) for subject in ("English", "Maths")
]


def ids_for(query):
    return [b["id"] for b in booklets_for_question(query, NAMED, "Term 4")]


def test_a_question_about_a_week_uses_that_weeks_booklets():
    # This was answered from Term 3, Week 3, and said nothing was found.
    assert ids_for("what topic are civered for term 3 week 1 ?") == ["t3w1English", "t3w1Maths"]
    assert ids_for("what topics are in week 11") == ["t4w11English", "t4w11Maths"]
    assert ids_for("topics for term 3 weeks 1 and 3") == [
        "t3w1English", "t3w1Maths", "t3w3English", "t3w3Maths"]
    assert ids_for("how did we do fractions in term 3 week 3") == ["t3w3English", "t3w3Maths"]


def test_never_describes_another_week_when_the_week_is_missing():
    assert ids_for("what topics are covered in term 3 week 9") == []


def test_other_questions_still_use_every_booklet():
    assert len(ids_for("explain fractions")) == len(NAMED)
    assert len(ids_for("in week 1 Tom saves $5, how much in 3 weeks?")) == len(NAMED)
    assert len(ids_for("what is term 50 of the sequence")) == len(NAMED)


def test_an_overview_shows_every_page_of_every_booklet():
    chunk = lambda page, index, text: {
        "page_number": page, "chunk_index": index, "chunk_text": text}
    long_booklet = [chunk(page, 0, "x" * 800) for page in range(1, 200)]
    text = booklet_overview([
        ("Long", long_booklet),
        ("Maths", [chunk(2, 0, "Angles"), chunk(1, 1, "more"), chunk(1, 0, "Fractions")]),
    ], max_characters=4000)
    assert len(text) < 4100
    assert text.endswith("BOOKLET: Maths\nPage 1: Fractions\nPage 2: Angles")


def test_a_page_question_that_names_the_booklet_is_explained():
    query = "Explain page 5 of the Week 3 booklet"
    assert wants_page_explained(query)
    assert not wants_page_explained("open page 5 of the week 3 booklet")
    assert not wants_page_explained("week 3 booklet")
    found = [b["id"] for b in booklets_for_page(query, NAMED, "Term 4")]
    assert found == ["t4w3English", "t4w3Maths"]
    assert len(booklets_for_page("explain page 5", NAMED, "Term 4")) == 6


def test_knows_when_a_page_question_names_another_booklet():
    booklets = all_term_booklets(FOLDERS, FILES, "root")
    assert names_a_booklet("explain page 5 of week 2", [])
    assert names_a_booklet("explain page 5 of year 5 selective", booklets)
    assert not names_a_booklet("explain page 6", booklets)


def test_the_open_page_is_saved_between_messages():
    # SQLAlchemy does not save a dict that was changed in place.
    source = search_source()
    assert "state = dict(conversation.conversation_state)" in source
    assert "conversation.conversation_state = state\n" not in source


def test_admins_see_which_class_and_year_folders_exist():
    folders = FOLDERS + [{"id": "f2", "name": " Year 2 ", "parents": ["f"]}]
    assert booklet_folders(folders, "root") == [
        {"program": "Foundational", "year": "Year 1", "terms": ["Term 3", "Term 4"]},
        {"program": "Foundational", "year": "Year 2", "terms": []},
        {"program": "Selective", "year": "Year 5", "terms": ["Term 4"]},
        {"program": "Selective Writing", "year": "Year 5", "terms": ["Term 4"]},
    ]


def test_only_a_centre_admin_may_list_the_folders():
    source = MAIN.read_text(encoding="utf-8")
    endpoint = source.split("def list_booklet_folders(")[1].split("@app.")[0]
    assert endpoint.index("get_logged_in_centre_admin(request, db)") < endpoint.index("list_drive_items(")


# Gem, 25 Dec 2026: states share their country's main folder. "Selective-VIC"
# and "Year 3-VIC" are Victoria's own, and it uses the plain folder otherwise.
STATE_FOLDERS = [
    {"id": i, "name": n, "parents": [p]} for i, n, p in [
        ("s", "Selective", "root"), ("sv", "Selective-VIC", "root"),
        ("f", "Foundational", "root"), ("ov", "Olympiad - vic", "root"),
        ("s5", "Year 5", "s"), ("s5t1", "Term 1", "s5"), ("s5t2", "Term 2", "s5"),
        ("sv5", "Year 5", "sv"), ("sv5t1", "Term 1", "sv5"), ("sv5t2", "Term 2", "sv5"),
        ("f3", "Year 3", "f"), ("f3t1", "Term 1", "f3"),
        ("f3v", "Year 3-VIC", "f"), ("f3vt1", "Term 1", "f3v"),
        ("o4", "Year 4", "ov"), ("o4t1", "Term 1", "o4"),
    ]
]
# Victoria's Selective Term 2 folder is made, but still empty.
STATE_FILES = [
    {"id": f"{folder}w1", "name": "Week 1.pdf", "mimeType": "application/pdf", "parents": [folder]}
    for folder in ("s5t1", "s5t2", "sv5t1", "f3t1", "f3vt1", "o4t1")
]


def student_ids(state, class_name, year):
    terms, _ = find_term_folders(
        lambda parent: [f for f in STATE_FOLDERS if parent in f["parents"]],
        "root", [class_name], year, "term 1", state,
    )
    files = [f for f in STATE_FILES if f["parents"][0] in terms]
    booklets, passed_over = booklets_in_folders(files, terms)
    assert all(b["term"] in ("term 1", "term 2") for b in booklets)
    return {b["id"] for b in booklets}, passed_over


@pytest.mark.parametrize("state, class_name, year, wanted, passed_over", [
    ("VIC", "selective", "year 5", {"sv5t1w1", "s5t2w1"}, {"s5t1w1"}),
    ("NSW", "selective", "year 5", {"s5t1w1", "s5t2w1"}, set()),
    ("", "selective", "year 5", {"s5t1w1", "s5t2w1"}, set()),
    ("VIC", "foundational", "year 3", {"f3vt1w1"}, {"f3t1w1"}),
    ("NSW", "foundational", "year 3", {"f3t1w1"}, set()),
    # A class that only Victoria has, typed with or without its state
    ("VIC", "olympiad", "year 4", {"o4t1w1"}, set()),
    ("VIC", "olympiad-vic", "year 4", {"o4t1w1"}, set()),
    ("NSW", "olympiad", "year 4", set(), set()),
])
def test_students_get_their_states_folder_first(state, class_name, year, wanted, passed_over):
    assert student_ids(state, class_name, year) == (wanted, passed_over)


@pytest.mark.parametrize("state, wanted", [
    ("VIC", {"sv5t1w1", "s5t2w1", "f3vt1w1", "o4t1w1"}),
    ("NSW", {"s5t1w1", "s5t2w1", "f3t1w1"}),
])
def test_teachers_get_their_states_folder_first(state, wanted):
    booklets = all_term_booklets(STATE_FOLDERS, STATE_FILES, "root", state)
    assert {b["id"] for b in booklets} == wanted
    # Only the plain names are ever shown.
    assert not any("vic" in (b["label"] + b["class"] + b["year"]).lower() for b in booklets)


def test_admins_see_their_own_states_folders_under_the_plain_name():
    def names(state):
        return [(f["program"], f["year"], f["terms"])
                for f in booklet_folders(STATE_FOLDERS, "root", state)]

    shared = [("Selective", "Year 5", ["Term 1", "Term 2"]), ("Foundational", "Year 3", ["Term 1"])]
    assert names("NSW") == shared
    assert names("VIC") == shared + [("Olympiad", "Year 4", ["Term 1"])]


def test_a_country_without_a_main_folder_has_no_booklets():
    # Never another country's.
    assert find_term_folders(FakeDrive(), None, ["foundational"], "year 1", "term 4") == ({}, None)
    assert all_term_booklets(FOLDERS, FILES, None) == []
    assert booklet_folders(FOLDERS, None) == []


def test_main_folders_come_from_settings():
    link = "https://drive.google.com/drive/folders/1AbC-dEf_123456?usp=sharing"
    settings = {"BOOKLETS_FOLDER_US": link, "BOOKLETS_FOLDER_NZ": "", "PATH": "/usr/bin"}
    assert main_folders(settings, "aussie") == {"AU": "aussie", "US": "1AbC-dEf_123456"}
    assert main_folders({"BOOKLETS_FOLDER_US": "1AbC-dEf_123456"}, "a")["US"] == "1AbC-dEf_123456"


@pytest.mark.parametrize("name, wanted", [
    ("Selective-VIC", ("Selective", "VIC")),
    (" Year 3 - vic ", ("Year 3", "VIC")),
    ("Year 3", ("Year 3", "")),
    ("One-to-one", ("One-to-one", "")),
    ("Pre-K", ("Pre-K", "")),
])
def test_state_at_the_end_of_a_folder_name(name, wanted):
    assert split_state(name) == wanted


def test_another_states_booklet_with_the_same_name_is_not_used():
    # Victoria's booklet has not been read yet, so only New South Wales' is there.
    chunks = [chunk("nsw-file", "Y1 Term 4.pdf")]
    assert match_chunks_to_booklets(chunks, [TERM_4], str.lower, {"nsw-file"}) == {}
