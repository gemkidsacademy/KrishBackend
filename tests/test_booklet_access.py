"""Chatbot answers and links must only use booklets the viewer will open."""
import ast
from pathlib import Path

import pytest

from booklet_access import (
    booklets_for_request,
    current_term_booklets,
    find_term_folders,
    match_chunks_to_booklets,
    names_another_term,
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
