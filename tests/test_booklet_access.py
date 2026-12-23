"""Chatbot answers and links must only use booklets the viewer will open."""
import ast
from pathlib import Path

from booklet_access import find_term_folder, match_chunks_to_booklets

MAIN = Path(__file__).resolve().parents[1] / "main.py"

DRIVE = {
    "root": [("foundational", "Foundational "), ("selective", "Selective")],
    "foundational": [("f-y1", "Year 1"), ("f-y2", "Year 2")],
    "selective": [("s-y5", "Year 5")],
    "f-y1": [("f-y1-t3", "Term 3"), ("f-y1-t4", "Term 4")],
    "f-y2": [("f-y2-t4", "Term 4")],
    "s-y5": [("s-y5-t4", "Term 4")],
}


class FakeDrive:
    def __init__(self):
        self.listed = []

    def __call__(self, folder_id):
        self.listed.append(folder_id)
        return [{"id": i, "name": n} for i, n in DRIVE.get(folder_id, [])]


def test_finds_the_current_term_folder():
    drive = FakeDrive()
    found = find_term_folder(drive, "root", ["foundational"], "year 1", "term 4")
    assert found == ("f-y1-t4", "foundational")


def test_lists_only_the_students_own_folders():
    # Each listing is a slow call to Google, so other classes are not walked.
    drive = FakeDrive()
    find_term_folder(drive, "root", ["foundational"], "year 1", "term 4")
    assert drive.listed == ["root", "foundational", "f-y1"]


def test_tries_the_next_class_when_one_has_no_folder():
    found = find_term_folder(
        FakeDrive(), "root", ["chess", "foundational", "selective"], "year 5", "term 4"
    )
    assert found == ("s-y5-t4", "selective")


def test_no_folder_for_a_missing_term():
    found = find_term_folder(FakeDrive(), "root", ["foundational"], "year 2", "term 3")
    assert found == (None, None)


def link(file_id):
    return f"https://drive.google.com/file/d/{file_id}/view?usp=drivesdk"


def chunk(file_id, name):
    return {"pdf_name": name.lower(), "pdf_link": link(file_id) if file_id else ""}


TERM_4 = {"id": "t4-file", "name": "Y1 Term 4.pdf"}


def test_last_terms_booklet_is_not_used():
    # Gem's report, 24 Dec 2026: a Term 4 student was linked a Term 3 booklet.
    chunks = [chunk("t3-file", "Y1 Term 3.pdf"), chunk("t4-file", "Y1 Term 4.pdf")]
    assert match_chunks_to_booklets(chunks, [TERM_4], str.lower) == {1: TERM_4}


def test_same_named_booklet_of_another_class_is_not_used():
    chunks = [chunk("other-class", "Y1 Term 4.pdf"), chunk("t4-file", "Y1 Term 4.pdf")]
    assert match_chunks_to_booklets(chunks, [TERM_4], str.lower) == {1: TERM_4}


def test_booklet_uploaded_again_is_matched_by_name():
    for old_id in ("old-file", None):
        chunks = [chunk(old_id, "Y1 Term 4.pdf")]
        assert match_chunks_to_booklets(chunks, [TERM_4], str.lower) == {0: TERM_4}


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
    assert "for position in allowed_chunks:" in source
