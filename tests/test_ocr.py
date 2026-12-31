"""Text recognition: running it, keeping it in step with the page image, and
exporting it. The engine is faked except in the live tests."""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from pipeline.stages.tool_spec import OcrUnavailable
from store.cache import ImageCache

W, H = 800, 1200


def _word(text, x, y, w=None, h=30, **extra):
    w = w or 14 * len(text)
    return {"bbox": (x, y, x + w, y + h), "text": text, **extra}


def _line(text, x, y, gap=12, h=30):
    out = []
    for token in text.split():
        out.append(_word(token, x, y, h=h))
        x = out[-1]["bbox"][2] + gap
    return out


def _ocr(text="Kept for Jesus", **extra) -> dict:
    from pipeline.stages.ocr.text_layout import layout_text
    full, blocks, words = layout_text(_line(text, 100, 200))
    return {"tool": "easyocr_tool", "params": {"lang": "en", "paragraph": True},
            "full_text": full, "blocks": blocks, "words": words,
            "structured_markup": None, "language_detected": "en",
            "confidence": 0.9, **extra}


@pytest.fixture
def book(tmp_path) -> dict:
    """A three-page project whose pages are processed but not read."""
    from store.book import new_project
    d = tmp_path / "My Book"
    d.mkdir()
    for i in range(3):
        Image.new("RGB", (W, H), "white").save(d / f"p{i}.png")
    project = new_project(str(d), sorted(d.glob("*.png"))).to_dict()
    cache = ImageCache(d / ".unshelve")
    for page in project["pages"]:
        cache.save_processed(page["filename"],
                             np.full((H, W, 3), 255, np.uint8))
    return project


def _cache(project) -> ImageCache:
    return ImageCache(Path(project["input_dir"]) / ".unshelve")


def _turn_on(project, tool="easyocr_tool"):
    cfg = next(c for c in project["stage_configs"] if c["stage"] == "ocr")
    cfg.update(enabled=True, tool_name=tool)


@pytest.fixture
def in_process(monkeypatch):
    """Run the worker process's jobs right here, so fakes reach them."""
    import pipeline.runner as runner
    from concurrent.futures import Future

    class Inline:
        def submit(self, fn, *args):
            future = Future()
            try:
                future.set_result(fn(*args))
            except Exception as exc:
                future.set_exception(exc)
            return future

    monkeypatch.setattr(runner, "_get_verify_executor", Inline)


@pytest.fixture
def fake_engine(monkeypatch, in_process):
    """EasyOCR's tool with a scripted run_ocr; counts the pages it reads."""
    from pipeline.registry import get_tool
    calls = []

    def run_ocr(image, params):
        calls.append(params)
        result = _ocr(f"Text of reading {len(calls)}")
        return {k: v for k, v in result.items() if k not in ("tool", "params")}

    monkeypatch.setitem(get_tool("ocr", "easyocr_tool"), "run_ocr", run_ocr)
    return calls


# ── Reading order ─────────────────────────────────────────────────────────────

def _layout(words, **kw):
    from pipeline.stages.ocr.text_layout import layout_text
    return layout_text(words, **kw)


PROSE = [
    (100, "The first paragraph runs over the full width of page"),
    (100, "and ends with a word broken over two lines by a hyp-"),
    (100, "hen."),
    (140, "The second one starts with an indent and also goes"),
    (100, "on until the very end of the line it is printed on."),
]


def test_paragraphs_and_split_words():
    words = [w for i, (x, t) in enumerate(PROSE) for w in _line(t, x, 100 + 44 * i)]
    np.random.default_rng(0).shuffle(words)      # engines give no fixed order
    text, blocks, ordered = _layout(words)
    first, second = text.split("\n\n")
    assert first.startswith("The first paragraph") and first.endswith("a hyphen.")
    assert second.startswith("The second one") and second.endswith("printed on.")
    assert [b["text"] for b in blocks] == [first, second]
    assert [w["text"] for w in ordered] == " ".join(t for _, t in PROSE).split()
    assert len({w["line"] for w in ordered}) == len(PROSE)


def test_ungrouped_keeps_printed_lines():
    words = [w for i, (x, t) in enumerate(PROSE) for w in _line(t, x, 100 + 44 * i)]
    text, blocks, _ = _layout(words, paragraphs=False)
    assert text.splitlines() == [t for _, t in PROSE]
    assert len(blocks) == len(PROSE)


def test_sloping_line_stays_whole():
    words = _line("one two three four five six seven eight nine ten", 50, 100)
    for i, w in enumerate(words):
        x0, y0, x1, y1 = w["bbox"]
        w["bbox"] = (x0, y0 + 6 * i, x1, y1 + 6 * i)    # falls 54 px in all
    _, _, ordered = _layout(words)
    assert {w["line"] for w in ordered} == {0}


def test_closing_quote_joins_its_line():
    line = _line("He said I never have", 50, 100, h=60)
    x = line[-1]["bbox"][2] + 2
    _, _, ordered = _layout(line + [_word('"', x, 96, w=15, h=26)])
    assert [w["line"] for w in ordered] == [0] * 6


def test_columns_read_one_after_the_other():
    words = _line("194 General Index", 50, 40)
    for i in range(10):
        words += _line(f"left entry {i}, 1{i}", 50, 120 + 44 * i)
        words += _line(f"right entry {i}, 2{i}", 450, 120 + 44 * i)
    text, _, _ = _layout(words, paragraphs=False)
    lines = text.splitlines()
    assert lines[0] == "194 General Index"
    assert [l.split()[0] for l in lines[1:]] == ["left"] * 10 + ["right"] * 10


def test_three_columns_read_one_after_the_other():
    words = _line("194 General Index", 50, 40)
    for i in range(10):
        for x, name in ((50, "left"), (400, "middle"), (750, "right")):
            words += _line(f"{name} {'entry'[:1 + i % 5]} of {i}, 1{i}", x,
                           120 + 44 * i)
    text, _, _ = _layout(words, paragraphs=False)
    lines = text.splitlines()
    assert lines[0] == "194 General Index"
    assert [l.split()[0] for l in lines[1:]] \
        == ["left"] * 10 + ["middle"] * 10 + ["right"] * 10


def _passages(columns, rows=14, top=200, pages=None):
    """An index of short entries: a reference, a gap, the page numbers. *pages*
    sets the page numbers in a column of their own, so far from the entry."""
    words = []
    for i in range(rows):
        for n, x in enumerate(columns, 1):
            entry = _line(f"{n}:{i}{'-19' * (i % 3 == 0)}", x, top + 44 * i)
            at = x + pages if pages else entry[-1]["bbox"][2] + 34
            words += entry + _line(f"{30 + i}{', 162n14' * (i % 5 == 0)}", at,
                                   top + 44 * i)
    return words


def _lines(words):
    return _layout(words, paragraphs=False)[0].splitlines()


@pytest.mark.parametrize("columns", [(50, 600), (50, 450, 850)])
def test_an_index_of_short_entries_is_read_by_column(columns):
    lines = _lines(_line("Index of Passages Cited", 300, 40, h=50)
                   + _passages(columns))
    assert lines[0] == "Index of Passages Cited"
    assert lines[1:3] == ["1:0-19 30, 162n14", "1:1 31"]
    assert [int(l[0]) for l in lines[1:]] \
        == [n for n in range(1, len(columns) + 1) for _ in range(14)]


def test_page_numbers_in_a_column_of_their_own_stay_with_their_entries():
    lines = _lines(_passages((50, 700), pages=330))
    assert lines[1] == "1:1 31" and lines[15] == "2:1 31"


def test_a_heading_with_a_space_at_the_gutter_stays_whole():
    words = _passages((50, 600)) + _passages((50, 600), top=1000)
    heading = [_word("Extra-Biblical", 330, 900, w=200, h=40),
               _word("Literature", 542, 900, w=140, h=40)]
    lines = _lines(words + heading)
    assert lines[28] == "Extra-Biblical Literature"


def test_a_heading_above_one_of_the_columns_comes_first():
    heading = _line("Old Testament", 440, 80)
    assert _lines(heading + _passages((50, 450, 850)))[:2] \
        == ["Old Testament", "1:0-19 30, 162n14"]


def test_a_long_line_that_reaches_over_the_gutter_stays_in_its_column():
    words = [w for w in _passages((50, 600))
             if not (w["bbox"][1] == 200 + 44 * 6 and w["bbox"][0] < 600)]
    words += [_word("1:6", 50, 464), _word("36,", 126, 464),
              *_line("154-56, 159, 165, 220,", 180, 464, gap=8)]
    assert max(w["bbox"][2] for w in words if w["text"] == "220,") < 590
    lines = _lines(words)
    assert lines[6] == "1:6 36, 154-56, 159, 165, 220,"
    assert lines[20] == "2:6-19 36"


def _last_page(gap):
    """The end of an index: few lines, and those on the right stand further
    apart, so that only some are level with one on the left."""
    left = [w for i in range(12) for w in _line(f"left entry of {i}, 1{i}",
                                                50, 200 + 44 * i)]
    x = max(w["bbox"][2] for w in left) + gap
    return left + [w for i in range(6) for w in _line(
        f"right entry {i}, 2{i}", x, 200 + 88 * i)]


def test_short_columns_are_read_one_after_the_other():
    lines = _lines(_last_page(gap=50))
    assert [l.split()[0] for l in lines] == ["left"] * 12 + ["right"] * 6


def test_a_few_spaces_below_one_another_are_no_gutter():
    lines = _lines(_last_page(gap=20))
    assert lines[0] == "left entry of 0, 10 right entry 0, 20"


def test_a_word_that_begins_just_before_the_gutter_is_in_the_right_column():
    """Where the page leans, the gutter found can lie within the first word of
    a line or two."""
    from pipeline.stages.ocr.text_layout import _gutters, _in_columns
    words = _passages((50, 600))
    gutter = _gutters(words)._replace(x=601.0)
    header, left, right = _in_columns(
        _line("Index of Passages Cited", 300, 40, h=50) + words, gutter)
    assert len(header) == 1
    assert {line[0]["text"][0] for line in left} == {"1"}
    assert {line[0]["text"][0] for line in right} == {"2"}


def test_a_running_header_that_ends_over_the_gutter_stays_whole():
    from pipeline.stages.ocr.text_layout import _gutters, _in_columns
    words = _passages((50, 600))
    x = _gutters(words).x
    header = [_word("408", 50, 80), _word("Index", int(x) - 5, 80, w=90)]
    first = _in_columns(header + words, _gutters(words))[0][0]
    assert [w["text"] for w in first] == ["408", "Index"]


def test_a_column_with_a_gap_of_its_own_stays_whole():
    """Such as names with something beside them, next to a column of text."""
    words = []
    for i in range(12):
        words += _line(f"a {'line'[:1 + i % 4]} of text that is "
                       f"{'wide'[:4 - i % 4]}", 50, 100 + 44 * i)
        words += _line("name", 620, 100 + 44 * i)
        words += _line("date", 760, 100 + 44 * i)
    text, _, _ = _layout(words, paragraphs=False)
    assert "name date" in text.splitlines()


def test_contents_page_numbers_stay_with_their_titles():
    words = []
    for i in range(12):
        words += _line(f"Chapter {i} about things", 50, 100 + 44 * i)
        words.append(_word(str(10 * i + 7), 700, 100 + 44 * i))
    text, _, _ = _layout(words, paragraphs=False)
    assert text.splitlines()[3] == "Chapter 3 about things 37"


def test_empty_page():
    assert _layout([]) == ("", [], [])


# ── Engines ───────────────────────────────────────────────────────────────────

def test_every_ocr_tool_can_run():
    from pipeline.registry import REGISTRY
    assert all(callable(t.get("run_ocr")) for t in REGISTRY["ocr"])


def test_tesseract_words_become_paragraphs(monkeypatch):
    import pytesseract
    from pipeline.stages.ocr.tesseract_tool import run_ocr
    data = {"text": ["", "Hello", "wor-", "ld", "Bye"],
            "conf": ["-1", "90", "80", "70", 96.5],
            "block_num": [1, 1, 1, 1, 2], "par_num": [0, 1, 1, 1, 1],
            "line_num": [0, 1, 1, 2, 1],
            "left": [0, 10, 80, 10, 10], "top": [0, 10, 10, 50, 120],
            "width": [500, 60, 50, 30, 40], "height": [500, 20, 20, 20, 20]}
    monkeypatch.setattr(pytesseract, "image_to_data", lambda *a, **k: data)
    out = run_ocr(np.zeros((9, 9, 3), np.uint8), {})
    assert out["full_text"] == "Hello world\n\nBye"
    assert [w["line"] for w in out["words"]] == [0, 0, 1, 2]
    assert out["words"][0]["bbox"] == (10, 10, 70, 30)


def test_missing_tesseract_is_an_error_not_text(monkeypatch):
    import pytesseract
    from pipeline.stages.ocr.tesseract_tool import run_ocr

    def missing(*a, **k):
        raise pytesseract.TesseractNotFoundError()
    monkeypatch.setattr(pytesseract, "image_to_data", missing)
    with pytest.raises(OcrUnavailable, match="not installed.*PP-OCRv6"):
        run_ocr(np.zeros((9, 9, 3), np.uint8), {})


@pytest.mark.parametrize("old", ["tesseract_tool", "easyocr_tool"])
def test_unused_old_default_moves_to_the_new_one(old):
    from store.book import merge_missing_stages
    from store.project import Project, StageConfig
    for enabled, params, expected in ((False, {}, "ppocr_tool"),
                                      (True, {}, old),
                                      (False, {"lang": "fr"}, old)):
        project = Project(stage_configs=[StageConfig(
            stage="ocr", tool_name=old, params=params, enabled=enabled)])
        merge_missing_stages(project)
        assert project.stage_configs[-1].tool_name == expected


def _print(*spans, h=100, w=400):
    """A white strip with black "words" from x to x, 20 to 60 px down."""
    image = np.full((h, w, 3), 255, np.uint8)
    for x0, x1 in spans:
        image[20:60, x0:x1] = 0
    return image


def _fit(boxes, image):
    from pipeline.stages.ocr.word_boxes import fit_to_print, ink_mask
    words = [{"bbox": (x0, 10, x1, 64), "text": "word"} for x0, x1 in boxes]
    return [w["bbox"] for w in fit_to_print([words], ink_mask(image))[0]]


def test_word_boxes_move_to_the_gaps():
    # Shifted right by 8 px, as PP-OCR's boxes are
    boxes = _fit([(58, 128), (158, 238)], _print((50, 120), (150, 230)))
    assert [(b[0], b[2]) for b in boxes] == [(50, 120), (150, 230)]
    assert len({(b[1], b[3]) for b in boxes}) == 1      # the line stays level
    assert 10 < boxes[0][1] <= 20 and 60 <= boxes[0][3] < 64


def test_word_box_does_not_swallow_a_narrow_neighbour():
    # "is a" with 4 px between the words and a wide space after them
    first, second = _fit([(57, 97), (101, 109)], _print((50, 90), (94, 104)))
    assert (first[0], first[2]) == (50, 90)
    assert second[0] == 94 and second[2] >= 104


def test_word_boxes_stay_without_a_gap_to_move_to():
    for image in (_print((0, 400)), _print()):          # all ink, no ink
        assert [(b[0], b[2]) for b in _fit([(58, 128)], image)] == [(58, 128)]


def _fixed(*lines):
    """Lines of words after the word fixes, joined up again."""
    from pipeline.stages.ocr.word_boxes import ink_mask
    from pipeline.stages.ocr.word_fixes import fix_words
    words = [[{"bbox": (100 * i, 10, 100 * i + 90, 64), "text": t}
              for i, t in enumerate(line.split())] for line in lines]
    return [" ".join(w["text"] for w in line)
            for line in fix_words(words, ink_mask(_print()))]


@pytest.mark.parametrize("read, meant", [
    ("the ofJesus ofjustification, ofthe ofa",
     "the of Jesus of justification, of the of a"),
    ("the ofsin offaith of'sons' ifsomeone If“many”",
     "the of sin of faith of 'sons' if someone If “many”"),
    ("world.”Jeremias Two?”Reformed end.The", "world.” Jeremias Two?” Reformed end. The"),
    ("grace,which all,”and", "grace, which all,” and"),
    ("W.Torrance J.V.Fesko StanleyJ. Grenz",
     "W. Torrance J.V. Fesko Stanley J. Grenz"),
    ("“many”is the“many”", "“many” is the “many”"),
    # A straight mark closes the quotation that is open, or opens one
    ('"The Works,"trans. said,"God', '"The Works," trans. said, "God'),
    ("the LoRD LoRD's G0D", "the LORD LORD's GOD"),
])
def test_word_fixes(read, meant):
    assert _fixed(read) == [meant]


def test_quotation_runs_on_to_the_next_line():
    assert _fixed('he wrote "The Works', 'of Arminius,"trans. by') \
        == ['he wrote "The Works', 'of Arminius," trans. by']


@pytest.mark.parametrize("text", [
    "the offer offered offends office off offspring often oftentimes iffy ifs",
    "the Ph.D. PhD. D.Phil. M.Div. e.g., (i.e., p.m. U.S. D.D.,” J.V.",
    "the 1:14; (11:16,28), 1b,2 1,000 3.3.5-8 world,”³ sin,”²³ own.”38",
    "the God’s don’t Arminius's McCall Lord God www.One.Two a@b.Com",
    "la oferta oficial",                     # a page that is not in English
])
def test_word_fixes_leave_the_rest_alone(text):
    assert _fixed(text) == [text]


def test_split_word_is_cut_at_the_white_gap():
    from pipeline.stages.ocr.word_boxes import ink_mask
    from pipeline.stages.ocr.word_fixes import fix_words
    ink = ink_mask(_print((50, 90), (102, 200)))
    words = [[{"bbox": (50, 10, 200, 64), "text": t}]
             for t in ("ofJesus", "the")]
    first, second = fix_words(words, ink)[0]
    assert (first["text"], second["text"]) == ("of", "Jesus")
    assert first["bbox"][0] == 50 and second["bbox"][2] == 200
    assert 90 <= first["bbox"][2] == second["bbox"][0] <= 102


def _type(*parts, w=900):
    """A page with a line of large print between two others. *parts* are texts
    on the line and (text,) raised above it, 26 px high to its 60."""
    image = Image.new("RGB", (w, 300), "white")
    draw = ImageDraw.Draw(image)
    big, small = ImageFont.load_default(size=60), ImageFont.load_default(size=38)
    for y in (60, 240):
        draw.text((40, y), "more words around it", "black", big, anchor="ls")
    x, boxes = 40, []
    for part in parts:
        text, font, y = ((part[0], small, 132) if isinstance(part, tuple)
                         else (part, big, 150))
        draw.text((x, y), text, "black", font, anchor="ls")
        boxes.append(draw.textbbox((x, y), text, font, anchor="ls"))
        x += draw.textlength(text, font) + 3
    return np.array(image), boxes


def _take(image, *answers):
    """The marks take_marks finds when the reader gives *answers*, how many
    pictures the reader was shown, and the page without the marks."""
    from pipeline.stages.ocr.footnote_marks import take_marks
    from pipeline.stages.ocr.word_boxes import ink_mask
    shown = []

    def read(images):
        shown.extend(images)
        return list(answers)[:len(images)] or [("7", 1.0)] * len(images)
    marks, clean, ink = take_marks(image, ink_mask(image), read)
    assert (ink == ink_mask(clean)).all()
    return marks, len(shown), clean


def test_raised_number_is_read_alone_and_taken_off_the_page():
    image, boxes = _type("grace.", ("42",), " But now")
    original = image.copy()
    (mark,), shown, clean = _take(image, ("42", 0.99))
    assert mark["text"] == "42" and shown == 1
    assert np.abs(np.subtract(mark["bbox"], boxes[1])).max() <= 3
    without, _ = _type("grace.")
    x = int(boxes[1][2]) + 2
    assert (clean[:, :x] == without[:, :x])[90:160].all()
    assert (image == original).all()


@pytest.mark.parametrize("answer", [
    ("42", 0.5), ("4", 0.92), ("a", 1.0), ("0", 1.0), ("1234", 1.0), ("", 0.0)])
def test_doubtful_raised_mark_stays_on_the_page(answer):
    image, _ = _type("grace.", ("42",), " But now")
    marks, shown, clean = _take(image, answer)
    assert (marks, shown) == ([], 1) and (clean == image).all()


@pytest.mark.parametrize("text", [
    "grace? But now", "grace! But now", "it is in his ink",
    "\u201cgrace\u201d But", "in 1987 we saw 42", "H2O and x-ray: a, b; c"])
def test_ordinary_print_holds_no_raised_numbers(text):
    image, _ = _type(text)
    assert _take(image)[0] == []


def test_number_that_runs_into_its_word_is_left_alone():
    image, boxes = _type(("19",), "Ibid and more")
    assert len(_take(image, ("19", 1.0))[0]) == 1
    # The 9 now touches the I, so only the 1 is a piece of its own
    image[112:116, int(boxes[0][2]) - 6:int(boxes[1][0]) + 8] = 0
    assert _take(image, ("1", 1.0))[0] == []


def test_raised_shapes_on_dark_covers_are_ignored():
    image, _ = _type("grace.", ("42",), " But now")
    image[image > 128] = 170
    assert _take(image)[1] == 0


@pytest.mark.parametrize("x, words", [
    (152, ["grace.7", "But"]),          # closes a sentence
    (274, ["grace.", "7But"]),          # tight in front of a footnote
    (255, ["grace.", "7", "But"]),      # in front of it with a space
    (600, ["grace.", "But", "7"])])     # beside no word
def test_raised_number_goes_back_to_its_word(x, words):
    from pipeline.stages.ocr.footnote_marks import put_back
    page = [_word("grace.", 50, 100, 100), _word("But", 292, 100, 60),
            _word("below", x, 200, 60)]
    out = put_back(page, [{"bbox": (x, 98, x + 14, 118), "text": "7"}])
    assert [w["text"] for w in sorted(out, key=lambda w: w["bbox"][0])
            if w["text"] != "below"] == words
    assert "7" not in "".join(w["text"] for w in page)


@pytest.fixture
def fake_rapidocr(monkeypatch):
    """The PP-OCRv6 tool reading scripted lines of (text, x0, x1)."""
    from types import SimpleNamespace
    from pipeline.stages.ocr import ppocr_tool

    def read(*lines):
        results = tuple(
            tuple((text, 0.9, [[x0, y], [x1, y], [x1, y + 40], [x0, y + 40]])
                  for text, x0, x1 in line)
            for y, line in zip(range(100, 2000, 60), lines))
        boxes = [[(line[0][2][0][0], line[0][2][0][1]),
                  (line[-1][2][1][0], line[-1][2][1][1]),
                  (line[-1][2][2][0], line[-1][2][2][1]),
                  (line[0][2][3][0], line[0][2][3][1])] for line in results]

        class Engine:
            unread = 0

            def __call__(self, image, text_score):
                return SimpleNamespace(boxes=boxes, word_results=results,
                                       scores=[0.9] * len(results))
        monkeypatch.setattr(ppocr_tool, "_load_engine", Engine)
        return ppocr_tool.run_ocr(np.full((H, W, 3), 255, np.uint8), {})
    return read


def test_ppocr_words_become_text(fake_rapidocr):
    out = fake_rapidocr([("Hello", 50, 150), ("wor-", 170, 250)],
                        [("ld", 50, 90), (" ", 100, 110)])
    assert out["full_text"] == "Hello world"
    assert [w["line"] for w in out["words"]] == [0, 0, 1]
    assert out["confidence"] == 0.9


def test_ppocr_puts_no_spaces_into_chinese(fake_rapidocr):
    out = fake_rapidocr([("漢", 50, 90), ("字", 95, 135)])
    assert out["full_text"] == "漢字"


def test_live_ppocr_page_without_text():
    from pipeline.stages.ocr import ppocr_tool
    out = ppocr_tool.run_ocr(np.full((H, W, 3), 255, np.uint8), {})
    assert (out["full_text"], out["words"], out["confidence"]) == ("", [], None)


def test_live_ppocr_reads_raised_numbers():
    from pipeline.stages.ocr import ppocr_tool
    image, _ = _type("full of grace.", ("17",), " But now")
    out = ppocr_tool.run_ocr(image, {})
    assert "full of grace.17 But now" in out["full_text"]


def _printed(text, x, y, score=0.99, step=20, slope=0.0):
    """A Line of words, *step* pixels a letter."""
    from pipeline.stages.ocr.curved_lines import Line
    words, at = [], x
    for word in text.split():
        end, up = at + step * len(word), y + slope * (at - x)
        words.append((word, score, [(at, up), (end, up),
                                    (end, up + 40), (at, up + 40)]))
        at = end + step
    (a, _, _, d), (_, b, c, _) = words[0][2], words[-1][2]
    return Line(np.array([a, b, c, d], float), score, words)


def _reader(printed, width):
    """Reads what is wholly inside of a strip, so that the strips are read
    well; the page in one piece (*width* pixels) as nothing."""
    def read(strip):
        x0, x1 = int(strip[0, 0]), int(strip[0, -1]) + 1
        assert x1 - x0 < width
        lines = []
        for line in printed:
            words = [(t, s, [(x - x0, y) for x, y in c])
                     for t, s, c in line.words
                     if c[0][0] >= x0 and c[1][0] <= x1]
            if words:
                (a, _, _, d), (_, b, c, _) = words[0][2], words[-1][2]
                lines.append(line._replace(
                    corners=np.array([a, b, c, d], float), words=words))
        return lines
    return read


_LONG = "the quick brown fox jumps over the lazy dog and runs into the wood"


def _mended(printed, whole):
    from pipeline.stages.ocr.curved_lines import mended
    width = 1500
    image = np.tile(np.arange(width), (400, 1))
    return [" ".join(w[0] for w in line.words)
            for line in mended(image, whole, _reader(printed, width))]


def test_a_line_read_badly_is_put_together_from_strips():
    first, second = _printed(_LONG, 50, 100), _printed(_LONG[4:], 50, 160)
    jumbled = _printed("tqe ck bf", 50, 160, score=0.6, step=140)
    assert _mended([first, second], [first, jumbled]) == [_LONG, _LONG[4:]]


def test_a_line_not_read_at_all_comes_in_at_its_place():
    lines = [_printed(_LONG[i:], 50, 100 + 60 * k, slope=0.02)
             for k, i in enumerate((0, 4, 10))]
    assert _mended(lines, [lines[0], lines[2]]) \
        == [_LONG, _LONG[4:], _LONG[10:]]


def test_a_line_that_strips_read_no_better_stays():
    greek = _printed("\u1f10\u03bd \u1f00\u03c1\u03c7\u1fc7 \u1f26\u03bd", 50, 100, score=0.7, step=60)
    other = _printed("ev apxn nv", 50, 100, score=0.72, step=60)
    assert _mended([other], [greek]) == ["\u1f10\u03bd \u1f00\u03c1\u03c7\u1fc7 \u1f26\u03bd"]


@pytest.mark.parametrize("score, text", [(0.7, "3"), (0.9, "w")])
def test_a_smudge_does_not_become_a_letter(score, text):
    """What could not be read at all has to be read surely in the strips."""
    smudge = _printed("3", 50, 100, score=0.4)
    assert _mended([_printed("w", 50, 100, score=score)], [smudge]) == [text]


def test_print_outside_of_all_lines_is_noticed():
    from pipeline.stages.ocr.curved_lines import left_out
    lines = [_printed(_LONG, 50, 100), _printed(_LONG, 50, 160)]
    ink = np.zeros((400, 1500), bool)
    for y in (110, 170):
        for x in range(50, 1300, 20):
            ink[y:y + 20, x:x + 12] = True
    assert not left_out(ink, lines)
    assert left_out(ink, lines[:1])
    ink[170:190] = False
    ink[170:174, ::30] = True           # specks
    assert not left_out(ink, lines[:1])


def test_a_page_where_nothing_was_found_is_looked_at_too():
    from pipeline.stages.ocr.curved_lines import left_out
    ink = np.zeros((3500, 2300), bool)
    assert not left_out(ink, [])
    for x in range(300, 1500, 30):
        ink[1000:1035, x:x + 18] = True
    assert left_out(ink, [])


def test_live_ppocr_reads_curved_lines():
    """Print that sinks by more than half a line at both edges of the page. In
    one piece it is read as gibberish."""
    from pipeline.stages.ocr import ppocr_tool
    h, w = 1200, 2000
    page = Image.new("RGB", (w, h), "white")
    draw, font = ImageDraw.Draw(page), ImageFont.truetype("times.ttf", 50)
    for i in range(12):
        draw.text((120, 150 + 70 * i), "It was the best of times, it was the "
                  "worst of times, it was the age of wisdom", "black", font)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32),
                       np.arange(h, dtype=np.float32))
    bent = cv2.remap(np.array(page), x, y - 40 * (2 * x / w - 1) ** 2,
                     cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    text = ppocr_tool.run_ocr(bent, {})["full_text"]
    assert [text.count(words) for words in (
        "best of times", "worst of times", "age of wisdom")] == [12, 12, 12]


def test_failed_model_download_is_reported_at_once(monkeypatch):
    import rapidocr
    from pipeline.stages.ocr import ppocr_tool

    def offline(self):
        raise ConnectionError("no route")
    monkeypatch.setattr(ppocr_tool, "_engine", None)
    monkeypatch.setattr(rapidocr.RapidOCR, "_load_rec_model", offline)
    for _ in range(2):
        with pytest.raises(OcrUnavailable, match="internet connection"):
            ppocr_tool.run_ocr(np.zeros((9, 9, 3), np.uint8), {})


def test_ppocr_that_cannot_load_is_an_error_not_text(monkeypatch):
    from pipeline.stages.ocr import ppocr_tool

    def offline():
        raise ConnectionError("no route")
    monkeypatch.setattr(ppocr_tool, "_load_engine", offline)
    with pytest.raises(OcrUnavailable, match="internet connection"):
        ppocr_tool.run_ocr(np.zeros((9, 9, 3), np.uint8), {})


# ── Running it ────────────────────────────────────────────────────────────────

def _recognise(project, **kw):
    from pipeline.runner import recognise_text
    return recognise_text(project["input_dir"], project["pages"],
                          project["stage_configs"], **kw)


def test_nothing_runs_while_the_stage_is_off(book, fake_engine):
    assert _recognise(book) is None
    assert fake_engine == []


def test_reads_each_page_once(book, fake_engine):
    _turn_on(book)
    book["pages"][1]["is_blank"] = True
    progress = []
    assert _recognise(book, progress=lambda *a: progress.append(a)) is None
    assert progress == [(0, 2), (1, 2), (2, 2)]
    cache = _cache(book)
    assert cache.load_ocr("p0.png")["full_text"] == "Text of reading 1"
    assert cache.load_ocr("p1.png") is None

    _recognise(book)
    assert len(fake_engine) == 2                      # nothing new to read
    cfg = next(c for c in book["stage_configs"] if c["stage"] == "ocr")
    cfg["params"] = {"lang": "fr"}
    _recognise(book)
    assert [p["lang"] for p in fake_engine] == ["en", "en", "fr", "fr"]


def test_new_image_drops_old_text(book, fake_engine):
    _turn_on(book)
    _recognise(book)
    cache = _cache(book)
    cache.save_processed("p1.png", np.zeros((H, W, 3), np.uint8))
    assert cache.load_ocr("p1.png") is None
    _recognise(book)
    assert cache.load_ocr("p1.png")["full_text"] == "Text of reading 4"


@pytest.mark.parametrize("how", ["process", "edit", "reset", "margins"])
def test_every_way_of_reprocessing_drops_old_text(book, how):
    from pipeline.book.margins import renormalize_page
    from pipeline.runner import (process_page, reapply_page_with_override,
                                 reset_page)
    d, configs = Path(book["input_dir"]), book["stage_configs"]
    cache, name = _cache(book), "p0.png"
    page = np.full((H, W, 3), 235, np.uint8)
    for y in range(200, 1000, 40):
        page[y:y + 14, 150:650] = 30
    Image.fromarray(page).save(d / name)
    out = process_page(page, configs, file_path=str(d / name),
                       cache_dir=cache.cache_dir, filename=name)
    from store.project import store_transforms
    stored = store_transforms(out)
    cache.save_ocr(name, _ocr("stale"))

    if how == "process":
        process_page(page, configs, file_path=str(d / name),
                     cache_dir=cache.cache_dir, filename=name)
    elif how == "edit":
        reapply_page_with_override(d, name, configs, stored, "deskew", None)
    elif how == "reset":
        reset_page(d, name, configs)
    else:
        renormalize_page(str(d), name, [30, 30, 30, 30], configs)
    assert cache.load_ocr(name) is None


def test_failures_are_reported_and_leave_no_text(book, monkeypatch, in_process):
    from pipeline.registry import get_tool
    seen = []

    def run_ocr(image, params):
        seen.append(1)
        if len(seen) == 2:
            raise ValueError("boom")
        return _ocr()
    monkeypatch.setitem(get_tool("ocr", "easyocr_tool"), "run_ocr", run_ocr)
    _turn_on(book)
    assert _recognise(book) == "Text recognition failed on 1 page(s): boom"
    cache = _cache(book)
    assert [cache.load_ocr(f"p{i}.png") is None for i in range(3)] \
        == [False, True, False]


def test_unavailable_engine_stops_at_once(book, monkeypatch, in_process):
    from pipeline.registry import get_tool
    seen = []

    def run_ocr(image, params):
        seen.append(1)
        raise OcrUnavailable("not here")
    monkeypatch.setitem(get_tool("ocr", "easyocr_tool"), "run_ocr", run_ocr)
    _turn_on(book)
    assert _recognise(book) == "not here"
    assert len(seen) == 1


def test_crashed_process_is_replaced(book, monkeypatch):
    import pipeline.runner as runner
    from concurrent.futures.process import BrokenProcessPool

    class Broken:
        def submit(self, *a):
            raise BrokenProcessPool("died")
    monkeypatch.setattr(runner, "_verify_executor", Broken())
    _turn_on(book)
    assert "stopped unexpectedly" in _recognise(book)
    assert runner._verify_executor is None


def test_batch_run_reads_text_last(book, fake_engine, monkeypatch):
    """process_all runs the OCR pass after every pass that can still change a
    page, and only when the stage is on."""
    import queue
    import pipeline.runner as runner
    order = []
    for name in ("_normalize_margins", "_detect_blank_pages",
                 "_verify_page_numbers"):
        monkeypatch.setattr(runner, name,
                            lambda *a, _n=name, **k: order.append(_n))
    book_pages, batch = book["pages"], {**book, "pages": []}
    for on in (False, True):
        if on:
            _turn_on(book)
        q = queue.Queue()
        runner.process_all(batch, book["stage_configs"], q,
                           all_pages=book_pages)
        types = [m["type"] for m in list(q.queue)]
        assert types[-1] == "done"
        assert ("text_progress" in types) is on
    assert len(order) == 6 and len(fake_engine) == 3


def test_progress_and_errors_are_reported(monkeypatch):
    import queue
    import runtime
    q = queue.Queue()
    monkeypatch.setattr(runtime, "_pipeline_queue", q)
    monkeypatch.setattr(runtime, "_pipeline_state", {
        **runtime._fresh_state(running=True, text_on=True)})
    q.put({"type": "text_progress", "done": 2, "total": 3})
    snapshot = runtime.poll_pipeline()[0]
    assert (snapshot["phase"], snapshot["text_done"]) == ("text", 2)

    q.put({"type": "text_error", "error": "Tesseract is not installed"})
    q.put({"type": "done"})
    assert "Tesseract is not installed" in str(runtime.poll_pipeline())


# ── Exports ───────────────────────────────────────────────────────────────────

TEXTS = ["Kept for Jesus", "“Never” cast out — sure", "The café & the <sower>"]


@pytest.fixture
def read_book(book):
    for page, text in zip(book["pages"], TEXTS):
        _cache(book).save_ocr(page["filename"], _ocr(text))
    return book


PDF = {"page_size": "A4", "margin_left": 10, "margin_right": 10,
       "margin_top": 10, "margin_bottom": 10, "include_ocr_layer": True}


def _export(kind, project, out: Path):
    if kind == "text":
        from exporters.text_exporter import export_text
        return export_text(project, {}, out)
    if kind == "epub":
        from exporters.epub_exporter import export_epub
        return export_epub(project, {}, out / "b.epub")
    from exporters.pdf_exporter import export_pdf
    return export_pdf(project, PDF, out / "b.pdf")


def _content(kind, path) -> str:
    if kind == "text":
        return path.read_text(encoding="utf-8")
    if kind == "epub":
        import html
        with zipfile.ZipFile(path) as z:
            return html.unescape("".join(
                re.sub(r"<[^>]+>", " ", z.read(n).decode("utf-8"))
                for n in sorted(z.namelist())
                if re.search(r"(front|chapter_\d+)\.xhtml$", n)))
    from pypdf import PdfReader
    return "\n".join(p.extract_text() for p in PdfReader(path).pages)


@pytest.mark.parametrize("kind", ["text", "epub", "pdf"])
def test_exports_hold_the_text(kind, read_book, tmp_path):
    path, warning = _export(kind, read_book, tmp_path)
    assert warning is None
    content = " ".join(_content(kind, path).split())
    for text in TEXTS:
        assert text in content


@pytest.mark.parametrize("kind", ["text", "epub", "pdf"])
def test_exports_warn_about_missing_pages(kind, read_book, tmp_path):
    _cache(read_book).ocr_path("p1.png").unlink()
    path, warning = _export(kind, read_book, tmp_path)
    assert path.exists()
    assert "1 of 3 pages have no recognised text: 2." in warning


@pytest.mark.parametrize("kind", ["text", "epub", "pdf"])
def test_exports_without_any_text_warn(kind, book, tmp_path):
    old = tmp_path / "My Book.txt"
    path, warning = _export(kind, book, tmp_path)
    assert "Turn on the OCR stage" in warning
    if kind == "pdf":
        assert path.exists() and "not searchable" in warning
    else:
        assert path is None and not old.exists()
    _turn_on(book)
    assert "Turn on" not in _export(kind, book, tmp_path)[1]


def test_epub_of_page_images_needs_no_text(book, tmp_path):
    from exporters.epub_exporter import export_epub
    path, warning = export_epub(
        book, {"embed_images": "All pages as fallback"}, tmp_path / "b.epub")
    assert path.exists() and "No page has recognised text" in warning


def test_wordless_pages(read_book, tmp_path):
    cache = _cache(read_book)
    cache.save_ocr("p0.png", _ocr(""))
    for kind in ("text", "epub", "pdf"):
        assert _export(kind, read_book, tmp_path).warning is None
    for i in range(3):
        cache.save_ocr(f"p{i}.png", _ocr(""))
    for kind in ("text", "epub", "pdf"):
        assert "found no words" in _export(kind, read_book, tmp_path).warning


def test_docling_markup_is_used_only_in_its_own_format():
    from exporters.ocr_text import markup
    page = "<!DOCTYPE html><html><head></head><body><h1>Hi</h1></body></html>"
    ocr = {"structured_markup": page, "params": {"output_format": "html"}}
    assert markup(ocr, "html") == "<h1>Hi</h1>"
    assert markup(ocr, "markdown") is None
    assert markup({"structured_markup": "# Hi",
                   "params": {"output_format": "markdown"}}, "html") is None


def _char_boxes(path, page=0):
    """[(char, left, top, right, bottom)] in page fractions, with PDFium: the
    engine behind Chrome's PDF viewer."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(path)
    p = doc[page]
    w, h = p.get_size()
    text = p.get_textpage()
    out = []
    for i in range(text.count_chars()):
        l, b, r, t = text.get_charbox(i, loose=True)
        out.append((text.get_text_range(i, 1), l / w, 1 - t / h, r / w, 1 - b / h))
    return out


def test_pdf_text_is_invisible_and_on_its_words(read_book, tmp_path):
    from pypdf import PdfReader
    path = _export("pdf", read_book, tmp_path).path
    stream = PdfReader(path).pages[0].get_contents().get_data().decode("latin-1")
    shown = re.findall(r"BT[^\n]*?Tj ET", stream)
    assert len(shown) == 3 and all("3 Tr" in s for s in shown)

    # The page is fitted to A4 (210 x 297 mm) inside 10 mm margins
    fit_w = min(190, 277 * W / H)
    left, top = (210 - fit_w) / 2, (297 - fit_w * H / W) / 2
    chars = _char_boxes(path)
    text = "".join(c[0] for c in chars)
    assert "Kept for Jesus" in text
    for word in _cache(read_book).load_ocr("p0.png")["words"]:
        start = text.index(word["text"])
        boxes = chars[start:start + len(word["text"])]
        got = (min(b[1] for b in boxes) * 210, min(b[2] for b in boxes) * 297,
               max(b[3] for b in boxes) * 210, max(b[4] for b in boxes) * 297)
        scale = fit_w / W
        x0, y0, x1, y1 = word["bbox"]
        want = (left + x0 * scale, top + y0 * scale,
                left + x1 * scale, top + y1 * scale)
        assert got == pytest.approx(want, abs=0.6)    # mm


def test_pdf_places_blocks_without_word_boxes(read_book, tmp_path):
    long = "The point of this parable is that the kingdom of God is coming " * 4
    _cache(read_book).save_ocr("p0.png", {
        **_ocr(), "words": None, "full_text": long,
        "blocks": [{"bbox": [100, 300, 700, 500], "text": long.strip(),
                    "block_type": "paragraph", "reading_order": 0}]})
    path = _export("pdf", read_book, tmp_path).path
    chars = [c for c in _char_boxes(path) if c[0].strip()]
    assert len({round(c[2], 3) for c in chars}) > 2          # several lines
    fit_w = min(190, 277 * W / H)
    left, top = (210 - fit_w) / 2, (297 - fit_w * H / W) / 2
    assert min(c[1] for c in chars) * 210 >= left + 100 * fit_w / W - 1
    assert max(c[3] for c in chars) * 210 <= left + 700 * fit_w / W + 1
    assert max(c[4] for c in chars) * 297 <= top + 500 * fit_w / W + 1


def test_pdf_reports_letters_it_cannot_write(read_book, tmp_path):
    _cache(read_book).save_ocr("p0.png", _ocr("Hello 漢字"))
    path, warning = _export("pdf", read_book, tmp_path)
    assert "1 word(s) in other alphabets" in warning
    assert "Hello" in _content("pdf", path)


def test_export_reads_pages_that_have_no_text(book, fake_engine, tmp_path):
    from exporters.run import with_text
    from exporters.text_exporter import export_text
    _turn_on(book)
    result = with_text(book, lambda: export_text(book, {}, tmp_path))
    assert result.warning is None and len(fake_engine) == 3
    assert "Text of reading 3" in result.path.read_text(encoding="utf-8")


# ── Live ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("tool", ["ppocr_tool", "easyocr_tool"])
def test_live_engine_through_the_worker_process(tool, book, tmp_path):
    """The real reader, in the real worker process, into all three exports."""
    image = Image.new("RGB", (1200, 700), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=48)
    lines = ["Jesus speaks to both kinds of", "people today and he gives rest"]
    for i, line in enumerate(lines):
        draw.text((100, 200 + 80 * i), line, fill="black", font=font)
    book["pages"] = book["pages"][:1]
    _cache(book).save_processed("p0.png", np.array(image))
    _turn_on(book, tool)
    assert _recognise(book) is None
    for kind in ("text", "epub", "pdf"):
        path, warning = _export(kind, book, tmp_path)
        assert warning is None
        content = " ".join(_content(kind, path).split())
        assert "speaks to both kinds" in content
        assert "people today and he gives rest" in content
