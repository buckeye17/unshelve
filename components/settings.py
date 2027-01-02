"""The screen with what holds for all books."""
from __future__ import annotations

from dash import html
import dash_mantine_components as dmc

from agent import book_queue as queue
from agent import costs, preferences
from components.ui import heading, sheet, soft, title


def make():
    pdf, epub, text = map(preferences.files, ("pdf", "epub", "text"))
    try:
        spent = f"{costs.spent_in_month():.2f}"
    except costs.CostError as exc:
        spent = str(exc)
    from version import app_version, loaded_commit
    return html.Div([
        html.Div(heading("Settings"), className="wide"),
        sheet([
            title("PDF"),
            soft("For every file that is made from now on. Changes are kept "
                 "at once."),
            _select("pdf", "page_size", "Page size", pdf, [
                ("Detected", "Same as the book"), ("A4", "A4"),
                ("Letter", "Letter"), ("Custom", "Another size")]),
            html.Div([_number("custom_width_mm", "Width in mm", pdf, 1),
                      _number("custom_height_mm", "Height in mm", pdf, 1)],
                     className="fields", id="custom-size",
                     hidden=pdf["page_size"] != "Custom"),
            html.Div([_number(f"margin_{side}", f"Extra margin, {side}, in mm",
                              pdf) for side in ("top", "bottom", "left",
                                                "right")], className="fields"),
            _select("pdf", "colour_mode", "Colors", pdf, [
                ("Colour", "As scanned"), ("Greyscale", "Shades of gray"),
                ("Black & White", "Black and white")]),
            _number("jpeg_quality", "Quality of colored and gray pages, "
                                    "1 to 100", pdf, 1, 100),
            dmc.Checkbox(id=_id("pdf", "include_ocr_layer", "check"),
                         checked=pdf["include_ocr_layer"],
                         label="With its text, so that it can be searched"),
        ], "PDF"),
        html.Div([
            sheet([title("EPUB and text"),
                   _select("epub", "embed_images", "Pictures in the EPUB",
                           epub, [
                               ("Pictures", "Pictures and tables"),
                               ("None", "None"),
                               ("All pages as fallback",
                                "Also an image of every page")]),
                   _select("text", "format", "Text files as", text, [
                       ("Plain text", "Plain text"), ("Markdown", "Markdown"),
                       ("HTML", "HTML")])], "EPUB and text"),
            sheet([title("Spending"),
                   html.P(f"${spent} this month."
                          if spent[0].isdigit() else spent),
                   dmc.NumberInput(
                       id="month-limit", value=costs.month_limit() or "",
                       min=0, decimalScale=2, prefix="$", debounce=600,
                       label="Most in a month, for all books",
                       placeholder="No limit")], "Spending"),
            sheet([title("Keyboard"),
                   html.P("The large buttons can be pressed from the keyboard. "
                          "Rest the mouse on one to see its key. Enter "
                          "presses the filled one.")], "Keyboard"),
            sheet([title("unshelve"),
                   html.P(f"Version {app_version()}, commit "
                          f"{loaded_commit() or 'unknown'}."),
                   soft("What the agent's process wrote: ",
                        html.Code(str(queue.log_file())))], "unshelve"),
        ], className="stack"),
    ], className="settings")


def _id(kind: str, name: str, how: str = "value") -> dict:
    return {"type": f"file-{how}", "kind": kind, "name": name}


def _select(kind: str, name: str, label: str, now: dict, options):
    return dmc.Select(id=_id(kind, name), value=now[name], label=label,
                      allowDeselect=False, data=[
                          {"value": value, "label": says}
                          for value, says in options])


def _number(name: str, label: str, now: dict, least: float = 0,
            most: float = 2000):
    return dmc.NumberInput(id=_id("pdf", name), value=now[name], label=label,
                           min=least, max=most, decimalScale=1, debounce=400)
