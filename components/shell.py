"""What is around every screen: the head, the line for notices, and the stores."""
from __future__ import annotations

from dash import dcc, html
import dash_mantine_components as dmc

from components.ui import link
from config import APP_TITLE, WATCH_MS

FONTS = ("https://fonts.googleapis.com/css2?family=Courier+Prime:ital,wght@"
         "0,400;0,700;1,400&family=Cousine:wght@400;700&family=Special+Elite"
         "&display=swap")

# Before anything is drawn, or the page would flash in the other colors.
# Mantine reads the same entry
INDEX = """<!DOCTYPE html>
<html lang="en">
<head>
{%metas%}
<title>{%title%}</title>
{%favicon%}
{%css%}
<script>
(function () {
    const kept = "mantine-color-scheme-value";
    if (!localStorage.getItem(kept)) localStorage.setItem(kept, "dark");
    const look = localStorage.getItem(kept);
    const light = matchMedia("(prefers-color-scheme: light)").matches;
    document.documentElement.setAttribute("data-mantine-color-scheme",
        look === "auto" ? (light ? "light" : "dark") : look);
})();
</script>
</head>
<body>
{%app_entry%}
<footer>
{%config%}
{%scripts%}
{%renderer%}
</footer>
</body>
</html>
"""


def layout() -> dmc.MantineProvider:
    return dmc.MantineProvider(
        theme={"fontFamily": "'Courier Prime', Cousine, 'Courier New', "
                             "monospace",
               "primaryColor": "gray", "defaultRadius": 0},
        children=html.Div([
            dcc.Location(id="url", refresh=False),
            # A new value draws the screen again
            dcc.Store(id="refresh"),
            # What was seen last of what changes by itself
            dcc.Store(id="seen"),
            # How far the user is with the questions of a book
            dcc.Store(id="asked"),
            # Which view of a page is shown, also of the next one
            dcc.Store(id="view", data="finished"),
            dcc.Interval(id="tick", interval=WATCH_MS),
            html.Header([
                dmc.Anchor(APP_TITLE, href="/", refresh=False,
                           underline="never", className="wordmark"),
                html.Nav(id="nav", **{"aria-label": "Main"}),
                html.Div([
                    dmc.UnstyledButton(label, className="quiet", **{
                        "data-look": look, "aria-pressed": "false"})
                    for look, label in (("dark", "Dark"), ("light", "Light"),
                                        ("auto", "As Windows"))],
                    className="looks", role="group",
                    **{"aria-label": "Colors"}),
            ]),
            html.Div(id="outdated"),
            html.Div(id="notice"),
            html.Main(id="screen"),
            html.Div(html.P("Working on this page…"), id="busy",
                     className="busy"),
        ], className="desk"))


def nav(pathname: str) -> list:
    here = "/settings" if pathname == "/settings" else "/"
    return [link(name, href, **({"aria-current": "page"}
                                if href == here else {}))
            for name, href in (("Books", "/"), ("Settings", "/settings"))]
