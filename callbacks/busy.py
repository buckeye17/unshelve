"""Block clicks while a change to one page is being applied.

A change takes seconds: the page is reprocessed and its page number read
again. Any click that redraws the pipeline panel meanwhile (selecting a page,
closing a section) puts the controls into the layout anew, which fires the
same callback again, and Dash then drops the first call's answer. The change
was on disk, but not in the open project, so "Apply all" lost it.
"""
from dash import Output

BLOCK_CLICKS = [(Output("edit-busy", "className"), "edit-busy on", "edit-busy")]
