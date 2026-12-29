"""Unshelve: the web app's entry point."""
from __future__ import annotations

import multiprocessing

# Import numpy before the server takes requests: callbacks import it lazily,
# and two at once can otherwise see a partly initialized module.
import numpy  # noqa: F401
from dash import Dash

import page_images
import store.lock
import version
from components import shell
from config import APP_TITLE, DEBUG, PORT

app = Dash(
    __name__,
    # The screens are put up and taken away
    suppress_callback_exceptions=True,
    external_stylesheets=[shell.FONTS],
    index_string=shell.INDEX,
    title=APP_TITLE,
    # No "Updating..." in the tab each time the app looks for changes
    update_title=None,
)
server = app.server
page_images.register(server)
app.layout = shell.layout

# What other processes are told while this one is changing a book
store.lock.holder_name = "the web app"
# Which code this process runs, asked before a later commit changes the answer
version.loaded_commit()

# After the app is made, so that their callbacks belong to it
import callbacks.book       # noqa: E402, F401
import callbacks.books      # noqa: E402, F401
import callbacks.page       # noqa: E402, F401
import callbacks.questions  # noqa: E402, F401
import callbacks.settings   # noqa: E402, F401
import callbacks.shell      # noqa: E402

callbacks.shell.started_with = version.source_stamp()


if __name__ == "__main__":
    # Required on Windows for ProcessPoolExecutor in spawned processes
    multiprocessing.freeze_support()
    # The books on the list are worked on for as long as the app runs
    from agent.queue_worker import Keeper
    Keeper().start()
    app.run(debug=DEBUG, port=PORT, use_reloader=False)
