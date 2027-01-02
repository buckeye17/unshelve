/* The keyboard works the buttons on the screen: one is pressed by what is in
 * its data-key, a letter or a name such as Enter or ArrowLeft. A field with a
 * data-key is gone to, to type in it. In a field the
 * keyboard types; there Enter presses the key that the field names in its
 * data-enter (a selector), and Shift+Enter starts a new line. */
(function () {
    "use strict";

    const shown = el => !!el && el.getClientRects().length > 0 && !el.disabled;
    const types = el => !!el && (el.isContentEditable ||
        el.tagName === "TEXTAREA" || el.tagName === "SELECT" ||
        (el.tagName === "INPUT" && el.type !== "checkbox"));

    function press(key) {
        if (types(key)) { key.focus(); key.select(); return; }
        key.classList.add("down");
        setTimeout(() => key.classList.remove("down"), 120);
        key.click();
    }

    document.addEventListener("keydown", function (e) {
        if (e.ctrlKey || e.altKey || e.metaKey || e.repeat || e.isComposing)
            return;
        const at = document.activeElement;
        if (document.querySelector(".busy.on")) return;
        if (types(at)) {
            if (e.key === "Escape") at.blur();
            const wanted = at.dataset.enter;
            if (e.key !== "Enter" || e.shiftKey || !wanted) return;
            const key = Array.from(document.querySelectorAll(wanted)).find(shown);
            if (!key) return;
            e.preventDefault();
            press(key);
            at.blur();      // what comes next is for the keys again
            return;
        }
        // What has the focus is pressed by the browser itself
        if ((e.key === "Enter" || e.key === " ") && at && at !== document.body &&
            at.matches("a, button")) return;
        const key = Array.from(document.querySelectorAll("[data-key]")).find(
            el => el.dataset.key.toLowerCase() === e.key.toLowerCase() && shown(el));
        if (!key) return;
        e.preventDefault();
        press(key);
    });

    document.addEventListener("click", function (e) {
        const button = e.target.closest("button, a");
        // After the mouse, Enter is for what is suggested, not for this again
        if (button && e.detail > 0) button.blur();
        const scale = e.target.closest(".scale.goes");
        if (scale) go(scale.dataset.href + pageAt(scale, e.clientX));
    });

    /* ── Copying the name for a file ──────────────────────────────────────── */

    document.addEventListener("click", async function (e) {
        const button = e.target.closest("[data-copy]");
        if (!button) return;
        const says = button.firstChild, before = "Copy";
        try {
            await navigator.clipboard.writeText(button.dataset.copy);
            says.nodeValue = "Copied";
        } catch {       // not allowed: the name is there to be selected
            const name = button.previousElementSibling;
            getSelection().selectAllChildren(name);
            says.nodeValue = "Press Ctrl+C";
        }
        clearTimeout(button.back);
        button.back = setTimeout(() => { says.nodeValue = before; }, 2500);
    });

    /* ── The scale ────────────────────────────────────────────────────────── */

    function pageAt(scale, x) {
        const box = scale.getBoundingClientRect(), pages = +scale.dataset.pages;
        const part = Math.min(1, Math.max(0, (x - box.left) / box.width));
        // On a mark, or right beside it: the page of the mark
        for (const mark of scale.querySelectorAll(".ask, .change")) {
            const at = mark.getBoundingClientRect();
            if (mark.classList.contains("ask") && Math.abs(x - at.left - 2) < 5)
                return 1 + Math.round(parseFloat(mark.style.left) / 100 * (pages - 1));
        }
        return 1 + Math.round(part * (pages - 1));
    }

    /* As dcc.Link does it: another address without loading the app anew */
    function go(address) {
        history.pushState({}, "", address);
        window.dispatchEvent(new CustomEvent("_dashprivate_pushstate"));
    }

    let flag = null;
    document.addEventListener("pointermove", function (e) {
        const scale = e.target.closest && e.target.closest(".scale.goes");
        if (flag && flag.parentNode !== scale) { flag.remove(); flag = null; }
        if (!scale) return;
        if (!flag) {
            flag = document.createElement("div");
            flag.className = "scale-at";
            scale.appendChild(flag);
        }
        const page = pageAt(scale, e.clientX);
        flag.textContent = "Page " + page;
        flag.style.left =
            (page - 1) / Math.max(1, scale.dataset.pages - 1) * 100 + "%";
    });

    /* ── Dark and light. Mantine keeps the choice and reads it at the start ── */

    const KEPT = "mantine-color-scheme-value";
    const light = matchMedia("(prefers-color-scheme: light)");

    function look() {
        const chosen = localStorage.getItem(KEPT) || "dark";
        document.documentElement.setAttribute("data-mantine-color-scheme",
            chosen === "auto" ? (light.matches ? "light" : "dark") : chosen);
        for (const button of document.querySelectorAll("[data-look]"))
            button.setAttribute("aria-pressed", button.dataset.look === chosen);
    }

    document.addEventListener("click", function (e) {
        const button = e.target.closest("[data-look]");
        if (!button) return;
        localStorage.setItem(KEPT, button.dataset.look);
        look();
    });
    light.addEventListener("change", look);
    // Once the head is there
    const waiting = setInterval(function () {
        if (!document.querySelector("[data-look]")) return;
        clearInterval(waiting);
        look();
    }, 50);
})();
