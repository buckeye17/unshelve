/* Arrow-key page navigation in the page strip.
 *
 * While the page strip owns focus, ArrowUp/ArrowDown select the previous/
 * next page (by clicking its card, which drives the normal Dash selection
 * callback) instead of scrolling the strip. Selecting a page re-renders
 * the strip, which drops focus to <body>, so strip "ownership" is tracked
 * via focusin/mousedown and the selected card is kept in view.
 */
(function () {
    let stripHasFocus = false;

    function inStrip(el) {
        return !!(el && el.closest && el.closest(".page-strip-outer"));
    }

    document.addEventListener("focusin", function (e) {
        stripHasFocus = inStrip(e.target);
    });
    document.addEventListener("mousedown", function (e) {
        stripHasFocus = inStrip(e.target);
    });

    document.addEventListener("keydown", function (e) {
        if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
        if (!stripHasFocus) return;
        const a = document.activeElement;
        if (a && (a.tagName === "INPUT" || a.tagName === "TEXTAREA" ||
                  a.isContentEditable)) return;

        const cards = Array.from(document.querySelectorAll(".page-card"));
        if (!cards.length) return;
        e.preventDefault();          // never scroll; even at the ends

        let idx = cards.findIndex(c => c.classList.contains("selected"));
        if (idx === -1) idx = 0;
        const next = e.key === "ArrowDown"
            ? Math.min(idx + 1, cards.length - 1)
            : Math.max(idx - 1, 0);
        if (next === idx) return;
        cards[next].click();
        cards[next].scrollIntoView({ block: "nearest" });
    });

    // After Dash re-renders the strip (selection moved, batch finished),
    // keep the newly selected card visible while the strip owns focus.
    function watchStrip() {
        const scroll = document.getElementById("page-strip-scroll");
        if (!scroll) { setTimeout(watchStrip, 500); return; }
        new MutationObserver(function () {
            if (!stripHasFocus) return;
            const sel = scroll.querySelector(".page-card.selected");
            if (sel) sel.scrollIntoView({ block: "nearest" });
        }).observe(scroll, { childList: true, subtree: true });
    }
    watchStrip();
})();
