/* Drawing the crop: the frame is moved, its corners and edges are dragged, or
 * a new one is drawn beside it. The box goes to the store "crop-drawn", in
 * pixels of the image: left, top, right, bottom. */
(function () {
    "use strict";
    const LEAST = 12;       // pixels on the screen, for a frame
    const EDGE = 18;        // how near to an edge it is taken hold of
    let drag = null;

    const clamp = (v, low, high) => Math.min(high, Math.max(low, v));

    function hold(e, frame) {
        const box = frame.getBoundingClientRect();
        const near = {
            w: Math.abs(e.clientX - box.left) < EDGE,
            e: Math.abs(e.clientX - box.right) < EDGE,
            n: Math.abs(e.clientY - box.top) < EDGE,
            s: Math.abs(e.clientY - box.bottom) < EDGE,
        };
        const beside = e.clientX < box.left - EDGE || e.clientX > box.right + EDGE ||
            e.clientY < box.top - EDGE || e.clientY > box.bottom + EDGE;
        if (beside) return null;
        return near.w || near.e || near.n || near.s ? near : "all";
    }

    document.addEventListener("pointerdown", function (e) {
        const board = e.target.closest && e.target.closest(".crop-board");
        if (!board || e.button) return;
        e.preventDefault();
        const frame = board.querySelector(".frame");
        const all = board.getBoundingClientRect(), box = frame.getBoundingClientRect();
        drag = {
            board, frame, all, how: hold(e, frame), x: e.clientX, y: e.clientY,
            from: [box.left - all.left, box.top - all.top,
                   box.right - all.left, box.bottom - all.top],
        };
        drag.now = drag.from;
        board.setPointerCapture(e.pointerId);
    });

    document.addEventListener("pointermove", function (e) {
        if (!drag) return;
        const { all, how, from } = drag;
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        let [l, t, r, b] = from;
        if (how === "all") {
            const x = clamp(dx, -l, all.width - r), y = clamp(dy, -t, all.height - b);
            [l, t, r, b] = [l + x, t + y, r + x, b + y];
        } else if (how) {
            if (how.w) l = clamp(l + dx, 0, r - LEAST);
            if (how.e) r = clamp(r + dx, l + LEAST, all.width);
            if (how.n) t = clamp(t + dy, 0, b - LEAST);
            if (how.s) b = clamp(b + dy, t + LEAST, all.height);
        } else {
            const x = clamp(drag.x - all.left, 0, all.width);
            const y = clamp(drag.y - all.top, 0, all.height);
            const x2 = clamp(e.clientX - all.left, 0, all.width);
            const y2 = clamp(e.clientY - all.top, 0, all.height);
            if (Math.abs(x2 - x) < LEAST || Math.abs(y2 - y) < LEAST) return;
            [l, t, r, b] = [Math.min(x, x2), Math.min(y, y2),
                            Math.max(x, x2), Math.max(y, y2)];
        }
        drag.now = [l, t, r, b];
        const part = (v, whole) => v / whole * 100 + "%";
        Object.assign(drag.frame.style, {
            left: part(l, all.width), top: part(t, all.height),
            width: part(r - l, all.width), height: part(b - t, all.height),
        });
    });

    function drop() {
        if (!drag) return;
        const { all, board, now, from } = drag;
        drag = null;
        if (now === from) return;
        const x = board.dataset.wide / all.width, y = board.dataset.high / all.height;
        window.dash_clientside.set_props("crop-drawn", { data: [
            Math.round(now[0] * x), Math.round(now[1] * y),
            Math.round(now[2] * x), Math.round(now[3] * y)] });
    }
    document.addEventListener("pointerup", drop);
    document.addEventListener("pointercancel", drop);

    // The degrees are typed at once, when the field comes. When it goes, the
    // page stands as it is
    new MutationObserver(function () {
        const field = document.querySelector('[data-enter=".use-angle"]');
        const picture = document.querySelector("#page-figure .page-picture");
        if (!field && picture && picture.style.transform)
            picture.style.transform = "";
        if (field && !field.dataset.was) {
            field.dataset.was = parseFloat(field.value) || 0;
            field.focus();
            field.select();
        }
    }).observe(document.documentElement, { childList: true, subtree: true });

    /* A page that is being straightened shows how it will stand */
    document.addEventListener("input", function (e) {
        const picture = document.querySelector("#page-figure .page-picture");
        if (!picture || !e.target.matches('[data-enter=".use-angle"]')) return;
        const angle = parseFloat(e.target.value) || 0;
        picture.style.transform =
            "rotate(" + (e.target.dataset.was - angle) + "deg)";
    });
})();
