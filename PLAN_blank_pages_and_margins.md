# Improvement Plan — Blank-Page Detection & Consistent Margins

**Date:** 2026-11-02
**Context:** Full processing of *Calvinism: A Biblical and Theological Critique* and
*Arminian Theology* showed two weak points in the automatic pipeline:
(1) blank pages are not reliably identified, and (2) final images do not come out
with consistent margins across a book.
**Hardware budget:** NVIDIA RTX A5000 Laptop GPU, 16 GB VRAM (CUDA 13.0 torch already
installed). Every model proposed below fits comfortably within that budget.

---

## 1. Where the current pipeline falls short

### 1.1 Blank pages

Blank handling today lives entirely inside `pipeline/stages/crop/tight_text_crop.py`
as brightness heuristics:

- `_is_paperish()` — page qualifies as "possibly blank" only if ≥ 60 % of pixels are
  brighter than grey level 170.
- Blank verdict — surviving "ink" must be ≥ 90 grey levels darker than paper
  (`_MIN_INK_DELTA`), else the page is declared blank.

Failure modes observed / expected:

| Failure | Cause |
|---|---|
| Show-through read as content | Ink bleeding through from the reverse side can exceed the Δ90 threshold on thin paper or dark scans (this is the known failure from the two processed books) |
| Toned / aged paper misses the "paperish" gate | Cream or yellowed paper under warm light falls below grey 170, so a truly blank page never takes the blank path |
| Small real content dropped | A page holding only a tiny ornament, signature line, or ellipsis can fall under the ink-share / area guards |
| No first-class signal | The blank verdict surfaces only as a crop-stage warning + 0.5 confidence. The `Page.is_blank` flag (`store/project.py`) is **manual-only** — nothing automatic ever sets or suggests it, so the exporters only skip pages the user flagged by hand |

### 1.2 Margins

`crop` (tight_text_crop) + `margin` (reconstruct_margins) work strictly **per page**:

- The paper boundary (`page_box`) comes from walking dark rows/columns outward from
  the text box. When no edge shadow exists (flush facing page, borderless flatbed
  scan) the box silently extends to the scan border, and the fallback is mirroring
  the opposite margin.
- The margin stage rebuilds each page on its own detected paper size with its own
  detected gaps. Per-page noise in `page_box`/`crop_box` therefore translates
  directly into page-to-page variance in canvas size and text placement — exactly
  the inconsistency seen in the two processed books.
- Nothing distinguishes recto from verso, so gutter vs. outer margins get averaged
  into whatever each scan happened to show.

**Key insight:** a book has *one* physical page size and *one* margin design.
The pipeline never exploits this redundancy — every page re-derives geometry from
scratch. The cheapest, highest-leverage fix is statistical aggregation across the
book, not a better per-page detector. Model upgrades then reduce the per-page noise
being aggregated.

---

## 2. Proposed work, in phases

> **Status (2026-11-02):** Phases 0 (blank labels + metric) and 1 are
> **implemented and verified**. Ground truth: `tests/blank_labels.json` +
> `tests/check_blank_on_scans.py` (136-page test set: blank recall 7/7,
> content recall 129/129). A sweep of all 808 pages of the two problem books
> scored blank recall 15/15 and content recall 792/792, with the CRAFT gate
> needed on only 15 pages. One change of plan: CRAFT fires on strong
> show-through too, so the gate verifies each detected box's sharpness —
> real text boxes measure sharp-fraction ≥ 0.17, show-through boxes exactly
> 0.0.
>
> **Phase 2 is implemented** (margin metric `tests/check_margin_consistency.py`
> + book pass `pipeline/book/margins.py`), with two changes of plan found in
> the data. (1) The detected paper gaps cannot anchor a margin design: the
> paper is clipped by the scan on 48–100 % of sides (camera framing), so the
> design is one canvas (median paper size), horizontally centred text, and a
> book-median vertical share — no recto/verso gap medians. (2) The dominant
> margin-noise source was the crop stage catching the *holding hand*: a thumb
> edge inflated ~half of all even pages' text boxes by ~200 px. Two new crop
> filters (faint blobs confined to the border band; blobs wholly beside the
> line-anchored text column) fix this at the source. Simulated on both books:
> canvas-height sd 266→0.8 px and 71→0 px, full-page margin sd ≤ 1.4 % on
> every side, and parity bias gone.
>
> **Phase 2 follow-up (2026-11-03):** the real *Calvinism* re-run showed the
> statistical filters still lose to a hand that dominates a blank page (crop
> locks onto the thumb) and to blank-path crops that keep the finger. Fixed
> physically in `tight_text_crop`: anything connected to the scan border
> through non-paper pixels — darker than paper by ≥ 90 (scanner bed, crease
> shadows; paper shading must stay below the delta) or warmer than paper by
> ≥ 30 in R−B (flesh; ink and paper are neutral) — is removed from the ink
> mask at pixel level before components form, and `apply()` inpaints those
> pixels inside the crop box. A design-page guard keeps covers intact: when
> the subtraction would remove > 40 % of the ink yet leave substantial print
> at delta ≥ 120, the page is a designed page losing design, not a held page
> losing a hand, and nothing is removed. Verified: all six failing blank+hand
> pages crop to paper with no flesh in the output, the cover reproduces its
> pre-change box exactly, the fist page (image00856) now crops to text only,
> and Arminian's recrop metrics are bit-identical. Calvinism paper-width sd
> 149.5→81.4, canvas-width sd 22.4→18.4 (worst outlier 2680→2461; the rest
> are true blanks at their own paper size, resolved by blank acceptance).

### Phase 0 — Ground truth & metrics (prerequisite, ~small)

You can't improve what you can't measure. Build on the existing
`tests/check_*_on_scans.py` pattern and the 11 sampled books in `tests/test_images/`.

1. **Blank-page label set.** Label every page of the 11 sample books blank /
   not-blank. Bootstrap labels with the VLM judge (Phase 3), then hand-review its
   uncertain calls — far faster than labeling from scratch.
   Store as `tests/test_images/<book-slug>/blank_labels.json`.
2. **Blank metric:** precision/recall per book; the cost asymmetry matters
   (dropping a content page is far worse than keeping a blank one), so track the
   two error types separately and tune for ~100 % recall on content.
3. **Margin-consistency metric** (`tests/check_margin_on_scans.py` extension):
   across all *full* text pages of a book, measure the std-dev of
   (a) output canvas aspect/size, (b) left/right/top/bottom margin as % of page,
   split recto vs. verso. Report per book; this is the before/after number for
   Phases 2–4.

### Phase 1 — Blank detection that survives show-through (classical + existing models)

Goal: a reliable, *first-class* `detected_blank` signal with no new dependencies.

1. **Show-through-robust ink features.** Show-through is low-contrast and blurred;
   real print has sharp edges. Replace the raw grey-delta test with features that
   separate the two:
   - high-gradient pixel fraction (Sobel magnitude above a paper-noise floor),
   - ink mask after Sauvola/adaptive binarisation with contrast normalisation,
   - connected-component statistics (count, size distribution, stroke width) —
     show-through components are fat, faint and blobby; glyphs are thin and sharp.
   These replace `_MIN_INK_DELTA`/`_BLANK_BRIGHT_*` in `tight_text_crop.py` and fix
   the toned-paper gate (normalise paper colour first instead of absolute grey 170).
2. **Text-detector gate (GPU, already installed).** EasyOCR's CRAFT text detector is
   already a dependency and already kept warm in the persistent page-number worker
   (`pipeline/runner.py`). Run detection on a ~1000 px downscale of each page:
   *zero text boxes above confidence ⇒ blank*. CRAFT is trained on real text
   contrast and ignores show-through far better than thresholds. Cost: ~tens of ms
   per page on the A5000.
3. **Wire the signal through.** Add a book-level blank pass (same post-batch hook
   pattern as `_verify_page_numbers`) that writes `detected_blank` + confidence per
   page. UI: badge the page in the page strip and offer one-click
   "accept all detected blanks" → sets `Page.is_blank`. Manual flag always wins.

Exit criteria: 100 % content-recall on the 11-book label set; blank-precision
reported (target ≥ 95 %); the two problem books fully correct.

### Phase 2 — Book-level margin normalisation (no new models; biggest win)

New book-level pass (again the `_verify_page_numbers` hook pattern) that runs after
per-page crop results exist and *before* the margin stage output is final:

1. **Robust page size.** Median `page_box` width/height over pages whose crop
   confidence is high → the book's one physical page size. Snap outlier/missing
   page boxes to it.
2. **Robust margin design.** Median text-block width and median left/top/right/
   bottom gaps, computed **separately for odd and even pages** (recto/verso gutter
   asymmetry). Full pages get these margins exactly; short pages (chapter ends)
   keep their vertical placement but inherit the book's horizontal margins and
   canvas size.
3. **Re-emit margin transforms.** The pass rewrites each page's `margin` stage
   params (pad_px) — the existing `reconstruct_margins.apply` is unchanged, so
   manual overrides keep working.
4. Blank pages (Phase 1) get a clean paper canvas at exactly the book page size.

Exit criteria: margin-consistency std-dev (Phase 0 metric) drops to near zero on
full pages for both problem books; no short-page layout regressions in
`test_margin.py`.

### Phase 3 — VLM-as-judge: Qwen3-VL-8B (new model, fits 16 GB)

[Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8)
(Apache-2.0) is the current consensus small VLM for document work — ~96 DocVQA
reported — and the FP8/AWQ builds run in roughly 6–12 GB, leaving headroom on the
A5000. (Fallback if VRAM pressure appears alongside EasyOCR: Qwen3-VL-4B, or
MiniCPM-V 4.5.)

Use it as a **judge, not an inline stage** — pipeline throughput stays classical:

1. **Blank adjudication.** Only pages where Phase 1 signals disagree or land in the
   uncertain band go to the VLM: *"Is this scanned book page blank (ignore
   show-through from the reverse side, stains and scanner shadows)? JSON:
   {blank: bool, confidence, reason}"*. Typically a handful of pages per book.
2. **Export QA.** After a batch run, sample N processed pages (plus every page the
   pipeline flagged low-confidence) and ask the judge to score: margins look
   even? text cut off? page skewed? residual scanner border? Findings land as
   per-page warnings in the page strip for human review.
3. **Label bootstrapping.** Generate the Phase 0 blank labels and margin-quality
   labels across the whole library, so future tuning has ground truth at scale.

Implementation: load on demand in the persistent worker process (same pattern as
the EasyOCR reader) so the web server never pays the load cost; release after the
pass if EasyOCR needs the VRAM.

### Phase 4 — Optional model upgrades for per-page geometry (only if Phases 1–2 leave gaps)

1. **DocLayout-YOLO text-block detection** ([paper](https://arxiv.org/html/2410.12628v1),
   [pypi](https://pypi.org/project/doclayout-yolo)) — a ~20 M-param YOLOv10-based
   layout detector (~85 FPS class). Slot it into the existing `dl_crop.py` stub
   (currently a contour-crop fallback) as a real tool: detected text/figure/table
   boxes union → `crop_box`. More robust than ink-blob heuristics on pages with
   figures, marginalia, or heavy show-through, and it directly improves the inputs
   Phase 2 aggregates. Alternative with higher reported accuracy but a PaddlePaddle
   dependency: [PP-DocLayout-L](https://arxiv.org/html/2503.17213v1) (90.4 % mAP,
   13 ms/page on a T4).
2. **Learned blank classifier** — a MobileNetV3-small finetuned on the Phase 3
   labels (blank / content), <10 MB, if the classical + CRAFT combination still
   misses. With VLM-generated labels over the whole library this is a weekend task,
   but it is deliberately last: Phases 1–3 will likely make it unnecessary.
3. **Page-boundary segmentation** (dhSegment-style U-Net) — only if book-median
   page size (Phase 2) proves insufficient, e.g. for mixed-size scans. Expected to
   stay unnecessary for single-book projects.

---

## 3. Sequencing & effort summary

| Phase | What | New deps | Effort | Expected impact |
|---|---|---|---|---|
| 0 | Labels + metrics | — | S | Enables everything else |
| 1 | Show-through-robust blank detection + CRAFT gate + UI signal | — | M | Fixes blank misses on both books |
| 2 | Book-level margin normalisation | — | M | Fixes margin inconsistency directly |
| 3 | Qwen3-VL-8B judge (adjudication, QA, labeling) | transformers/vLLM + model (~8 GB disk) | M | Catches the residual tail; scales labeling |
| 4 | DocLayout-YOLO crop / blank CNN / page segmentation | doclayout-yolo | M–L | Only if 1–2 leave measurable gaps |

Phases 1 and 2 are independent and can be built in parallel; both are pure
Python/OpenCV against existing code. Phase 3 is additive and non-blocking.
Recommended order: **0 → 1 → 2 → 3 → (4 as needed)**, re-running the two problem
books after each phase against the Phase 0 metrics.

## 4. References

- [Qwen3-VL-8B-Instruct-FP8 model card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8)
- [Qwen3-VL-4B vs 8B benchmarks & VRAM guide](https://codersera.com/blog/qwen3-vl-4b-vs-qwen3-vl-8b-benchmarks-vram-guide/)
- [Local vision-model VRAM tiers overview](https://insiderllm.com/guides/vision-models-locally/)
- [DocLayout-YOLO paper](https://arxiv.org/html/2410.12628v1) · [PyPI](https://pypi.org/project/doclayout-yolo)
- [PP-DocLayout paper](https://arxiv.org/html/2503.17213v1)
