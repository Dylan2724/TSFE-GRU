# Current manuscript material

The current author-supplied snapshots are `comment_v6.docx` and
`Supporting_Information_v6.docx`. They are copied without editing; provenance
and SHA-256 are recorded in `current_snapshot.json`.

The authoritative regenerated figure is `../figures/figure1.png` and
`../figures/figure1.pdf`, with the two-row centered/trailing schematic and GRU
comparisons. The current caption is in `../figures/README.md`, and full-precision
Tables S1–S9 are in `../manuscript_tables/`.

`gru_comparison_notes.md` gives a ready-to-use comparison paragraph and the
limitations of comparing published GRU scores with reconstructed scores.

Files ending in `v1` and the older unversioned Markdown files remain historical
drafts. Their figure numbering, implementation discussion and framing may
differ from the current snapshot; they are retained for traceability and are
not the release entry point. Legacy manuscript builders regenerate those old
drafts. Use `tools/build_release.py` and `tools/build_figure.py` for the current
numerical tables and Figure 1.
