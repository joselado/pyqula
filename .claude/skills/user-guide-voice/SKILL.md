---
name: user-guide-voice
description: The maintainer's locked writing voice for every text written for pyqula's users (the user guide, README.md, notebook prose, example comments) and in particular for the user guide, the website pages under documentation/guide/ -- simple English written by a condensed matter physicist, the formula and the physical meaning before the code, no internals; plus the spelling decisions, what not to write, and the checklist to run before finishing. Load this before writing or rewriting a single sentence of the user guide pages, including when merely adding a section for a new feature, before adding a page, moving a section or changing the nav of mkdocs.yml (section 5 of VOICE.md, locked 14 December 2026, decides where a page or a section goes), and before writing or changing any text in README.md, in a notebook of jupyter-notebooks/ or in the comments of examples/. Prose written without it reads like a language model wrote it, which is the exact failure this exists to prevent.
---

# Writing the pyqula user guide

`documentation/VOICE.md` is the authority here, and it is short on purpose (about 200
lines). **Read it in full before writing**: section 1 sets the register (short sentences in
simple English, the formula and the physics before the code, no internals,
`documentation/guide/hamiltonian.md` as the model page), section 2 has the words and the
spellings, section 3 what not to write, and section 4 the checklist to run before
finishing. When something in it disagrees with a sentence the maintainer wrote in the
guide, the maintainer's sentence wins.

`documentation/VOICE_lectures.md` is the older register, the long chained sentences of the
lectures. It is a record and not a rule, split out on 2 December 2026, and it is not a
required read. Open it for two things: its section 1 says which chapters of the guide are
the maintainer's own prose (fix, do not rephrase), and its sections 4 and 5 show how a
section is built and the rhetorical moves.

## When the guide has to change

When a change adds or materially changes a user-facing feature, update its page
under `documentation/guide/` (the website, built by MkDocs from `mkdocs.yml`), and `README.md`'s FUNCTIONALITIES list where relevant. The
existing style for a new feature is a short prose section with the physics and the
motivation, a runnable code snippet, a figure when the section computes an
observable (`documentation/figures/README.md`), and -- for anything with a method on `Hamiltonian` or
`Geometry` -- an entry on the reference pages `documentation/guide/reference-*.md`.

## README's FUNCTIONALITIES list

The maintainer's bullets are the model: 3 to 8 words, one noun phrase, no parentheses, no
keyword names ("Metal-superconductor transport", "Frequency resolved topological density").

- A bullet and its `[[notebook]]` link fit on one rendered line, so the text stays at
  75 characters at most. Cut parenthetical lists, backticked keywords and "with/including/
  together with" tails. The cut detail becomes the opening paragraph of the notebook.
- Every bullet links to its own executed notebook in
  `jupyter-notebooks/functionalities/<section>/`. A new feature bullet comes with a new
  notebook, never without one. Two bullets for the same feature become one.
- In the notebook, show at least one heatmap (a color map over k-space, real space,
  $(k,\omega)$ or a parameter plane) instead of, or besides, a line plot whenever the
  physics allows one.
- Do not re-voice the maintainer's own bullets; fix a typo at most.

## What VOICE.md covers, so you know what you are missing without it

- **What a page contains**: what is computed, its formula and its physical meaning, then
  the code, then what to look for in the arrays, then the keywords as one-line bullets
- **How the sentences look**: short, mostly 10 to 20 words, one idea each, "we" for the
  calculation and "you" for what the reader sees
- **The lexicon**: the maintainer's words and the ones a model would reach for instead
- **Spelling decisions**: onsite, mean-field, tight-binding, self-consistent, band structure
- **Where a page or a section goes** (section 5): reading order along the nav, one home per
  concept, one function per quantity, one subject per page, no duplicates, tabs by subject,
  simplest case first, and what makes a move complete. Locked by the maintainer on
  14 December 2026 so that the guide stays coherent, intuitive and pedagogical
- **What not to do**, 21 numbered rules: the phrases to keep at zero ("worth noting",
  "notably", "crucially", "well-known", "textbook", contractions, em-dashes), a catalogue
  bullet that grows a paragraph, re-voicing the maintainer's own sentences, touching the
  code inside a block during a prose pass

## Maintainer material stays out of the guide

Pointers into `src/` and `tests/`, benchmark tables, profiling stories, the registry behind
a `mode=` string, the history of a fix, the reason a default was chosen for implementation
rather than physical reasons: none of it helps a reader who wants to know what a method
computes. It belongs in `CLAUDE.md`, in the module docstring, or in `future_development/`.
