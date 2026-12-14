# Writing for the users of pyqula in the maintainer's voice

This file holds the rules for every text written for the users of pyqula. Read it in full
before writing; it is short on purpose. Section 1 is the register, section 2 the words and
the spellings, section 3 what not to write, section 4 the checklist to run before
finishing, and section 5 where a page or a section goes. `documentation/guide/hamiltonian.md` is the model page. When something here
disagrees with a sentence the maintainer wrote in the guide, the maintainer's sentence wins.

The older register, measured on the lectures and used for the single-file guide until October
2026, is in `VOICE_lectures.md`. It is a record and not a rule: where it disagrees with this
file, this file wins. The two were one file until 2 December 2026.

---

## 1. The user register

The maintainer locked this register for every text written for the users of pyqula: the
user-guide pages, `README.md` (its FUNCTIONALITIES bullets included), the prose and markdown
cells of the notebooks in `jupyter-notebooks/`, the comments that explain the physics in
`examples/`, and release notes. It does not apply to code, docstrings, error messages or the
maintainer's own records (`CLAUDE.md`, the skills, `future_development/`, commit messages).

The user guide is a website, one page per topic under `documentation/guide/`, built with
MkDocs Material from `mkdocs.yml` and published at https://joselado.github.io/pyqula/ by
`.github/workflows/guide.yml`, in the same way as dmrgpy's guide. The PDF is built from the
pages by `documentation/build_guide_pdf.py`. The single file `documentation/user_guide.md` is
only a pointer now.

The maintainer asked for the pages to be written in simple English, as a condensed matter
physicist who is not a native speaker would write them, and approved the rewrite of
`hamiltonian.md` as the model. This replaces the long chained sentences of the older
register (mean 32 words), which describes the lectures and no longer the guide. That register
is kept as a record in `VOICE_lectures.md`. What the pages contain:

- What is computed, the formula that defines it, and its physical meaning: the Hamiltonian or
  the definition typeset, every symbol said in words, the units (energies in units of the
  hopping $t$), the sign and normalization conventions the code actually uses, and the
  experiment that measures it (STM, ARPES, transport, neutrons, optics) in one clause.
- The code block, then what to look for in the returned arrays and how it changes with the
  parameter.
- The keywords that change the physics or the convergence, as one-line bullets.
- Not the internals: no solver names, backend choices, registries, caching, file formats or
  implementation history unless the reader has to choose between them for a physical or
  accuracy reason, and then in one sentence.

How the sentences look: short, mostly 10 to 20 words, one idea each, subject first; plain
words ("use", "find", "gives", "so", "because"); "we" for the calculation and "you" for what
the reader sees; no idioms, no rhetoric, no contractions, no em-dashes, no exclamation marks.
Simple does not mean wrong: no manufactured mistakes, and every formula is checked against the
code. The rules of sections 2 and 3 on words and spellings hold. Code blocks are kept
byte for byte through a prose pass (rule 20 of section 3); cross references are links to the page
(`[Mean-field Hubbard models](mean-field.md)`), never a section number.

---

## 2. Lexicon

Preferred words and constructions, with the alternatives a model would reach for instead.
The first block is the maintainer's vocabulary as it appears in the lectures and the
notebooks; the second block is what the guide adds or decides differently, each with its
reason.

| Use | Instead of | Example |
|---|---|---|
| rationalize | explain, make sense of | "how the phenomenology can be rationalized in terms of the band structure" |
| account for | describe, capture, model | "single-particle physics accounts for much of the phenomena" |
| give rise to, driven by | lead to, produce, induce, cause | "the interaction gives rise to a gap opening"; "gap opening driven by interactions" |
| phenomenology | behaviour, physics, features | "Do you observe the same phenomenology?" |
| emergence, appear, emerge | arise (fine too), manifest | "the emergence of a local moment at each site"; "a gap appears" |
| quantum many-body (as adjective) | strongly correlated, many-particle | "a quantum many-body Hamiltonian" |
| single-particle | one-body, free, non-interacting (used too, less) | "an effective single-particle Hamiltonian" |
| quartic term, four-fermion term | two-body term | "the quartic term is what makes the problem hard" |
| bilinear | quadratic | "the mean field turns the quartic term into a bilinear one" |
| creation and annihilation operators, field operators (always in that order) | ladder operators, second-quantized operators | "$c^\dagger_n$ creates an electron at site $n$" |
| mean-field theory, mean-field Hamiltonian, at the mean-field level | Hartree-Fock (rarely), self-consistent field | "interactions are treated at the mean-field level" |
| self-consistent, solve it self-consistently, self-consistency | iterate to convergence, fixed-point iteration | "the mean-field Hamiltonian depends on the ground state, so the problem is self-consistent" |
| hopping, first-neighbor hopping, hopping between site $i$ and site $j$ | tunneling amplitude, transfer integral | "a hopping to second neighbors bends the band" |
| the Hubbard interaction, the onsite $U$, onsite repulsion | local Coulomb term | "the onsite interaction $U$" |
| sites, site $n$ | atoms (unless a real material), orbitals (only when orbitals are meant) | "two sites connected by a hopping" |
| sublattice imbalance | staggered potential, mass term, Semenoff mass | "the sublattice imbalance opens a gap" |
| electronic structure (umbrella), band structure, dispersion, spectral function, density of states, local density of states | spectrum (used too), DOS profile, LDOS map | "what happens to the electronic structure and why" |
| a gap opens up, gap opening, the gap closes | gapping out, gap formation, gaps the spectrum | "a gap opens up regardless of the chemical potential" |
| reciprocal space, Brillouin zone | momentum space (acceptable), k-space | "opens up gaps in some parts of reciprocal space" |
| in the bulk, at the edge, edge states, in-gap states, zero modes | boundary modes, midgap states | "a gap in the bulk and chiral states at the edges" |
| correlated state, symmetry-broken state, order parameter | ordered phase, broken-symmetry phase | "the superconducting order parameter" |
| topological invariant, non-trivial, protected, robust | topologically nontrivial index, immune | "these edge states are protected" |
| chiral, helical (edge states) | unidirectional, counter-propagating spin-polarized | "helical states at the edges" |
| the thermodynamic limit, the non-interacting limit, the strongly interacting limit, at half filling, in units of $t$ | the bulk limit, weak/strong coupling (used less) | "$U=0$ is the non-interacting limit" |
| exotic, unconventional, sophisticated, non-trivial | novel, cutting-edge, remarkable, elegant | "unconventional superconductors" |
| STM, atomically resolved spectroscopy, ARPES, transport, Hall conductivity | experimental probes, spectroscopic measurements | "this is what one measures with STM" |
| "the way we do this is by", "the reason for this is", "just by", "regardless of", "as long as", "for concreteness", "as a reference" | "by virtue of", "owing to", "notwithstanding", "for the sake of clarity" | |
| "let us now look at", "we will now see how", "here we will show" | "in this section we discuss", "we now turn to", "in this notebook we explore" | |

| Use | Instead of | Why |
|---|---|---|
| onsite energy, onsite interaction, the onsite $U$ | on-site | The method is `h.add_onsite()`, the maintainer's notebook text says "the onsite interaction U", and the guide had 49 "onsite" to no "on-site" |
| mean-field Hamiltonian, tight-binding model, self-consistent calculation, first-neighbor hopping, spin-orbit coupling | mean field Hamiltonian, selfconsistent, tight binding | The written register hyphenates a compound modifier; the bare noun stays open ("the mean field" is fine) |
| band structure | bandstructure | 30 to 1 in the guide; the notebooks' "bandstructure" is the speech spelling |
| Zeeman field | | The term $\vec B\cdot\vec\sigma$ when it is an external field acting on the spin, `h.add_zeeman()` |
| exchange field, magnetic order, magnetization | | The same term when it is the material's own spin splitting, `h.add_exchange()`; the two methods add the same matrix, and the word follows the physics being described |
| spinful, spinless | spin-polarized, with/without spin | pyqula's own words (`has_spin`), and the maintainer's |
| Nambu basis, Nambu spinor, Bogoliubov-de Gennes (BdG) Hamiltonian | particle-hole basis | Spell out Bogoliubov-de Gennes once per chapter, then BdG |
| electron states and hole states, the electron copy and the hole copy | quasiparticle and quasihole branches | "the band structure shows both the electron and the hole states" |
| filling $\nu$, half filling, the Fermi energy, the chemical potential | electron density, doping level | `filling=0.5` is half filling; the Fermi energy is at zero after `h.set_filling()` |
| k-points, k-mesh, k-path, `nk` | momentum grid, sampling density | The API says `nk` and `kpath`; the prose says k-mesh and k-path; "Brillouin zone" is spelled out |
| broadening $\delta$ | smearing, Lorentzian width | The keyword is `delta`; say what it hides when it matters |
| in units of the hopping $t$, in units of the lattice constant | dimensionless, natural units | pyqula sets $t=1$ and the first-neighbor distance to 1; say it once per chapter where a number depends on it |
| a runnable version, an executed notebook | a demo, a worked example | The pointer sentence: "See `examples/...` for a runnable version" |
| modifies the Hamiltonian in place | mutates, returns a new object | The `add_*` methods change `h` in place; the `get_*` methods return a new object and leave `h` alone |

Words that do not appear in the maintainer's prose and should not appear in the guide: delve,
unpack, showcase, highlight (as a verb), underscore, elegant, intriguing, nuanced, robustly,
seamlessly, holistic, landscape (except "energy landscape", which the maintainer uses),
journey, dive, leverage, "under the hood", "out of the box", "battle-tested", "first-class".
Near-absent, and not to be added: beautiful, remarkable.

---

## 3. What not to do

The defaults of a language model that read wrong next to the maintainer's prose. The first
fifteen are the ones found in the course material; the guide adds six of its own.

1. **Em-dashes.** None, anywhere. Rewrite with a comma, colon, semicolon or parentheses.
2. **Appeals to authority.** No "well-known", "standard textbook result", "any standard
   textbook", "the literature", "it is easy to see". State the result.
3. **Year citations and narrative attributions.** No "(1931)", no "first proposed by X, later
   extended by Y". Field eponyms (Haldane model, Kane-Mele model, RKKY interaction, Sancho-Rubio
   decimation, Bethe-Salpeter equation) are vocabulary and stay.
4. **Signposting adverbs.** No "It is worth noting that", "Notably", "Crucially",
   "Importantly", "Interestingly", "Remarkably" as sentence openers. The maintainer's versions
   are "What is important is that", "Note that", "What matters is that", "The interesting
   point is that".
5. **Definition-first paragraphs.** Not "Quasiparticle interference (QPI) maps the
   momentum-space scattering pattern that a defect produces." Build it: the defect scatters,
   the states interfere, the LDOS is modulated, its Fourier transform is the pattern, then
   "this is what is called quasiparticle interference" (`VOICE_lectures.md`, section 9).
6. **Label-colon bullets in explanations.** Not "**Key insight:** ..." or "**Physical
   picture:** ...". Bullets are for the argument catalogue and for lists of inputs;
   everything else is prose.
7. **Generic headings.** Not "Introduction", "Overview", "Summary", "Key takeaways". The
   guide's headings name the physics or the quantity ("Including an onsite energy", "Spin
   splitting of an altermagnet").
8. **Compressed encyclopedic sentences.** Not "The half-filled honeycomb Hubbard model
   undergoes a Mott transition at $U_c\approx 2.3t$ within mean-field theory." Narrate: the
   density of states vanishes at the Dirac point, so a small interaction does nothing, and only
   when it becomes large enough does the gap open; the value comes out around 2.3.
9. **Over-polished instructions.** Not "Investigate the dependence of the spectral gap on the
   interaction strength." Write "Increase the interaction. What happens to the gap, and why?"
   (in the rare places the guide asks the reader to try something).
10. **Invented structure.** No closing summary on a chapter that has none, no "as a reminder"
    on a section that recalls nothing, no claim about a method that its code does not support.
11. **Formal hedging.** Not "arguably", "to some extent", "it could be argued". Use "in
    principle", "roughly", "at least", "in practice".
12. **Contractions.** "let's", "don't", "we'll" are speech. The guide says "let us", "do not",
    "we will".
13. **Exclamation marks and emojis.** Never.
14. **Rhetorical flourishes.** Not "full stop", "the skeleton the rest hangs on", "a rich zoo".
    When in doubt, use the plainer phrase.
15. **Reframing the reader.** Not "Consider a reader unfamiliar with..." or "For the
    uninitiated". The reader is a colleague who has seen materials physics and quantum
    mechanics.
16. **Maintainer material.** No `src/` paths, test names, benchmark numbers, registry
    mechanics or fix histories. If a caveat needs a number to be useful ("the
    `nk=140` above takes minutes; `nk=60` takes about 40 seconds") the number stays and the
    profiling that produced it does not.
17. **A section that is only an argument list.** Every method gets its physics sentence before
    the code, even a one-keyword subsection.
18. **A figure nobody reads.** Every figure gets the paragraph that reads it (`VOICE_lectures.md`, 5.8), with the
    numbers it shows; do not write "as shown in the figure" and stop there. A section that
    computes nothing (a keyword, a file, a switch) has no figure.
19. **Re-voicing the maintainer's own sentences.** In the canonical chapters (`VOICE_lectures.md`, section 1) the
    opening sentence of a chapter or subsection may be rewritten into the intro register,
    since it is the sentence a reader lands on and the one that names the method. Everything
    after it is kept: the sentences that carry an equation or lead into a code block, and the
    "Possible inputs" bullets, get fixes only (a typo, a dropped article, an agreement, a
    spelling decision from section 2), and the build-up and the reading of the result are
    added around them rather than written over them.
20. **Touching the code while rewriting the prose.** The blocks are copied by the reader and
    tested only for names. A prose pass leaves every block byte for byte, and a change to a
    block is its own commit with its own reason.
21. **Hedging about what the code does.** Not "should return", "may raise", "is expected to".
    Run it or read it, then state it: "returns the k-points and one energy per band", "raises
    `ValueError` naming the accepted modes".

---

## 4. Checklist before finishing

- [ ] Each section gives what is computed, its formula and its physical meaning before the
      code, and names its method before the code block.
- [ ] Every snippet is followed by what its arrays contain and what to look for, and the code
      inside the block is byte for byte what it was (or the change is its own commit).
- [ ] The keywords are one-line bullets, and no bullet grew a paragraph.
- [ ] Sentences are short, mostly 10 to 20 words, one idea each.
- [ ] Not a single em-dash or spaced double hyphen; no contractions; no "worth noting",
      "notably", "crucially", "well-known", "textbook", "literature", "delve", "leverage"; no
      exclamation marks; no year citations.
- [ ] Spellings follow section 2: onsite, mean-field (modifier), self-consistent,
      tight-binding (modifier), band structure; compound modifiers hyphenated.
- [ ] No maintainer material came back in (paths into `src/`, benchmark tables, registry
      mechanics, fix histories).
- [ ] Cross references are links to the page, and every link resolves.
- [ ] `python -m pytest tests/documentation` passes, run without a pipe.
- [ ] `mkdocs build` passes in strict mode, and `documentation/build_guide_pdf.py` builds the PDF.
- [ ] A new or moved page or section follows the rules of section 5, reading order first.

---

## 5. The shape of the guide

The place of a page in the nav and of a section in a page is locked by the maintainer on
14 December 2026 to one criterion: "what matters is that the user guide is coherent intuitive
and pedagogical", and the rules below exist "so that the guide does not drift away in the future
from coherent intuitive and pedagogical". An earlier plan or an earlier decision about the layout
is information, never the reason to keep a page or a section where it is. The rules hold for every
change of the guide: a new section of a new feature, a new page, a moved section, a change of the
nav in `mkdocs.yml`. Each rule comes with the check that tells whether it holds.

- **Reading order.** Along the nav, a page relies only on pages before it. Check: every concept
  a page uses without defining it, and every "as in" or "see" link it needs to be understood,
  points backward in the nav. A link forward is a pointer to more, never a prerequisite.
- **One home per concept.** A formalism (the Nambu basis, the mean-field loop, the RPA, the
  kernel polynomial expansion, the decimation of a semi-infinite system) is built once, on the
  page of its subject. Another page names it in one sentence and links to it. Check: the
  defining equation of a formalism appears on one page.
- **One function per quantity.** The same observable is computed with the same public method on
  every page. Check: two sections that compute the same quantity call the same function.
- **One subject per page.** A section goes to the page whose subject it is, not to the page that
  was open, nor to the page of the module that implements it. When no page fits, it becomes a new
  page, placed in the nav by the reading order. Check: the title of the page names what every
  `##` section computes. A page above about 1000 lines is checked for a second subject.
- **No duplicates.** A second appearance of the same physics on another page is either a
  different case that the first does not show (a Chern insulator next to a quantum spin Hall
  insulator), with a link to the first, or it is removed and replaced by the link.
- **Tabs by subject.** A tab groups pages by physics subject. Pages about running the code
  (parallelism, the GPU, output files, errors) are in Running pyqula, and a numerical method
  gets its own page only when it serves several observables. Check: the tab name says what
  every page in it is about.
- **Simplest case first, inside a page.** The first `##` section of a page is the simplest
  system that shows its subject, and the later ones generalize it. A `###` section is about the
  subject of its `##` section. Check: a reader who stops after the first section has the main
  idea of the page.
- **A move is complete.** A moved section gets an opening sentence that reads correctly in its
  new place, its "above" and "previous section" become links, its `](#anchor)` links become
  `](page.md#anchor)`, and every link into its old place is repointed. Check: the checks of
  section 4 pass, and a grep of the old anchor finds nothing.
