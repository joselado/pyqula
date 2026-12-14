# More pedagogy in the user guide: sketches, highlights, grouping, missing topics

Plan of 29 November 2026. Nothing is built. The maintainer asked for more
pedagogical value in the website: some sketches, some highlights, a better
grouping of the topics, and the topics that are missing. Every text added by
this plan follows `documentation/VOICE.md`, with
`documentation/guide/hamiltonian.md` as the model page.

## What exists today

- 39 pages, flat in `documentation/guide/`, 116,000 words. The nav of
  `mkdocs.yml` has 9 tabs.
- 107 computed figures, each a light and dark PNG pair in
  `documentation/guide/img/`, each from one script
  `documentation/figures/<page>_<id>.py` through `style.save()`. The
  conventions are in `documentation/figures/README.md`, the record in
  `guide_figures_followups.md` (nothing open). This plan does not redo them.
- No schematic anywhere. Every figure is a plot of a computed observable. No
  SVG file exists in the guide.
- No `!!!` admonition in any page. The only callout is the collapsed
  `??? example "Code of this figure (...)"` block.
- `mkdocs.yml` already enables `admonition`, `pymdownx.details`,
  `pymdownx.superfences`, `pymdownx.arithmatex` and `pymdownx.snippets`.
  Nothing has to be added for the highlights.
- `tests/documentation/test_user_guide_snippets.py` globs every `*.md` of the
  guide, so a new page is tested without any change. A snippet inherits names
  only from earlier snippets under the same `##` heading of the same page.
  This matters when a section moves to another page.

## 1. Sketches

A sketch shows the setup of a calculation, before any number. The rule: a
sketch where a section introduces a geometry, a setup or a method, at most
one per `##` section, and none where a computed figure already shows it.

Two kinds:

- (a) Schematic. Drawn with matplotlib patches and arrows, no pyqula
  calculation behind it.
- (b) Drawn from pyqula. The positions, the lattice vectors, the reciprocal
  vectors or the k-path come from the objects of the snippet on the page
  (`g.r`, `g.a1`, `g.get_kpath()`), so the sketch cannot drift from the code.

Prefer (b) whenever a geometry object exists.

| # | Page, section | What the sketch shows | Kind |
|---|---|---|---|
| 1 | `index.md`, A first calculation | The four steps as boxes: geometry, Hamiltonian, terms, observable, with the call under each | a |
| 2 | `geometry.md` (new), first section | Honeycomb lattice, unit cell shaded, $\mathbf a_1$, $\mathbf a_2$, the two sublattices in two colors | b |
| 3 | `geometry.md`, supercells and ribbons | The same lattice with a 3x3 supercell, a zigzag ribbon and an island cut from it | b |
| 4 | `hamiltonian.md`, Second and third neighbor hopping | One site with its first, second and third neighbor bonds, labelled $t_1$, $t_2$, $t_3$ | b |
| 5 | `hamiltonian.md`, Orbital magnetic field | One plaquette, the Peierls phase on each bond, the flux $\Phi$ through it | a |
| 6 | `bands-and-dos.md`, Band structure | Brillouin zone of the honeycomb lattice with $\Gamma$, K, M, K' and the default k-path | b |
| 7 | `unfolding.md`, Folding and unfolding | Brillouin zone of the primitive cell with the smaller zone of the supercell inside | b |
| 8 | `superconductivity.md`, The Nambu basis | Electron band and its hole copy mirrored at the Fermi level, the gap $2\Delta$ where they cross | a |
| 9 | `mean-field.md`, top | The self-consistent loop: guess, mean-field Hamiltonian, diagonalization, expectation values, mixing, convergence test | a |
| 10 | `transport.md`, top | Left lead, scattering region, right lead, with $\Sigma_L$, $\Sigma_R$ and $H_C$ | a |
| 11 | `transport.md`, Superconductor-metal transport | Andreev reflection: electron in, hole out, a Cooper pair in the superconductor | a |
| 12 | `embedding.md`, top | An infinite crystal with one changed cell, next to a supercell with the defect repeated | b |
| 13 | `spectral-functions.md`, Surface spectral function | Semi-infinite stack of layers, the surface layer marked | a |
| 14 | `topological-invariants.md`, Chern number | A ribbon with the two chiral edge channels and their directions | a |
| 15 | `spin-response.md`, Collective modes and magnon bands | A chain of precessing spins with one wavelength of a magnon | a |
| 16 | `excitons.md`, top | Valence and conduction band, one electron-hole pair, the interaction $W$ between them | a |
| 17 | `pseudofermions.md`, Kondo lattice | Conduction sites and local moments, coupled by $J_K$ | a |

Order of value: 2, 6, 10, 1, 9, 4, 8, 11, then the rest.

Not needed, since a computed figure already does it: the band structure with
the DOS (`bands_dos.py`; only add a Fermi-level line to it), the Berry
curvature map (`topology_chern.py`, `operators_berry.py`), the Wannier
center winding (`topology_wannier.py`).

### Format, and how the two builds read it

The sketches go through the same pipeline as the computed figures: a script
`documentation/figures/<page>_sketch_<id>.py` that ends with `style.save()`
and writes the light and dark PNG pair into `documentation/guide/img/`.

- Website: the same two-line `#only-light` / `#only-dark` markdown as today.
- PDF: `light_figures_only()` already keeps the light PNG, and
  `--resource-path` already finds `img/`. No change in
  `build_guide_pdf.py`.
- `style.py` gains two small helpers: an option of `save()` that hides the
  axes, and `style.lattice(ax, g, c)`, which draws the sites and bonds of a
  geometry. Add the sketch scripts to `run_all.sh`.
- Kind (b) keeps the collapsed "Code of this figure" block, because a reader
  wants to draw his own lattice. Kind (a) has no code block.
- `documentation/figures/README.md` gets a section "Sketches" with the rule
  above, next to "one figure per section that computes an observable".

The alternative is SVG, sharper for line art. It costs more. xelatex cannot
read SVG, so pandoc calls `rsvg-convert`, which is not installed here and is
not in the apt list of `.github/workflows/guide.yml`. The PDF step of the
workflow is `continue-on-error`, so the published PDF would disappear
without any failure. SVG then needs either `librsvg2-bin` in the workflow,
or a PDF twin written by the script and a line in `light_figures_only()`
that turns `.svg)` into `.pdf)`. Recommendation: PNG now. Move the sketches
to SVG only if they look blurred on the site.

Do not set image sizes in the markdown (`attr_list` is not enabled, and its
syntax is not the one of pandoc). Set the size in the script.

## 2. Highlights

Four boxes, always with a title, in the same words on every page. The text
inside follows the same voice as the page.

| Box | Markdown | Use | Limit |
|---|---|---|---|
| In short | `!!! abstract "In short"` | Two to four bullets under the page title: what the page computes and with which method | One per page |
| Convention | `!!! info "Convention"` | A unit, a sign or a normalization that the reader needs to compare with a paper ("conductances are in $e^2/h$ and the two spins count as two channels") | Two per page |
| Pitfall | `!!! warning "Pitfall"` | A mistake that gives a wrong number or no error at all (`h.add_...()` returns `None`; `h.add_swave()` on a Hamiltonian without Nambu; a k-mesh too small for the broadening) | Two per page |
| Try it | `!!! question "Try it"` | One parameter to change and what to look at, as the quiz bullets of the course notebooks ("Change the value of the superconducting order, what happens to the gap?") | One per `##` section |

No box around formulas. A displayed formula already stands out, and every
page would have ten of them. No generic `!!! note`: "Note that" stays a
sentence in the prose. A box never holds new physics that the text does not
have, and never an internal detail.

First candidates: in `index.md`, the pitfall that `import pyqula` exposes
nothing; in `hamiltonian.md`, the pitfall that mutators act in place and the
convention on $t=1$; in `transport.md`, the $e^2/h$ convention; in
`superconductivity.md`, the Nambu pitfall; in `mean-field.md`, the pitfall
that the result can depend on the initial guess.

### What the PDF build does with them

`admonitions_to_quotes()` in `build_guide_pdf.py` already turns
`!!! type "Title"` into a block quote with a bold title. Two gaps:

- An admonition without a title loses its label. The rule "always a title"
  avoids it; a static test enforces it (below).
- A `???` or `???+` block other than "Code of this figure" passes to pandoc
  as raw text. Extend the regex to `^(?:!!!|\?\?\?\+?) \w+(?: "(.*)")?`, and
  keep `figure_code_to_pointer()` running first.

Optional, later: a colored box in the PDF, with a `tcolorbox` environment
from a LaTeX header (`-H`); `texlive-latex-extra` is already in the workflow.

New static test in `tests/documentation`: every `!!!` has a title, the pair
(type, title) is one of the four, and the count per page is within the
limits.

## 3. Topic distribution

Settled on 14 December 2026 with a different nav, which is built. The
maintainer picked four new tabs instead of the "Models" tab below: Magnetism
(exchange, altermagnets, spin response and magnons), Correlated models
(`pseudofermions.md`, now "Spinon mean field", and the split
`kondo-lattice.md`, "Kondo and Anderson lattices"), Classical models
(classical spins, Ising, lattice gas) and Running pyqula (parallelism, GPU,
files, errors). Long-range modulations and structural relaxation went to
Hamiltonians, defects in infinite systems to Spectra, and Methods keeps KPM
and Wannierization. The files and the figure names did not change. Still
open from this section: the moves inside pages (plasmons to
`charge-response.md`, second-harmonic generation, the TMD model, the split of
`topological-invariants.md`) and the new pages.

Limits found in the build, which shape the proposal:

- Keep the directory flat. `local_links_to_text()` matches only `name.md`
  links, and the images are `img/...` relative to the guide.
- Every nav line stays `Title: file.md`, which is what `nav_pages()` reads.
- There is no redirects plugin. A renamed file breaks the published URL and
  the `<page>_<id>.py` names of its figures. So: move pages in the nav, and
  create files only for new pages and for three splits.
- Hamiltonian, Operators, Superconductivity, Mean field, Topological
  invariants and Transport contain the maintainer's own prose. A split of
  them moves the text verbatim, code blocks byte for byte.

What is wrong today:

- No page on geometries. The newcomer meets ribbons, supercells and islands
  in passing, on about 30 pages.
- "Methods" mixes numerical methods, classical models and practical pages.
- "Spectra" holds two model pages (altermagnets, long-range modulations).
- Defects in infinite systems sits under Transport, but it computes a local
  density of states.
- Plasmons are at the end of `spin-response.md`; the charge channel is
  `charge-response.md`.
- Second-harmonic generation is in `optical-conductivity.md` (5800 words);
  `nonlinear-response.md` links back to it.
- `pseudofermions.md` (8600 words) holds two subjects, spinons and Kondo
  lattices. `topological-invariants.md` (8700 words) has 13 sections.
- The transition metal dichalcogenide model closes the first page a newcomer
  reads.

| Current nav | Proposed nav |
|---|---|
| **Home**: `index.md` | **Home**: `index.md`, with a new section "A path through the guide" |
| **Hamiltonians**: Building a Hamiltonian; Operators; Non-Hermitian Hamiltonians | **First steps**: Lattices and geometries `geometry.md` (new); Building a Hamiltonian `hamiltonian.md`; Spin-orbit coupling and magnetic order `spin-orbit.md` (new); Band structures and DOS `bands-and-dos.md`; Operators `operators.md`; Plotting and saving results `plotting.md` (new) |
| **Spectra**: Band structures and DOS; Local density of states; Spectral functions; Quasiparticle interference; Band unfolding; Long-range modulations; Altermagnets | **Spectra**: Local density of states `ldos.md`; Spectral functions `spectral-functions.md`; Quasiparticle interference `qpi.md`; Band unfolding `unfolding.md`; Defects in infinite systems `embedding.md`; Large systems with the kernel polynomial method `kpm.md` |
| **Interactions**: Superconductivity; Mean-field Hubbard models; Exchange interactions; Pseudofermion mean field | **Interactions**: Superconductivity `superconductivity.md`; Mean-field Hubbard models `mean-field.md`; Exchange interactions `exchange.md`; Spinon mean field `pseudofermions.md`; Kondo lattices `kondo-lattice.md` (split) |
| **Topology**: Topological invariants; Quantum geometry; Topology in real space; Entanglement | **Topology**: Topological invariants `topological-invariants.md`; Invariants from symmetry eigenvalues `symmetry-indicators.md` (split); Quantum geometry `quantum-geometry.md`; Topology in real space `real-space-topology.md`; Entanglement `entanglement.md` |
| **Response**: Optical conductivity; Nonlinear response; Charge response and RKKY; Spin response and magnons; Excitons | **Response**: Optical conductivity; Nonlinear response (gains Second-harmonic generation); Charge response, plasmons and RKKY `charge-response.md` (gains the plasmon section); Spin response and magnons; Excitons |
| **Transport**: Quantum transport; Defects in infinite systems | **Transport**: Quantum transport `transport.md`; Heterostructures and interfaces `heterostructures.md` (new) |
| **Methods**: Kernel polynomial method; Wannierization; Structural relaxation; Classical spin models; Lattice gas models; Ising models; Parallelism; GPU; Output files; Errors | **Models**: Transition metal dichalcogenides `tmdc.md` (split from `hamiltonian.md`); Altermagnets; Long-range modulations `ultracell.md`; Twisted bilayers `relaxation.md` (gains the geometry of a twisted bilayer); Non-Hermitian Hamiltonians; Classical spin models; Lattice gas models; Ising models |
| | **Running pyqula**: Wannierization; Parallelism; GPU; Output files; Errors |
| **Reference**: Geometry; Hamiltonian; Other classes | **Reference**: unchanged |

Ten tabs instead of nine. The superconducting mean field stays in
`mean-field.md` and the exchange-driven pairing in `exchange.md`, each
already linked to `superconductivity.md`; no merge there.

Path for a newcomer, written as a numbered list in `index.md` and repeated
as one "next page" sentence at the end of each page of the path:

1. `geometry.md`: a lattice, its unit cell, a supercell, a ribbon.
2. `hamiltonian.md`: the first band structure, hoppings, fields, filling.
3. `bands-and-dos.md`: k-paths, the density of states, convergence.
4. `operators.md`: bands colored by spin, sublattice or position.
5. `spin-orbit.md`: the terms that the topology pages use.
6. `superconductivity.md`, then `mean-field.md`: interactions.
7. `topological-invariants.md`: Chern number and $Z_2$.
8. `transport.md`: conductance of a junction.

## 4. Missing topics

Found by comparing the methods of `src/pyqula/hamiltonians.py`, the README
FUNCTIONALITIES list, `examples/` and the notebooks with the guide. Ranked
by how many users need it.

1. **Geometries.** The lattice builders of `geometry`, `g.get_supercell()`,
   ribbons, islands, `g.remove()`, 0D to 3D. Today only four entries in
   `reference-geometry.md`. New page `geometry.md`. Every user needs it.
2. **Spin-orbit coupling and standard terms.** `h.add_rashba()`,
   `h.add_kane_mele()`, `h.add_haldane()`, `h.add_soc()`,
   `h.add_antiferromagnetism()`, `h.add_sublattice_imbalance()` are used on
   many pages and defined on none, with no formula. New page `spin-orbit.md`.
3. **k-paths, k-meshes and convergence.** A custom k-path
   (`examples/2d/custom_path`), the choice of `nk` against the broadening
   `delta`, the gap with `h.get_gap()` (one mention). New sections in
   `bands-and-dos.md`.
4. **Plotting and saving.** No page has a matplotlib line, and `h.save()`
   and `h.load()` are never named (`examples/2d/save_and_load`). `index.md`
   says that the plotting is left to the reader. One short page with one
   recipe per kind of output (bands, colored bands, a map) would help every
   newcomer. The maintainer decides if this stays out by choice.
5. **Heterostructures, interfaces and stacks.** The geometry side of
   `heterostructures.build()`, the interfacial spectral function (a README
   bullet, two passing mentions), multilayers and twisted bilayers
   (`specialgeometry.twisted_bilayer`, many `examples/2d/tbg_*`). New page
   `heterostructures.md` and a section in `relaxation.md`.
6. **Mean-field practice.** Constrained calculations, the identification of
   the order parameter, restarting from a saved mean field. README bullets
   6 and 7 of the mean-field list have a notebook and no section.
7. **Spin spirals, strain, other field terms.** `h.generate_spin_spiral()`,
   `h.add_strain()`, `h.add_peierls()`, `h.add_inplane_bfield()` have a
   reference entry and no section (`examples/2d/spiral_*`,
   `strained_honeycomb`, `bilayer_inplane_bfield`).
8. **Operator-resolved transport.** A README bullet with a notebook, no
   mention in `transport.md`.
9. **Surface Green's functions by renormalization.** A README bullet, two
   mentions in `spectral-functions.md`. Lowest: one paragraph is enough.

Items 1 to 4 are new pages or sections for every user. Items 5 to 9 are for
a part of the users and can wait. A method not already documented is checked
against the code before its formula is written.

## 5. Order of work

Each step is one commit. After each: `mkdocs build` (strict) passes,
`python -m pytest tests/documentation` passes, and
`python documentation/build_guide_pdf.py` writes the PDF. Figures are run on
one core.

| Step | What | Size | Verify |
|---|---|---|---|
| 0 | Proof on one page: one sketch (#10) and one Pitfall box in `transport.md`. Extend the regex of `admonitions_to_quotes()`. Add `style.lattice` and the no-axes option | S | Both themes on the site; the box and the sketch in the PDF. The maintainer approves the look before any other step |
| 1 | Nav-only regrouping: the new tabs, no file touched except `mkdocs.yml` | S | PDF chapter order follows the nav |
| 2 | `geometry.md` with sketches 2 and 3; entry in `reference-geometry.md` where missing | M | Every `geometry.<factory>` named exists (the static test checks it) |
| 3 | "A path through the guide" in `index.md`, sketch 1, the "next page" sentences | S | Links resolve in strict mode |
| 4 | Sketches 4 to 9 and 11 on the pages of the path | M | One sketch per section at most; captions say what is drawn |
| 5 | The four boxes on the eight pages of the path; the static test on boxes | M | The limits per page hold; no box repeats the sentence above it |
| 6 | `spin-orbit.md`; k-paths and convergence in `bands-and-dos.md` | M | Each formula checked against the code |
| 7 | Section moves: plasmons to `charge-response.md`, SHG to `nonlinear-response.md`. Update the links and anchors that point to them | S | Snippet test (a moved snippet must not need a name from the section it left); code blocks byte for byte |
| 8 | Splits: `tmdc.md`, `kondo-lattice.md`, `symmetry-indicators.md`. Rename the figure scripts and images with them, or record the exception in the figures README | M | Old anchors searched in the guide, README and notebooks; `git diff` shows moved text only |
| 9 | `plotting.md` if approved; `heterostructures.md`; missing topics 6 to 9 | L | New snippets run once by hand |
| 10 | Remaining sketches (12 to 17) and boxes on the other pages | M | As steps 4 and 5 |
| 11 | `refresh-docs` skill: counts, README, PDF | S | As the skill says |

Steps 0 to 5 give most of the pedagogical value and touch no existing
sentence. Steps 7 and 8 are the only ones that change published URLs or
anchors; they can be skipped without loss for the rest.

## Decisions for the maintainer

- PNG or SVG for the sketches (section 1).
- The four boxes and their titles; whether "Try it" is wanted (section 2).
- The three splits of step 8, which touch pages with the maintainer's prose.
- Whether the guide gets a plotting page (missing topic 4).
