# The dressed response of a superconductor: the generalized RPA in the Nambu basis

This record is about the dressed (RPA) response of a Nambu Hamiltonian with an onsite Hubbard
$U$. It was built on 13 December 2026, as the repair of the item that bug audit 12 left open:
the dressed spin response of a magnetized or triplet superconductor, and the charge RPA of a
superconductor, had no vertex for the pairing fluctuations. The code is
`src/pyqula/chitk/channelchi.py`, and the tests are in `tests/chi/test_channel_response.py`.
The module was `chitk/nambuchi.py` and its vertex builder `hfb_vertex` until the same day,
when the normal state without Nambu spinor got the same repair in four channels; the section
"The normal state in four channels" at the end has that build. The
record has the derivation with every factor, the measurements, what is refused, and what is
left unbuilt.

## What the mean-field loop keeps

The vertex of a linear response has to be the second derivative of the energy that the
mean-field loop minimizes. If it is not, the response is not the derivative of the converged
state. So the first question is which decoupling the loop uses. Every Nambu loop goes through
one function, `scftk.superscf.get_mf_bdg`. It keeps three terms of $U n_\uparrow n_\downarrow$:

- the Hartree term, $U\langle n_\downarrow\rangle n_\uparrow + U\langle n_\uparrow\rangle n_\downarrow$,
- the Fock term, the spin flip, $-U\langle c^\dagger_\uparrow c_\downarrow\rangle c^\dagger_\downarrow c_\uparrow + {\rm h.c.}$,
- the anomalous term, $U\langle c_\downarrow c_\uparrow\rangle c^\dagger_\uparrow c^\dagger_\downarrow + {\rm h.c.}$

This is the full Hartree-Fock-Bogoliubov decoupling. Its energy on one site is

$$
E_U = U\left[\langle n_\uparrow\rangle\langle n_\downarrow\rangle
- |\langle c^\dagger_\uparrow c_\downarrow\rangle|^2
+ |\langle c_\downarrow c_\uparrow\rangle|^2\right]
= U\left[\frac{n^2}{4} - \mathbf S^2 + \frac{P_x^2 + P_y^2}{4}\right] .
$$

Here $n$ is the charge, $\mathbf S$ the spin, with $S_z = (n_\uparrow - n_\downarrow)/2$ and
$S_x + iS_y = \langle c^\dagger_\uparrow c_\downarrow\rangle$, and $P_x$, $P_y$ are the
expectation values of the two Hermitian pairing operators

$$
P_x = c^\dagger_\uparrow c^\dagger_\downarrow + c_\downarrow c_\uparrow , \qquad
P_y = i\,(c_\downarrow c_\uparrow - c^\dagger_\uparrow c^\dagger_\downarrow) ,
$$

so that $F = \langle c_\downarrow c_\uparrow\rangle = (P_x - iP_y)/2$ and
$|F|^2 = (P_x^2 + P_y^2)/4$. An onsite interaction has exactly these six real channels per
site, because the onsite triplet pairing vanishes by the Pauli principle.

## The vertex

The mean field is the first derivative, $H_{MF} = H_0 + \sum_a \phi_a O_a$ with
$\phi_a = \partial E_U/\partial\langle O_a\rangle$:

$$
\phi_n = \frac{U}{2}\,n , \qquad \phi_{\mathbf S} = -2U\,\mathbf S , \qquad
\phi_{P_x} = \frac{U}{2}\,P_x , \qquad \phi_{P_y} = \frac{U}{2}\,P_y .
$$

These are the familiar forms: the first two give
$U\langle n_\downarrow\rangle n_\uparrow + U\langle n_\uparrow\rangle n_\downarrow$, and the last
two give $U(F c^\dagger_\uparrow c^\dagger_\downarrow + F^* c_\downarrow c_\uparrow)$, the gap
$\Delta = UF$. The vertex is the second derivative,

$$
V = \mathrm{diag}\left(\frac{U}{2},\,-2U,\,-2U,\,-2U,\,\frac{U}{2},\,\frac{U}{2}\right)
\quad\text{in the order}\quad (n, S_x, S_y, S_z, P_x, P_y) ,
$$

on every site, with the $U$ of that site, and zero between sites. With a field
$H' = \sum_b h_b O_b$ the expectation values change by
$\delta\langle O_a\rangle = \chi^0_{ab}(h_b + V_{bc}\,\delta\langle O_c\rangle)$, so

$$
\chi = \chi_0\,(1 - V\chi_0)^{-1} ,
$$

with $\chi_0$ the matrix of the bare responses of the six operators on every site. This is the
form that `chitk.rpa.chi_ops_RPA` already computes, so no new kernel was needed. The charge
entry and the spin entry are the ones the package had. What is new is the pairing entry, and
that the six channels are dressed together. The bare response mixes them: the charge with
$P_x$ in any superconductor away from half filling, the charge with $P_y$ at finite frequency,
$S_z$ with the charge and $P_x$ in a magnetized state, and the spin with the pairing at finite
$q$ in a triplet state.

The build does not keep this formula by hand. `get_mf_bdg` is linear in the density matrix, so
`channelchi.channel_vertex` feeds it the density matrix with unit expectation value of one channel
and projects the mean field that comes out on the six channels. For $U=1$ this gives
$\mathrm{diag}(0.5,-2,-2,-2,0.5,0.5)$, with no entry between channels and nothing outside the
six matrices. So the vertex follows the loop if its decoupling changes. The interaction is read
from `h.Vchannels["d"]` after a loop of `integration="ed"`, and from `h.V` after a loop of
`integration="triangle"`; both give the same vertex.

## The operators in the Nambu basis

The Nambu spinor of a site is
$\Psi = (c_\uparrow, c_\downarrow, c^\dagger_\downarrow, -c^\dagger_\uparrow)$, and a one-body
operator is $\tfrac12\Psi^\dagger O\Psi$ plus a constant. The six matrices are $\tau_z$ for
$n-1$, $\sigma_a/2$ on the electrons and on the holes alike for $S_a$, $\tau_x$ for $P_x$ and
$\tau_y$ for $P_y$. One can check that $\Psi^\dagger\tau_x\Psi = 2P_x$ and
$\Psi^\dagger\tau_y\Psi = 2P_y$. The registry operator `"spair"` is $(\tau_x + i\tau_y)/2$. The
bare response is half of the Lindhard sum over every BdG state, the factor of
`chiAB._nambu_factor`. The basis of a cell is ordered by site first, then electron and hole,
then spin, so the projector of a site comes from `operators.index`.

## The zero mode and the conservation of the charge

The rotation $c \to e^{i\theta}c$ takes $F$ to $e^{2i\theta}F$ and does not change the energy,
so every rotated state is self-consistent with no field. To first order
$\delta(P_x, P_y) = 2\theta\,(P_y, -P_x)$ on every site, and nothing else changes. Calling this
vector $g$,

$$
(1 - \chi_0 V)\,g = 0 \qquad\text{at } q=0,\ \omega=0 ,
$$

at the temperature of the loop and at a fixed chemical potential. For a real gap this is
$1 - \tfrac{U}{2}\chi^0_{P_yP_y} = 0$, which is the gap equation. This is the
Anderson-Bogoliubov mode at $q=0$. The total charge commutes with the Hamiltonian, so the
dressed charge response at $q=0$ vanishes at every finite frequency. Both follow from the
vertex being the second derivative of the energy of the loop.

## The paper

The formalism is the generalized RPA of R. Ganesh, A. Paramekanti and A. A. Burkov,
arXiv:0904.4474, read from its TeX source: Eq. (20),
$\chi^{GRPA} = (1 - U\chi^0 D)^{-1}\chi^0$ with $D = \mathrm{diag}\{2,1,1\}$, and its
derivation in Appendix B. The conventions differ. The paper has $H = -U n_\uparrow n_\downarrow$
with $U>0$, the operators $\rho = n/2$, $\Delta = c_\downarrow c_\uparrow$ and
$\Delta^\dagger$, and the perturbation $-hO$. With $U_{\rm pyqula} = -U_{\rm paper}$ the $2U$
of the paper on $\rho$ is $U/2$ on $n$, and its $U$ on $\Delta$ and $\Delta^\dagger$ is $U/2$ on
$P_x$ and on $P_y$. The paper has no spin channel, because its state is not magnetized. The
spin entry $-2U$ is the Fock term of the same decoupling. No open-source code was found to
compare with, so the oracle is the finite difference of the loop of pyqula.

## What was measured

All on the chain with $U=-2$, onsite energy 0.4, $T=0.1$, a fixed chemical potential and a loop
tolerance of $10^{-10}$ to $10^{-12}$, against the central finite difference of the loop
converged again in a field of $\pm10^{-4}$.

| case | quantity | derivative of the loop | six channels | before |
|---|---|---|---|---|
| no field, $q=0$ | $nn$ | -0.5935591608 | -0.5935591579 | -0.5883116717 |
| Zeeman 0.15 along $z$, $q=0$ | $zz$ | -0.0291607023 | -0.0291607007 | -0.0242160068 |
| Zeeman 0.15 along $z$, $q=0$ | $xx$ | -0.0168700115 | -0.0168700109 | -0.0168700109 |
| field (0.06, 0.09, 0.08), $q=1/2$ | $nn$ | -1.1233764 | -1.1233763 | -0.8976292 |

- The residual $\|(1-\chi_0V)g\|$ on the phase generator is $4\times10^{-11}$ for a loop
  tolerance of $10^{-10}$.
- $|\chi_{nn}(q=0,\omega=0.3)|$ at $\delta=10^{-4}$ is $7\times10^{-6}$. The charge-only
  vertex with the $U$ and the temperature of the loop gives 0.66. The public call before the
  build gave 0.42 with its defaults ($U=0$, the bare response) and 0.73 with $U=-2$ and its
  default $T=\delta$.
- Two sites per cell with different onsite energies, Rashba coupling, a Zeeman field in a
  generic direction, a different $U$ on each site and a complex gap: the block $(n,\mathbf S)$
  agrees with the finite difference to $9\times10^{-8}$ of 1.86. The spin-only vertex was off
  by $5\times10^{-4}$ and the charge-only one by 0.20.
- A triplet $p$-wave pairing in $h_0$ with $U=1.5$: the whole $6\times6$ matrix agrees to
  $10^{-9}$ at $q=0$. There the onsite pairing decouples from the spin by parity, and the error
  of the spin-only vertex came from the charge. At $q=0.1$ the bare coupling of the spin to the
  pairing is 0.105 and it changes the spin block by $7.5\times10^{-3}$ of 0.116.
- At $q=1/2$ the response of the one-site chain equals the staggered derivative of the loop of
  the doubled cell to $6\times10^{-8}$ on the block of six responses to four fields. This is the
  check at finite $q$, and the response of the doubled cell at $q=0$ is the check that each
  site sits where the code thinks in the Nambu basis.
- The recorded singlet case of `chi-2` (pairing 0.3 in $h_0$, $U=0.8$) does not change:
  $zz = -0.037978286197$ before and after.
- The collective modes are in the dressed response: a mode at $\omega = 0.085, 0.17, 0.33$ for
  $q = 0.01, 0.02, 0.04$, linear in $q$, with a minimum near twice the Fermi wavevector. In a
  Zeeman field the transverse spin mode at $q=0$ sits at the bare Zeeman splitting, the Larmor
  theorem.

## The static point $q=0$, $\omega=0$

At $q=0$ the bare coupling of the charge to the phase is proportional to the frequency, and
the kernel of the phase mode to its square. With the Lorentzian broadening the frequency is
$\omega - i\delta$, so at $\omega=0$ the plain inverse divides a coupling of order $\delta^2$ by
a kernel of order $\delta^2$ plus the residual of the loop. The result depends on which is
larger. On the chain without a Zeeman field (nk=100, loop tolerance $10^{-12}$) the charge
response is -0.5936 for $\delta$ up to $10^{-10}$, about -0.61 at $10^{-7}$, a value that
moves with the residual of the loop, -0.008 at $10^{-5}$ and -0.0103 from $10^{-3}$ on, which
is the thermal term of the degenerate pairs alone and the response of nothing.

The rule that was built: in the dressed response of a superconductor, at $q=0$ (a reciprocal
lattice vector included), the entry at $\omega=0$ takes the bare response in its static limit,
$\delta=10^{-12}$, at the temperature of the call. An entry counts as $\omega=0$ when
$|\omega|<10^{-12}$, since the middle of `np.arange(-0.3,0.31,0.1)` is $5.6\times10^{-17}$.
This is the rule the Mermin broadening of `chiAB.py` has at $\omega=0$. It sits in the
function of one $q$, so the local response (`q=None`) has it too. It is not in any pole scan,
and a normal state keeps the plain inverse. Two limits of the rule are stated in the
docstrings:

- A static response at small $q$ still wants $\delta$ far below $cq$, with $c$ the velocity
  of the phase mode, as a normal metal wants it below $vq$. At $q=0.01$ the chain without the
  field gives -0.5939 at $\delta=10^{-9}$ and -0.2466 at $\delta=0.1$.
- $\omega=0$ is an isolated point of a frequency scan at $q=0$: at $\omega=10^{-6}$ the
  response is -0.0103.

If a scan in frequency at $q=0$ is ever needed, the continuous form is

$$
\chi(q=0,\omega) = \chi_{\rm plain}(\omega)
+ \left[\chi_{\rm static} - \chi_{\rm plain}(0)\right]\frac{i\delta}{i\delta - \omega} ,
$$

which gives the static part the same line shape as the degenerate pairs of the bare response.
It is not built.

Leaving the direction $g$ out of the inverse gives the same numbers, but it is only right when
the phase symmetry is broken by the loop alone. With a pairing in $h_0$ the phase response is
finite, and the converged Hamiltonian does not say which case it is.

## The public behaviour

One test, `channelchi.is_superconducting`, decides what is special to a superconductor: the
static rule, the $U$ and the k-mesh of the loop, and the refusals. A Nambu Hamiltonian is a
superconductor when its largest anomalous entry is above $10^{-4}$ of its largest hopping, the
largest normal entry between two different sites. The threshold has to sit above the pairing
that a loop leaves in a normal state: the attractive chain with $U=-2$ at $T=0.8$, above the
critical temperature, keeps a pairing of $2\times10^{-6}$ at the default tolerance $10^{-5}$
of the loop. The Hamiltonian does not record the tolerance of its loop, so the threshold is
relative to the energy scale of the Hamiltonian. The first build had an absolute $10^{-10}$,
and `get_magnon_bands` then raised on that normal state. The second had the largest entry as
its scale, onsite energies included, and a vacancy written as an onsite energy of $10^4$ on
one site of a $2\times2$ square supercell ($U=-3$, pairing 0.83) switched the superconductor
off. With the hopping as the scale that state is a superconductor, a gap of $2\times10^{-4}$
set by hand is one and a gap of $5\times10^{-5}$ is not.

- `h.get_spinchi_full()` on a Nambu Hamiltonian with a recorded onsite interaction returns the
  spin block of the six-channel response, at the temperature and the occupations of the loop.
  `get_iets_ldos` and `get_qdos_iets` inherit it.
- `h.get_densitychi_RPA()` on a superconductor returns the charge block. `U=None`, the new
  default, takes the recorded interaction. A $U$ that differs from the recorded one is
  refused: on the chain converged with $U=-2$ the response of $U=-1.5$ at $q=0$,
  $\omega=0.3$ is 0.83 where the answer is zero. Without a recorded interaction (a gap set by
  hand) the $U$ of the call is used; the pairing is then an external pair field and the
  response does not conserve the charge. On a normal Hamiltonian `U=None` is zero, as before.
- For a superconductor both take the k-mesh of the loop, `h.nk`, when `nk` is not given. The
  zero mode and the conservation hold on that mesh only. On the chain converged with the
  defaults of the loop (nk=8), $|\chi_{nn}(q=0)|$ on the default nk=60 of the response is 0.46
  at $\omega=0.02$ and 0.80 at $\omega=0.3$, and $1.6\times10^{-4}$ and $1.7\times10^{-5}$
  on the mesh of the loop ($\delta=0.1$). A supercell of a converged Hamiltonian gets the
  mesh of the loop divided by its repetitions (`htk.supercell.supercell_nk`), and no mesh
  when a repetition does not divide it or the cell is tilted: the doubled cell of a chain
  converged at nk=8 gave 0.32 at $\omega=0.02$ on the stale nk=8, and gives $1.5\times10^{-7}$
  on nk=4. The sum over the mesh has to be the same too. The grid response of a loop of
  `integration="triangle"` or `"kpm"` is not conserved: at nk=12, at $\omega=0.02$ and 0.3, it
  is $2.4\times10^{-4}$ and $1.6\times10^{-5}$ after a loop of `"ed"`, 0.92 and
  $5.6\times10^{-2}$ after `"triangle"`, and 0.43 and $3.8\times10^{-3}$ after `"kpm"` with a
  tolerance of $10^{-6}$. This is stated and not repaired.
- A Nambu Hamiltonian without a condensate is a normal state and gives the response of the
  same Hamiltonian without the Nambu spinor, see "The normal state in four channels": `U=None`
  is the recorded interaction, the temperature is the one of the loop, `nk` is the default, an
  interaction between sites of the call enters the charge with its Hartree term, and the pole
  finders run on the kernel of the six channels. This replaced, on the same day, the first
  build, where such a state had `U=None` as no interaction and the temperature $\delta$ for
  the charge, so that the default charge response jumped at the critical temperature.
- The response is the one at a fixed chemical potential, the limit $q\to0$ of the response at
  finite $q$. A loop at a fixed filling gives at $q=0$
  $\chi_{ab} - \chi_{an}\chi_{nb}/\chi_{nn}$, measured to $3\times10^{-9}$. The entry points do
  not apply this formula; the docstrings and the guide state it.
- Refused with `NotImplementedError`, for a superconductor only: `get_magnon_bands`,
  `get_plasmon_bands` and `get_rpa_kernel_poles` (see below), the charge response with `V1`,
  `V2`, `V3` or `Vr`, a recorded interaction between sites, and a recorded exchange channel
  with an onsite part (a `Jr` that does not vanish at zero distance). The dressed response
  also refuses `chitk.rpa.mode_rpa="sequential"`, which does not take projected operators.

## The vertex of a constrained loop

The item of the audit asked for the vertex of what the loop kept. This was not followed for a
constrained loop. The vertex is always the one of the full decoupling of the recorded
interaction, also after `constraints=` or `compute_anomalous=False`. The reasons are two. The
converged Hamiltonian records `h.V`, `h.Vchannels` and `h.temperature`, and nothing about the
constraints. And the spin response had this rule already: the RPA of a paramagnet held by
`no_magnetism` is dressed with the full spin vertex, which is how one finds the Stoner
instability. In the same way a normal state held by `no_SC` gets the pairing vertex, and the
zero of its pairing kernel is the Thouless criterion. The response is the one of the full
functional at that state. It differs from the derivative of the loop in one case: a gap set by
hand in $h_0$ with a loop that keeps no anomalous term. Recording the constraints would need a
new attribute written by four engines, and it would turn the spin RPA of a constrained
paramagnet into the bare response.

## Left unbuilt

- The pole finders on a superconductor. On a Nambu Hamiltonian there is one kernel of $6N$
  channels, and its zeros are every collective mode: the phase mode, the modes at the
  pair-breaking edge and the spin modes. `get_plasmon_bands` and `get_magnon_bands` would
  return the same list, so they refuse a superconductor for now. A Schur complement of the
  kernel on the charge block or on the spin block does not work: the phase mode has a zero and
  a pole of the reduced kernel next to each other, and it was lost at $q=0$. The design that
  works is a selection by the weight of the null vector of $1 - \chi_0V$ on the channels,
  with each mode returned by the routine whose channels hold more than half of it. In the
  cases measured the weight was 1.00 on the pairing for the phase mode and 1.00 on the spin for
  the Larmor mode. The review of the plan found that the weight has to be taken with operators
  of the same norm, $\sigma$ and not $\sigma/2$ (or with $g^TVg$), and that it must be tested
  on one mode where the spin and the pairing hybridize (Rashba coupling with a Zeeman field)
  before it is built.
- An interaction between sites on a Nambu Hamiltonian. The loop decouples a bond in the Fock
  and in the pairing channel, which needs the pair basis in the Nambu space
  (`magnons_tdhf.md`).
- An onsite part of the exchange channels. The loop decouples it in rotated spin frames.
- Half filling. The attractive Hubbard model has there a second zero mode at the zone boundary,
  the degeneracy of the superfluid with the charge order. The dressed $nn$ at $q=1/2$ is
  limited by the residual of the loop alone, $2\times10^{11}$ at a tolerance of $10^{-11}$
  and $2\times10^{12}$ at $10^{-12}$, and the local response averages over it. It is stated
  in the docstring and not refused.
- The pole finders of the normal state are built, see "The normal state in four channels".
  What they do not settle for the superconductor is the mode where the spin and the pairing
  hybridize.

## The cost

The bare response has $6N$ operators where the spin response had $3N$ and the charge response
$N$. For a large cell the cost and the memory go as the number of matrix elements, 4 and 36
times more. One measured pair, on a shared laptop, so the numbers move with the load: 3.9 and
12.4 times at 8 sites, nk=40, 50 frequencies. This is above the factor 3 of the rule for
accurate defaults. No
keyword gives the cheaper vertex back, because it is not a cheaper version of the same number:
at $q=0$ and $\omega=0.3$ it gives 0.66 where the answer is zero. The docstrings state
the cost.

## The normal state in four channels

Built on 13 December 2026, after the six channels, as the repair of the finding that
`bug_audit_12.md` had left open: on a Hamiltonian without Nambu spinor the dressed $zz$ had the
vertex of the spin alone and the dressed $nn$ the vertex of the charge alone. The mean field of
$U n_\uparrow n_\downarrow$ is the same as in the first sections without the pairing, with
the energy $U\,[n^2/4-\mathbf S^2]$ on one site and the vertex
$V=\mathrm{diag}(U/2,-2U,-2U,-2U)$ in the order $(n,S_x,S_y,S_z)$. The bare response mixes
$S_z$ with $n$ in any magnetized state away from particle-hole symmetry, so only the four
channels together give the derivative of the loop.

### One builder

`channelchi.py` has one set of functions for both cases, and the list of channels follows the
Hamiltonian: `channel_names(h)` is $(n,S_x,S_y,S_z)$ without Nambu and adds $(P_x,P_y)$ with
it. `channel_vertex(h,v)` reads the vertex from the decoupling of the loop,
`scftk.densitydensity.get_mf_normal` without Nambu and `scftk.superscf.get_mf_bdg` with it. For
$U=4$ the plain loop gives $\mathrm{diag}(2,-8,-8,-8)$ with no entry between channels.
`dressed_response` and `kernel_poles` take any of the two.

### Which states take the channels

`channelchi.takes_channels(h)` is the one test. A spinful Hamiltonian takes the channels,
except three cases that keep their own route:

- A recorded interaction between sites goes to the pair basis, as before.
- The bond-only spinon saddle (`h.site_spin_vertex`) keeps its vertex $J(q)$ in the spin alone.
- A Hamiltonian without Nambu spinor that is the same for the two spins and does not mix them
  keeps the vertex of the spin alone and the vertex of the charge alone. There $\chi_0$ has
  no entry between the charge and the spin, exactly, so the numbers are the same, and the
  charge response does not pay 16 times for them. Measured on a paramagnetic chain ($U=1$,
  onsite 0.4, $T=0.1$, $q=0.2$): the old route and the four channels agree to
  $1.9\times10^{-16}$ in the spin and $2.2\times10^{-16}$ in the charge.

One more case keeps the vertex of the spin alone: a normal state whose loop recorded an onsite
part of the exchange channels (a `Jr` that does not vanish at zero distance), which this
vertex does not have. A superconductor is refused there, as before.

The test of the third case is strict, a difference of $10^{-10}$ between the two spins. A
paramagnet from a loop at the default tolerance with a random initial guess keeps a moment of
$10^{-7}$, so it is not the same for the two spins and takes the four channels. Its numbers
are the same (the two trees agree to $2\times10^{-14}$ on such a chain), and its charge
response pays the cost of the four channels. A looser test was not taken: it would be a
threshold on the state, and the strict one never gives a wrong number.

### The entry points

- `get_spinchi_full`, and through it the local response, `get_iets_ldos` and
  `get_qdos_iets`: the spin block of the four channels, with the recorded interaction.
- `get_spinchi_ladder`: not touched. For a collinear state the transverse block does not
  couple to the charge, and $S^+S^-$ of the ladder equals
  $\chi_{xx}+\chi_{yy}-i(\chi_{xy}-\chi_{yx})$ of the four channels to $10^{-16}$.
- `get_densitychi_RPA` and `get_plasmon_bands`: one function, `densitychi._onsite_route`,
  decides the onsite interaction. `U=None` is the recorded onsite interaction, and zero
  without one. A `U` that differs from the recorded one raises `ValueError`, on a normal state
  as on a superconductor. Without a record the `U` of the call is used, in four channels if
  the Hamiltonian is not the same for the two spins. `V1`, `V2`, `V3` and `Vr` of the call
  enter the entry of the charge with the charge, their Hartree term, as the vertex of the
  charge alone had them; the pair of a site with itself of `Vr` joins the onsite interaction
  before the route is chosen (a `Vr` with 1.3 on the site and 0.4 on the first neighbors gives
  the response of `U=1.3, V1=0.4` exactly, on both routes).
  A recorded interaction between sites, the spinon saddle and a spinless Hamiltonian are not
  read, and keep the `U` of the call with the vertex of the charge alone.
- `get_magnon_bands` and `get_plasmon_bands`: the zeros of the kernel of all the channels,
  see below. `get_rpa_kernel_poles` is not changed: its kernel is the one of the `V` and of the
  operators of the caller, and nothing is read from a loop.
- `chitk.rpa.mode_rpa="sequential"` is served for the four channels, since the four operators
  exist as operators of the whole cell; it agrees with the vectorized mode to
  $3\times10^{-15}$. A Nambu Hamiltonian still takes the vectorized mode only.

### The temperature and the k-mesh

The temperature and the occupations of the loop are inherited whenever the recorded
interaction dresses the response, for the spin as before and now for the charge too, also
when the `U` of the call equals the recorded one. The reason is that the response is the
derivative of the loop only with the occupations of the loop. With a `U` of the call on a
Hamiltonian that recorded none the temperature stays $\delta$.

The k-mesh of a normal state is not inherited: it stays the default of the response, as the
spin response of a normal state always had it. A superconductor loses the conservation of
the charge on another mesh. A normal state loses nothing of that kind, the response is the
one of the same mean field summed on a finer mesh, which is what one wants for a spectrum.
The equality with the finite difference of the loop holds when the call passes the `nk` of
the loop.

### The zeros of the kernel

`channelchi.kernel_poles` scans the zeros of $1-V\chi_0$ of all the channels, and each zero
is returned by one scan only, the one whose block holds most of its mode. The mode is
$\chi_0\phi$, with $\phi$ the null vector of the kernel, and the weight of a block is its
squared modulus with operators of the same norm, $\sigma$ and not $\sigma/2$. This is the
rule that the section "Left unbuilt" records for the superconductor. For a collinear state
the longitudinal kernel is $1-U^2\chi_\uparrow\chi_\downarrow$ and the mode has
$\delta n_\uparrow/\delta n_\downarrow=U\chi_\uparrow$, so the mode is a magnon when the
two species move out of phase and a plasmon when they move in phase. A mode of one species
alone is half and half, and a tie goes to the spin.

Measured weights on the spin:

- Canted two-site chain ($U=3$, onsite $-U/2+1.2$, field 0.3 along $x$, $T=0.05$, nk=40): the
  longitudinal zeros at $q=0.1$ move from 0.2608, 0.5171, 0.8091, 1.1169 to 0.3016, 0.5819,
  0.8668, 1.1575, with 0.90 to 0.998 of the mode on the spin. `get_magnon_bands` returns them
  and `get_plasmon_bands` returns one zero, at 0.6887.
- Ferromagnetic chain ($U=4$, onsite 1.0, $q=0.3$): the transverse zeros have 1.000, and the
  longitudinal ones alternate, 0.62 to 0.68 and 0.30 to 0.39. So about half of them move to
  `get_plasmon_bands`. The longitudinal zeros of the kernel of the spin alone started at 0.18;
  those of the four channels start at 1.90, where the continua of the two species overlap.
- Paramagnet, forced through the four channels: 1.000 or 0.000.

A rule with a small threshold, a zero in every scan whose block has any weight, was
considered and not taken. Its threshold would sit next to the residual of a loop: a
half-filled Néel state has a coupling of $10^{-5}$ between $n$ and $\mathbf S$, and the
charge continuum would enter the magnon list at an arbitrary small doping.

The kernel is first split into the groups of channels that it does not couple
(`_decoupled_groups`, entries of $V\chi_0$ below $10^{-10}$ of the largest), and the
branches of the eigenvalues are followed inside each group. The reason was measured: with
all the branches of the ferromagnetic chain followed together, a grid of spacing $5\delta$
gave one more crossing, at 2.0626 with $|\gamma|=2\times10^{-2}$, where a transverse and a
longitudinal branch pass zero next to each other; grids of $2.5\delta$ and finer did not.
With the groups the transverse zeros are those of the old scan (20 of 20 with difference 0.0
on the grid of spacing $5\delta$), and the normal Nambu state and the plain one return the
same list (33 and 33 zeros at $q=0.1$, 28 and 28 at $q=0.3$, the sharp ones equal to
$10^{-13}$). A canted state or a Rashba coupling leaves one group.

### What was measured

Ferromagnetic chain, $U=4$, onsite 1.0, $T=0.1$, nk=100, `mf="ferro"`, fixed chemical
potential, loop tolerance $10^{-12}$, the calls with their defaults for $U$ and $T$:

| quantity | derivative of the loop | four channels | before |
|---|---|---|---|
| $zz$ | -0.076807977 | -0.076807971 | -0.100013688 |
| $nn$ | -0.189552349 | -0.189552349 | -0.153854252 |

- Against `pairchi.pair_chi_rpa` on the canted two-site chain at $(q,\omega)$ = (0.13, 0),
  (0.13, 0.25), (0.31, 0.6): the spin block agrees to $5.6\times10^{-16}$,
  $1.9\times10^{-15}$ and $4.2\times10^{-16}$, and the charge, with the identity as the
  operator of the pair route, to $1.7\times10^{-16}$, $3.0\times10^{-16}$ and
  $1.4\times10^{-16}$.
- Half filling, old tree against new tree, the same calls. Néel chain ($U=3$, nk=40):
  `get_spinchi_full` $3.9\times10^{-16}$ of 4.88, `get_spinchi_ladder` 0.0, the local response
  $4\times10^{-17}$, `get_iets_ldos` 0.0, `get_densitychi_RPA` with $U=3$ and with $V_1=0.4$
  0.0, the magnon list $4.4\times10^{-16}$. Néel honeycomb ($U=3$, nk=10):
  $2.8\times10^{-17}$ and $4.4\times10^{-16}$.
- Doped ferromagnetic two-site chain ($U=2$, filling 0.3, nk=20, $q=0.2$): every block of
  `get_spinchi_full` but $zz$ is unchanged to $5\times10^{-17}$, and the ladder to 0.0. $zz$
  on one site at $\omega=0$ goes from -0.18106 to -0.17998, and $nn$ with $U=2$ from -0.29577
  to -0.29753.
- A paramagnet with a Rashba coupling (chain, $U=1$, Rashba 0.4) takes the four channels,
  since the Rashba coupling mixes the charge with the spin at finite $q$. At $q=0.2$ the spin
  block moves by $6.9\times10^{-6}$ of 0.41 and the charge by $1.7\times10^{-5}$ of 0.40. At
  $q=0$ the two trees agree to $7\times10^{-12}$, which is the difference of two loops started
  from different random guesses.
- Loops at the default tolerance, old tree against new tree: the magnon list of the Néel
  chain agrees to $4\times10^{-16}$ and its `get_spinchi_full` to $8\times10^{-16}$.
- The normal Nambu state against the plain one, ferromagnetic chain at $q=0.2$ on the mesh:
  $10^{-12}$ in the spin block and $6\times10^{-15}$ in the charge.
- The jump at the critical temperature of the default `get_densitychi_RPA` is gone. Attractive
  chain ($U=-2$, onsite 0.4, $q=0$, $\omega=0$): -0.59356 at $T=0.1$ and -0.65005 at $T=0.4$,
  where the default gave -0.39396, the bare response, before.

### What moves for a caller

- `get_densitychi_RPA()` and `get_plasmon_bands()` without `U` on a state with a recorded
  Hubbard $U$ are now dressed, at the temperature of the loop. Paramagnetic chain ($U=1$,
  onsite 0.4, $T=0.1$, $q=0.2$, $\omega=0$, $\delta=0.02$): -0.40620, bare, before and
  -0.34281 now. With $U=1$ given and no `T` it was -0.33763, at $T=\delta$, and is -0.34281.
- A `U` that differs from the recorded one raises on a normal state too.
- A field set by hand with a `U` of the call (chain, exchange 0.5, $U=1$) is dressed in four
  channels: -0.33075 before and -0.33115 now.
- No notebook, figure or guide snippet makes one of these calls on a state that changes: the
  charge calls of the notebooks are on Hamiltonians without a mean field or on the
  superconductor, and their spin calls on half-filled bipartite states or with
  `method="tdhf"` and `"pair"`.
- Two examples are on states without particle-hole symmetry, and their maps move. They quote
  no number. `examples/2d/rpa_triangular` (the triangular lattice at $U=20$, a non-collinear
  state): the map of `get_qdos_iets` moves by $10^{-3}$ of its maximum, and two magnon zeros
  at $q=(0.1,0.05)$ from 0.059656 and 0.059700 to 0.059709 and 0.059753. In a non-collinear
  state the magnons mix with the charge, so the four channels are what makes `"rpa"` agree
  with `"tdhf"` there. `examples/2d/rpa_honeycomb` (exchange field and Rashba coupling):
  $10^{-2}$ of 13.5. `examples/1d/topological_magnons` does not move ($10^{-12}$).

### The tests

- New: `test_normal_magnet_responses_are_the_mean_field_derivatives`, 1.2 s. The default $zz$
  and $nn$ of the ferromagnetic chain at nk=40 against the finite difference of the loop, the
  same two against the pair basis at $q=0.2$, $\omega=0.3$, and the normal Nambu state
  against the plain one. On an archive copy of a62f7db6 it fails at the first of them: the
  default $nn$ was the bare response at $T=\delta$, 0.0 for -0.187, and the $zz$ of the old
  tree on this state is -0.09828 for -0.07604. The $zz$ is asserted first.
- Corrected: `test_dressed_spinchi_full_on_a_partly_filled_level` of
  `tests/chi/test_spinchi_rotation.py` asserted the summed trace 107.32056 of a six-site
  island with a doublet at the Fermi level filled to 0.8, at $T=10^{-7}$. That was the number
  of the vertex of the spin alone, which cancelled the Curie term $f(1-f)/T$ of the level
  through an interaction of the level with itself that the mean field does not have. The four
  channels give 190636 (the bare response is 381062), and so does the pair basis, to
  $8\times10^{-7}$ to $1.1\times10^{-5}$ for seeds 0 to 3. The test now asserts the
  agreement with the pair basis and the invariance under the rotations and the shifts to
  $10^{-4}$, where it had a bound of $10\,\epsilon/T$: the bare bubble moves by $10^{-15}$
  there, and the inverse of a kernel with entries of $10^6$ leaves $5\times10^{-7}$ to
  $2.2\times10^{-6}$. That rounding is the same with and without the occupations of the loop,
  so the dressed response no longer tests them. The test got a bound on the bare bubble for
  that, $10^{-10}$ of its sum: it moves by $1.4\times10^{-15}$ with the occupations of the
  loop and by $10^{-7}$ to $5\times10^{-7}$ with occupations recomputed from the energies.
- Moved inside its bound: the island of the same file with four electrons, a magnetized
  insulator away from half filling, whose summed trace goes from 37.820 to 37.464. The pair
  basis gives 37.463622 too, and the whole matrix agrees to $1.6\times10^{-13}$.
- Moved with no assertion on it: `tests/chi/test_chi_gpu.py` calls
  `get_densitychi_RPA(V1=0.5)` on a doped ferromagnet converged with $U=2$, to count the
  calls of the kernel. The response was the one of $V_1$ alone at $T=\delta$, and is now
  dressed with the recorded $U$ too, at the temperature of the loop (-0.506 and -0.356 at
  the first frequency). `tests/ultracell/test_ultracell_meanfield.py` gives the $U$ of its
  loop on a paramagnetic insulator and does not move.
- The other 39 test files that reach the changed functions pass with no change.

### The cost

The bare response has $4N$ operators where the spin had $3N$ and the charge $N$, so 16/9 and
16 times the matrix elements for a large cell. Measured on a shared laptop, magnetized chain,
50 frequencies: 1.57 and 4.2 at 8 sites and nk=40, 1.86 and 12.1 at 24 sites and nk=10.
Through the public calls at 8 sites: 1.72 for `get_spinchi_full` and 6.3 for
`get_densitychi_RPA`. The spin is inside the factor 3 of the rule for accurate defaults. The
charge of a magnetized state is above it, and no keyword gives the vertex of the charge alone
back, for the reason of the six channels: it is another number. A state that is the same for
the two spins pays nothing.

### Not built

- `chitk.responsewinding.spin_kernel` (with `channel="full"`) and
  `chitk.kernelchern.spin_rpa_kernel` still take the vertex of the spin alone,
  `spinchi._full_spin_U`. Their transverse channel is exact for a collinear state. The
  longitudinal part of `channel="full"` has the old zeros in a magnetized state away from
  half filling.
- The vertex of a normal state with an onsite part of the exchange channels.
- `get_spinchi_ladder` on a non-collinear state keeps the vertex of the spin alone. There
  the transverse response mixes with the charge, and the spin block of `get_spinchi_full` is
  the right one.
- The default `nk` of `get_densitychi_RPA` on a Nambu Hamiltonian still changes at the
  critical temperature, the mesh of the loop below and 60 above. The response itself is
  continuous when the call gives `nk`.
- A level at the Fermi energy filled in part gives the dressed response its Curie term (see
  the corrected test), so `get_iets_ldos` of such an island has it at zero energy.
- A static point at $q=0$ of a loop at fixed filling is not the response of these calls, as
  for the superconductor: the formula $\chi_{ab}-\chi_{an}\chi_{nb}/\chi_{nn}$ is in the
  docstrings and the guide and is not applied.
