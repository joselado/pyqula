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
  tolerance of $10^{-6}$ ($\delta=10^{-3}$). This was stated and not repaired on 13 December.
  Since 14 December such a state is refused, see "The sum over the mesh of the loop" at the
  end.
- A Nambu Hamiltonian without a condensate is a normal state and gives the response of the
  same Hamiltonian without the Nambu spinor, see "The normal state in four channels": `U=None`
  is the recorded interaction, the temperature is the one of the loop, `nk` is the default, an
  interaction between sites of the call enters the charge with its Hartree term, and the pole
  finders run on the kernel of the six channels. This replaced, on the same day, the first
  build, where such a state had `U=None` as no interaction and the temperature $\delta$ for
  the charge, so that the default charge response jumped at the critical temperature.
- The response is the one of the ensemble of the loop, since the build of "The loop that
  held its filling" at the end of this record. A loop at `fermi=` gives the response at a
  fixed chemical potential, the limit $q\to0$ of the response at finite $q$. A loop at a
  fixed filling gives at $q=0$ $\chi_{ab} - \chi_{an}\chi_{nb}/\chi_{nn}$, measured to
  $3\times10^{-9}$, and a superconductor takes it at its static point.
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
- `get_spinchi_ladder`: not touched for a state that conserves $S_z$. Since 25 December 2026 it is the
  contraction of `get_spinchi_full` when $S_z$ is not conserved (`bug_audit_18.md`). For a collinear state the transverse block does not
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
  The spinon saddle is not read, and keeps the `U` of the call with the vertex of the charge
  alone. Since 27 December 2026 a recorded interaction between sites, spinful or spinless, is
  read: the response is the one of the pair basis with the identity on every site
  (`densitychi._loop_interaction`), with the Fock term, and a different interaction in the call
  raises. A Nambu Hamiltonian with one raises `NotImplementedError`, as for the spin; for a
  state without pairing `h.remove_nambu()` gives the normal state, which is read.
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
considered and not taken. Its threshold would sit next to a number that follows the k-mesh.
On a half-filled Néel chain the entry of $V\chi_0$ between $n$ and $S_z$ is $10^{-14}$ of the
largest one for a $q$ on the k-mesh, and for a $q$ off the mesh the k-sum breaks particle-hole
symmetry: at $q=1/3$ it is 0.29 at nk=20 and $10^{-6}$ at nk=200. So the charge continuum
would enter the magnon list or not with the mesh, and at an arbitrary small doping.

The kernel is first split into the groups of channels that it does not couple
(`_decoupled_groups`, entries of $V\chi_0$ below $10^{-10}$ of the largest), and the
branches of the eigenvalues are followed inside each group. The reason was measured on the
ferromagnetic chain at nk=100, $q=0.3$, with 401 frequencies from 0 to 4 and
$\delta=2\times10^{-3}$, a grid of spacing $5\delta$: with all the branches followed
together the list had one more crossing, at 2.0626 with $|\gamma|=2\times10^{-2}$, where a
transverse and a longitudinal branch pass zero next to each other; with 801 and 1601
frequencies it did not. The second read did not see it at nk=40, where the list is the same
with and without the split.
With the groups the transverse zeros are those of the old scan (20 of 20 with difference 0.0
on the grid of spacing $5\delta$), and the normal Nambu state and the plain one return the
same list (33 and 33 zeros at $q=0.1$, 28 and 28 at $q=0.3$, the sharp ones equal to
$10^{-13}$). A canted state or a Rashba coupling leaves one group.

The split helps only a magnet along a lab axis. The ferromagnet along $z$ splits into
$(n,S_z)$ and $(S_x,S_y)$, and the same state after a global spin rotation is one group,
as is the state of a loop that started from a random guess. The dressed responses do not
depend on the axis ($2\times10^{-14}$). The lists of zeros do on a coarse grid: over nk = 40,
60, 80, 100, $q$ = 0.1 to 0.4 and grids of spacing $5\delta$ and $2.5\delta$, 9 of 32 cases
give a different list for the rotated state, 8 of them at $5\delta$ (at nk=60, $q=0.2$: a
zero at 0.9683 with $|\gamma|=6\times10^{-2}$ along $z$ and at 0.9580 with 0.4 rotated). This
is the following of the branches of `chitk.rpa`, which the scan of the spin kernel had for
every state. A split that does not depend on the axis would first rotate the spin to the
axis of the state; it is not built.

In a metal the longitudinal zeros are the particle-hole pairs of the k-mesh, dressed, and
not collective modes. Their number follows the mesh and the broadening: on the ferromagnetic
chain at $q=0.1$ there are 0 at $\delta=5\times10^{-3}$, 10 at $\delta=10^{-3}$ (nk=40) and
0 at nk=80, and at $q=0.3$ 7, 12 and 3, with $|\gamma|$ from 0.04 to 0.9. The sharp
longitudinal zeros of the old spin kernel (0.42, 0.91, 1.39, 1.83 at $q=0.3$) are not peaks of
the dressed response and are gone. The docstrings and the guide say that $|\gamma|$ tells
these entries from a magnon.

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
- Half filling, old tree against new tree, the same calls, for a $q$ on the k-mesh (off the
  mesh see below). Néel chain ($U=3$, nk=40, $q=0.1$):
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
- Half filling for a $q$ off the k-mesh does move. The k-sum of the response then breaks
  particle-hole symmetry, and $\chi_0$ gets an entry between $n$ and $S_z$. Néel chain,
  $U=3$, $q=1/3$ at nk=20: that entry is up to 0.29, the spin block moves by 0.11 and $nn$ by
  0.75 of 1.41 against the vertices of one block. At nk=60, $q=0.13$: $3\times10^{-3}$ and
  $7\times10^{-3}$. At nk=200, $q=1/3$: $10^{-6}$ and $10^{-5}$. The new numbers equal
  `pair_chi_rpa` there ($10^{-14}$ in the spin, $10^{-15}$ in the charge), so this is the
  quadrature of the bare response, which the four channels follow and the vertex of one block
  did not. The sharp magnons do not move.
- The second read, with its own projectors and vertex against the finite difference of the
  loop: a doped ferromagnetic chain with a Rashba coupling and a field in a generic direction,
  $1.1\times10^{-7}$ of 0.745 over the 16 blocks; a two-site cell with a different $U$ on each
  site and canted moments, $3\times10^{-7}$ of 1.17 over the 64 entries; a square lattice at
  $U=8$, $3.6\times10^{-8}$; and the response at $q=1/2$ against the staggered derivative of
  the doubled cell, $1.1\times10^{-9}$.
- The normal Nambu state against the plain one, ferromagnetic chain at $q=0.2$ on the mesh:
  $10^{-12}$ in the spin block and $6\times10^{-15}$ in the charge.
- The jump at the critical temperature of the default `get_densitychi_RPA` is gone. Attractive
  chain ($U=-2$, onsite 0.4, $q=0$, $\omega=0$): -0.59356 at $T=0.1$ and -0.65005 at $T=0.4$,
  where the default gave -0.39396, the bare response, before.

### What moves for a caller

- `get_densitychi_RPA()` and `get_plasmon_bands()` without `U` on a state with a recorded
  Hubbard $U$ are now dressed, at the temperature of the loop. Paramagnetic chain ($U=1$,
  onsite 0.4, $T=0.1$, $q=0.2$, $\omega=0$, $\delta=0.02$, loop at nk=40 and response at
  nk=40): -0.40620, bare, before and -0.34281 now. With $U=1$ given and no `T` it was
  -0.33763, at $T=\delta$, and is -0.34281. With the default nk=60 of the response the three
  numbers are -0.40395, -0.34288 and -0.33607.
- `get_plasmon_bands()` without `U` on the half-filled Néel chain returned no zero and
  returns 10, those of the kernel with the recorded $U$.
- With only `V1` in the call on a converged state the recorded $U$ is added: the response
  moves by 0.375 of 0.63 on the Néel chain and by 0.135 of 0.57 on a ferromagnet.
- A `U` that differs from the recorded one raises on a normal state too. The refusal is at
  $10^{-8}$ relative: $U=4+10^{-6}$ raises on a state converged with $U=4$, and $4+10^{-9}$
  passes. A `Vr` with a value at zero distance adds an onsite $U$ to the recorded one and is
  not refused.
- A state whose loop recorded $U$ and $V_1$ was not read at the time of this change: its
  default `get_densitychi_RPA()` stayed the bare response. Since 27 December 2026 it is the
  derivative of the loop, on the pair basis: -0.96314 before and -0.46907 now on a honeycomb
  charge order ($U=1.5$, $V_1=0.4$), where the loop gives -0.46907.
- A field set by hand with a `U` of the call is dressed in four channels: -0.33075 before
  and -0.33115 now on a chain with exchange 0.5 and $U=1$, and 0.165 of 0.52 on one with a
  Zeeman field of 0.3 and $U=2$.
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
  of the vertex of the spin alone. The four channels give 190636 (the bare response is
  381062), and so does the pair basis, to $8\times10^{-7}$ to $1.1\times10^{-5}$ for seeds 0
  to 3. This is the response at a fixed chemical potential, the convention of the package.
  There the number of electrons of the doublet fluctuates freely, and the interaction does not
  screen it: the dressed $dN/d\mu$ is 3199545 where the bare one is 3200000. So half of the
  Curie term $f(1-f)/T$ stays in the spin response. The second read confirmed the number as
  the derivative of the Hartree-Fock equations at fixed chemical potential with its own root
  finder, at $T=10^{-2}$ and $10^{-3}$, to $2.5\times10^{-7}$. The loop of the package cannot
  check it: the state is a saddle at fixed chemical potential (the smallest eigenvalue of the
  static kernel is -0.69 at $T=10^{-2}$ and -515 at $10^{-7}$), and a loop in a field does not
  come back to it.

  It is not the response of the state that the loop made. The loop of this island held the
  filling, and with the number of electrons held the response is
  $\chi_{ab}-\chi_{an}\chi_{nb}/\chi_{nn}$ of the four channels, at every frequency for a
  0D Hamiltonian. The projection removes the number fluctuation and the Curie term with it:
  the summed trace is 106.42, with no growth as $1/T$, and it equals the root-finder
  derivative at fixed $N$ to $2.5\times10^{-7}$. The old 107.32 was within 1 percent of that
  for the wrong reason: the vertex of the spin alone removed the Curie term through an
  interaction of the level with itself that the mean field does not have, and at the higher
  temperatures it is off from the derivative at fixed $N$ by 0.08 to 0.12 per entry. For a
  caller, `get_iets_ldos` of this island summed over the sites goes from 13.8 to 66679 at
  $\omega=0.01$, and from 7.4 to 13209 at 0.1. No example has a level filled in part. The
  test keeps the assertion as the test of the documented convention, fixed chemical
  potential and equal to the pair basis, and its docstring says all of this. It now asserts the
  agreement with the pair basis and the invariance under the rotations and the shifts to
  $10^{-4}$, where it had a bound of $10\,\epsilon/T$: the bare bubble moves by $10^{-15}$
  there, and the inverse of a kernel with entries of $10^6$ leaves $5\times10^{-7}$ to
  $2.2\times10^{-6}$. That rounding is the same with and without the occupations of the loop,
  so the dressed response no longer tests them. The test got a bound on the bare bubble for
  that, $10^{-10}$ of its sum: it moves by $1.4\times10^{-15}$ with the occupations of the
  loop and by $10^{-7}$ to $5\times10^{-7}$ with occupations recomputed from the energies.
  The dressed bound, $10^{-4}$ of 190636, is 19 against a regular part of about 107, so on
  this state only the bare bound tests the rotation; the island with four electrons keeps the
  dressed check. All of this paragraph is the state of the test before the build of "The loop
  that held its filling": the entry point now returns 106.42 for this island, and the test
  asserts that.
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
16 times the matrix elements for a large cell. Two sets of rough measurements, both on a
shared machine, magnetized chain, 50 frequencies. The build, on the bare response alone: 1.57
for the spin and 4.2 for the charge at 8 sites and nk=40, 1.86 and 12.1 at 24 sites and
nk=10; through the public calls at 8 sites, 1.72 and 6.3. The second read, through the public
calls against the vertex of one block by hand: 1.8 and 10.7 at 8 sites, 1.9 and 14.3 at 24
sites. So the spin costs 1.6 to 1.9 and the charge 4 to 14. The spin is inside the factor 3
of the rule for accurate defaults. The
charge of a magnetized state is above it, and no keyword gives the vertex of the charge alone
back, for the reason of the six channels: it is another number (off by a factor of 2 on the
square lattice at $U=8$ of the second read). A state that is the same for
the two spins pays nothing.

### Not built

- `chitk.responsewinding.spin_kernel` (with `channel="full"`) and
  `chitk.kernelchern.spin_rpa_kernel` still take the vertex of the spin alone,
  `spinchi._full_spin_U`. Their transverse channel is exact for a collinear state. The
  longitudinal part of `channel="full"` has the old zeros in a magnetized state away from
  half filling.
- A cheaper set of operators for a collinear state, the suggestion of the second read. The
  charge needs only $n$ and the spin along the axis, $2N$ operators, so 4 times the charge
  alone and not 16. The spin needs $(n,S_z)$ and $(S_x,S_y)$ apart, 8/9 of the cost of the old
  spin kernel. `chitk.localspinchi` has the test of a conserved $S_z$ and the axis already.
- The vertex of a normal state with an onsite part of the exchange channels.
- Built on 25 December 2026 (`bug_audit_18.md`): `get_spinchi_ladder` on a non-collinear state is $S^+S^-$ of
  `get_spinchi_full`. What follows is how it was before. It kept the vertex of the spin alone. There
  the transverse response mixes with the charge, and the spin block of `get_spinchi_full` is
  the right one: on a doped ferromagnet with a Rashba coupling the ladder gives -0.3195 at
  $\omega=0$ where $S^+S^-$ of `get_spinchi_full` is -0.3831. On a collinear ferromagnet the
  two agree to $9\times10^{-16}$. The temperature table of the guide says it. This ladder is
  also at a fixed chemical potential for a loop that held its filling, see "Not built" of
  "The loop that held its filling".
- The default `nk` of `get_densitychi_RPA` on a Nambu Hamiltonian still changes at the
  critical temperature, the mesh of the loop below and 60 above. The response itself is
  continuous when the call gives `nk`.
- The response of a loop that held the filling was not built here. It is built now, see
  "The loop that held its filling" below.

## The loop that held its filling

Built on 13 December 2026, after the four channels. The maintainer decided the question that
the section above had left open: for a loop that held the filling, the response projects out
the number fluctuation, $\chi_{ab}-\chi_{an}\chi_{nb}/\chi_{nn}$, inherited from the loop as
the temperature and the occupations are; a periodic $q\neq0$ does not change. The code is
`channelchi.fixed_number`, `holds_number` and `is_uniform`, and the test is
`test_loop_at_fixed_filling_holds_the_number` in `tests/chi/test_channel_response.py`.

### The derivation

Let $1$ be the vector that is one on the charge of every site and zero on the other channels,
the total number $N$ at $q=0$. A loop that holds $N$ answers a field with a shift $\delta\mu$
of its chemical potential, a field $-\delta\mu$ on $N$. So the change of the channels is
$\chi_0(\phi-\delta\mu\,1)$, with $\phi$ the field plus the mean field of the change, and
$\delta\mu$ is what keeps $1\cdot\delta O=0$:

$$
\chi_0^N = \chi_0 - \frac{(\chi_0 1)(1\chi_0)}{1\chi_0 1} , \qquad
\chi^N = \chi_0^N\,(1 - V\chi_0^N)^{-1} .
$$

This is one linear system with the dressing, so $\chi^N$ is identically
$\chi-(\chi1)(1\chi)/(1\chi1)$ of the dressed $\chi$, for any $V$. The bare form is the one
that is built, because it is stable: the bare bubble is exact to rounding, and what is
inverted afterwards has no large entry. The dressed form fails where the dressed matrix has
huge entries, as on the superconductor at $\omega=0$, where the block of the phase is of
order $10^{10}$.

At a finite frequency the bare bubble at $q=0$ is $\chi_0(\omega)=R(\omega)+g(\omega)C$, with
$R$ the pairs of different energy, $C$ the degenerate pairs with the weight $f'$, and
$g=i\delta/(i\delta-\omega)$ (`chiAB.lindhard_pair`). The term $gC$ is the relaxation of the
occupations to the equilibrium of the instantaneous field, at the rate $\delta$. This is
where the ensemble enters: at a fixed chemical potential the occupations relax to
$f(E-\mu)$, and with $N$ held to $f(E-\mu-\delta\mu(t))$. The total number has no matrix
element between two different states, so $R1=0$, also with a spin-orbit coupling. The same
algebra gives $R+g\,[C-(C1)(1C)/(1C1)]$, which is the formula above on $\chi_0(\omega)$, since
$\chi_01=gC1$. So the plain formula on the bare bubble holds at every frequency and is not
0/0: numerator and denominator are both proportional to $g$. It is the static response of
the loop at $\omega=0$, the correction to $\chi_0$ decays as $\delta/\omega$, and
$1\cdot\chi^N=0$ exactly. The dressed responses of the two ensembles approach each other in
the same way, unless a level sits at the Fermi energy at low temperature. There $C$ grows as
$1/T$, so $gC$ is still large at $\omega\gg\delta$ and the dressed difference stays (code
review of the build, measured again here). On the V1 island of
`tests/chi/test_pair_basis_reroute.py` ($T=10^{-7}$, $\delta=0.05$) it is 0.878, 0.856, 0.792,
0.688, 0.554 of 0.903 at $\omega$ = 0, 0.25, 0.5, 0.75, 1. On the island with 3.6 electrons
($\delta=0.01$) the trace of $\mathrm{Im}\,\chi$ is 5.9, 2.4, 0.30, 0.20 with the number held
and 31378, 11037, 6650, 3331 at a fixed chemical potential, at $\omega$ = 0.04, 0.12, 0.2, 0.4.
On the doped ferromagnetic chain at $T=0.1$ ($\delta=0.01$) the difference of $zz$ does decay:
0.037, 0.020, 0.0025, 0.0008, 0.0003 at $\omega$ = 0, 0.01, 0.1, 0.3, 1.
This is the response of the relaxation model of the package with the number conserved, the
construction of Mermin for every channel. It is not the response of a closed system with
unitary dynamics: at $q=0$ of a collinear magnet $zz$ is $g(\omega)$ times a constant in both
ensembles, where unitary dynamics gives zero at any finite frequency.

Not taken: projecting only the point $\omega=0$ of a normal state. The Curie term of a level
at the Fermi energy is a Lorentzian of width $\delta$, and the IETS of the island below at
$\omega=0.01$ would stay at 66679.

### Where it applies

- At the uniform point: a 0D Hamiltonian, or $q$ zero modulo a reciprocal lattice vector in
  the periodic directions (`is_uniform`). Only the periodic directions count: on a chain
  $q=[0,0.3,0]$ is $q=0$. The static rule of the superconductor had the same test on all three
  components and missed that case; both use the one helper now.
- The limit $q\to0$ of the response at $q\neq0$ is the fixed-$\mu$ value, since a modulated
  field moves charge between regions. So $q=0$ is an isolated point of a q-path for a metal
  and for a magnet away from particle-hole symmetry, as the static point of the
  superconductor is. This follows from the decision, and it is the number of the loop.
- The local response dresses each $q$ of the mesh on its own, so its $q=0$ member takes the
  projection, and for 0D that is the only member.
- A normal state takes the projection at every frequency. A superconductor takes it at its
  static point only, after the static rule. At a finite frequency its six channels conserve
  the charge already, and the bare BdG bubble is not conserving, so its $1\chi_01$ is no
  measure of a number fluctuation: on the attractive chain it dips to $3\times10^{-4}$ at
  $\omega=1.4865$, and a projection there would divide a pair field by a charge response of
  order $\delta$.
- Nothing is projected when $|1\chi_01|$ is below $10^{-12}$ of the largest entry of
  $\chi_0$. For a normal state $1C1$ is minus the sum of $|f'|$ and bounds every entry of $C$,
  so what is skipped is below that fraction too. An insulator at low temperature is such a
  state, and it does not change.

### The record of the loop

`h.holds_filling`: True for a loop that searched its chemical potential for one filling,
False for a loop at `fermi=`, None for a Hamiltonian from no loop. Neither of the older
records could carry this: `h.filling` is not written by the Nambu loop nor by a loop at
$T=0$, and `h.fermi` is not created at the start and a copy carries a stale one. Every engine
copies its input, so every engine writes the record, None included: None next to
`h1.filling = h1.filling_nk = None` in the seven engines (`densitydensity`, `spinspin`,
`densitydensity_kpm`, `densitydensity_jax`, `vjinteraction_jax`, `kondolattice`,
`andersonlattice`), and True or False where the chemical potential is known, outside the
condition on Nambu and on $T>0$ that `h.filling` has. A filling per site (the spinon loop)
writes None.

Measured: a loop at a filling gives True with `integration="ed"`, `"triangle"` and `"kpm"`,
at $T=0$, with Nambu, with $V_1$, spinless, and through `meanfield.Vinteraction`; a loop at
`fermi=` gives False in each; a second loop at `fermi=` started from a converged Hamiltonian
gives False; a filling per site gives None; the jax engines (`use_jax=True`) give True and
False. `copy`, `get_supercell`, and `get_multicell().get_dense()` keep it. `get_ultracell`
does not carry it (second read), and the mean field of an ultracell returns an ultracell
object, which is no Hamiltonian and has no record; it is read with a default of None.

### The entry points

- `channelchi._dressed_q`, behind `get_spinchi_full`, `get_densitychi_RPA`, the local
  response, `get_iets_ldos` and `get_qdos_iets`, with and without Nambu: the bare bubble, the
  static rule of a superconductor on it, the projection, the dressing. Without the middle two
  the numbers are those of before, bit for bit.
- `densitychi._charge_alone`, the route of the charge alone (a state that is the same for
  the two spins, a spinless one): the same steps. It projects whenever the loop held its
  filling, also when the interaction is the one of the call (`V1`, or a `U` on a state whose
  record is not read) and the temperature stays $\delta$: the ensemble is a property of the
  state, the interaction is not.
- `pairchi.pair_chi_rpa(fixed_number=True)`, set by `spinchi._pair_route_response` for a loop
  with $V_1$ or $J_1$ that held its filling: the pair bubble is projected before the ladder,
  with the total number as the vector that is one on the pairs of a spin orbital with itself.
  So a state with $U$ and a state with $U$ and $V_1$ from the same kind of loop are in the
  same ensemble. A direct call of `pair_chi_rpa` stays at a fixed chemical potential.
  `h.get_transverse_spinchi()` sets `fixed_number` from the loop too, unless the call gives
  it; on the periodic chain with $U$ and $V_1$ it equals `get_spinchi_full` exactly.
- Not changed, and said in the docstrings: `RPA=False`, which keeps no record of the loop;
  the pole finders, whose kernel at $q=0$ is the one at a fixed chemical potential (the
  projected kernel differs by a term proportional to $g(\omega)$: on a doped ferromagnetic
  two-site chain at $q=0$ both kernels have 13 zeros, the sharp ones identical; for a 0D
  state with a level at the Fermi energy at low temperature the kernel at a fixed chemical
  potential keeps the term in $1/T$ that the dressed response no longer has);
  `get_spinchi_ladder` on the site basis (no coupling to $N$ in a collinear state, and
  `get_spinchi_full` itself for a non-collinear one since 25 December 2026); the
  spinon saddle; a normal state with an onsite part of the exchange channels, which keeps the
  vertex of the spin alone and has no charge channel to project; `responsewinding`,
  `kernelchern`, the Kondo and the Anderson lattice.

### What was measured

Finite difference of the loop at fixed filling, converged again in a field of $\pm10^{-4}$,
against the public calls with their defaults:

- A 0D cluster: open chain of 4 sites, onsite ramp, Rashba coupling 0.3, small field in a
  generic direction, $U=2$, filling 0.3 (2.4 electrons, a level at the Fermi energy filled in
  part), $T=0.1$. Fields on one site, a potential and the three Zeeman directions:
  `get_spinchi_full` to $1.4\times10^{-8}$ of 0.23 and `get_densitychi_RPA` to
  $1.2\times10^{-9}$ of 0.31. The same state from a loop at `fermi=h.fermi` is the same
  Hamiltonian to $10^{-12}$, and its spin response is off from that derivative by 0.084: it
  is the derivative of the loop at fixed chemical potential. At $\omega=0.01$, $\delta=0.02$,
  the total charge response is $1.2\times10^{-16}$ at fixed filling and 0.92 from the loop at
  `fermi=`.
- The same cluster with $V_1=0.6$, through the pair route: $1.1\times10^{-8}$ of 0.19; the
  loop at `fermi=` is off by 0.135. And $q=0$ of a periodic two-site chain with the same $U$
  and $V_1$ at the filling 0.3, nk=20, through the public call: $8.6\times10^{-10}$ of 0.13;
  the loop at `fermi=` is off by $1.1\times10^{-3}$.
- $q=0$ of a chain: the ferromagnet with $U=4$, onsite 1.0, $T=0.1$, nk=40, at its filling
  0.16652. $dS_z/dB_z$ of the loop is -0.038949134 and the public $zz$ is -0.038949124; the
  loop at `fermi=0.` gives -0.076043308. At $q=1/40$ both give -0.075992. $q=[0,0.3,0]$ and
  $q=[1,0,0]$ give the value of $q=0$. $nn(q=0)$ is $3\times10^{-17}$. The same state with a
  Nambu spinor and no pairing gives the same $zz$ and $nn$.
- The island of `tests/chi/test_spinchi_rotation.py` (3.6 electrons, $T=10^{-7}$): summed
  trace 106.422006 for seeds 0 and 1, the number of the root finder of the second read, where
  the fixed chemical potential has 190636. A rotation and a shift by $10^{-13}$ move it by
  $10^{-10}$ relative. `get_iets_ldos` summed over the sites is 13.8056 at $\omega=0.01$ and
  7.4212 at 0.1, where it had 66679 and 13209.
- Superconductor (attractive chain, $U=-2$, field in a generic direction, $T=0.1$, nk=60,
  filling 0.654494 held): the spin response to a field against the loop, $2.8\times10^{-9}$;
  the same state from a loop at `fermi=0.` is off by $2.8\times10^{-6}$. $nn(q=0,\omega=0)$ is
  $6\times10^{-17}$ at fixed filling and -0.59389 at `fermi=0.`. At $\omega=0.3$ nothing
  changes ($7\times10^{-6}$ in both).
- The plan review, with its own projectors: a 5-site cluster with a different $U$ on each
  site, all 400 entries, $4.3\times10^{-8}$; a canted two-site cell at $q=0$, all 64 entries,
  $1.6\times10^{-7}$ of 0.90; the pair route with $U$ and $V_1$ at $q=0$ of a periodic chain,
  $8.7\times10^{-10}$; the superconductor in the rows of $n$ and $\mathbf S$,
  $3.7\times10^{-9}$.
- Unchanged, base commit against new tree: the 56 calls of the comparison sets of the four
  channels (Néel chain and honeycomb at half filling with their local responses and magnon
  lists, the doped ferromagnet at $q=0.2$, the superconductor at $q=0$ and $q=0.2$, the
  examples) are equal bit for bit, and those whose loop starts from a random guess to
  $10^{-11}$.

### What moves for a default loop

`filling=` is the default of a mean-field calculation, so these numbers of a default call
change:

- The longitudinal spin response at $q=0$ of a magnet away from half filling: $zz$ of the
  ferromagnetic chain goes from -0.0760 to -0.0389. The row $q=0$ of `get_qdos_iets` of that
  chain goes from 0.035, 0.017, 0.0055 to 0.019, 0.0093, 0.0030 at $\omega$ = 0.01, 0.03, 0.1.
- The charge response at $q=0$ of any metal: zero for one site per cell (a paramagnetic
  chain with $U=1$, onsite 0.4, filling 0.4, $T=0.1$: -0.2969 to 0, with its spin response
  unchanged), and the charge that moves between the sites for several. The
  compressibility needs `fermi=` or a small $q$. The static $nn(q=0)$ of a superconductor
  from a loop at fixed filling is zero too.
- A 0D state with a level at the Fermi energy: the island above, and its IETS.
- A state from a loop with $V_1$ or $J_1$, on the pair route, in the same way: the public
  spin response of the V1 island of `tests/chi/test_pair_basis_reroute.py` moves by 0.88.
- The local response of a periodic state moves by the weight of its $q=0$ member: -0.06266
  to -0.06265 at nk=8 on the ferromagnetic chain.

Not moving: every loop at `fermi=`, every $q\neq0$, insulators at low temperature (the Néel
states, the island with four electrons), the spin response of a paramagnet, the figures and
the snippets of the guide and the notebooks (their calls at $q=0$ are on loops at
`fermi=0.`, on insulators or on the spinon saddle).

### The tests

- New: `test_loop_at_fixed_filling_holds_the_number`, 1.6 s: the cluster on the site route
  (spin and charge against the loop, the same state from a loop at `fermi=` off by more than
  0.1, the total charge at a finite frequency), the cluster with $V_1$ on the pair route, and
  $zz$ at $q=0$ of the chain. On an archive copy of b7247e3d it fails at the first
  assertion, by 0.38 relative.
- `test_dressed_spinchi_full_on_a_partly_filled_level`: the assertion of the convention
  (total above $10^5$, equal to the pair basis at fixed chemical potential) is replaced by
  the number held: total below $10^3$, equal to `pair_chi_rpa(fixed_number=True)` to
  $10^{-6}$, and invariant under the rotations and the shifts to $10^{-7}$ of the trace
  (measured $10^{-10}$). With the Curie term gone the dressed response tests the occupations
  of the loop again; the bare bound stays.
- Corrected: `test_a_zero_dimensional_island_with_v1_is_not_site_local` compared the public
  call with `pair_chi_rpa` at a fixed chemical potential. Its loop held the filling, so the
  reference is now `pair_chi_rpa(fixed_number=True)`.

### Not built

- A loop that holds a filling per site (the spinon loop) would hold one number per site, a
  projection with one vector per site. It records None and nothing is projected; the spinon
  saddle has its own route.
- The pole finders at $q=0$ keep the kernel at a fixed chemical potential. For a 0D state
  with a level at the Fermi energy at low temperature this kernel keeps the term in $1/T$
  that the dressed response of a loop at fixed filling no longer has. The zeros of the two
  kernels were compared on the doped ferromagnetic chain only, and on no such island.
- `get_spinchi_ladder` was in two ensembles (code review of the build, measured again here), until 25 December
  2026, when a non-collinear state got $S^+S^-$ of `get_spinchi_full` on both routes.
  On the pair route it goes through the projected pair bubble and equals $S^+S^-$ of
  `get_spinchi_full` exactly: on the Rashba cluster with $U$ and $V_1$ of the test it moved by
  0.331 of 1.64. On the site route it is not projected: on the same cluster with $U$ only it
  did not move (0.0), and it differs from $S^+S^-$ of `get_spinchi_full` by 0.425 of 1.59,
  where the base had 0.245 from the vertex of the spin alone. For a collinear state the two
  agree. So the site-route ladder of a non-collinear state, listed as not built in "The
  normal state in four channels", is also at a fixed chemical potential.
- `RPA=False` keeps the fixed chemical potential and $T=\delta$.
- A loop at $T=0$ records True, and its response is read at $T=\delta$, the existing default
  when the loop has no temperature. Levels within $\delta$ of the Fermi energy then get a
  Curie term and the projection acts on it. This is the answer at the temperature of the
  reader, stated and not special-cased (second read: the four-electron island from a loop at
  $T=0$, read at $\delta=0.2$, goes from -7.2728 to -7.2649).


## The sum over the mesh of the loop

Built on 14 December 2026, as the repair of the item that "The public behaviour" had stated
and not repaired: the dressed response of a superconductor from a loop of
`integration="triangle"` or `"kpm"` did not conserve the charge. Such a state is now refused.
The code is `channelchi.require_grid_sum`, called from `channelchi.loop_kwargs`, the record
of the loop is `h.integration`, and the test is
`test_superconductor_response_needs_the_sum_of_its_loop` in
`tests/chi/test_channel_response.py`.

### Why the charge was not conserved

The bare response is the Lindhard sum over the uniform k-mesh with the Fermi-Dirac weights.
This is the derivative of the density matrix of a loop of `"ed"`, which sums the same states
with the same weights. So after a loop of `"ed"` the pairing is a fixed point of the sum that
builds $\chi_0$, and the rotation of the phase is a zero mode of $1-\chi_0V$.

A loop of `"triangle"` fills the state $n$ of the mesh point $k$ with the weight $w_n(k)$ of
the linear simplices (`dmtk/simplexdm.py`), and a loop of `"kpm"` with a Chebyshev polynomial
of its energy. Its gap is $\Delta=UF_w$, the anomalous average with these weights. Summed
over the mesh with the Fermi-Dirac weights, the same Hamiltonian has $UF\neq\Delta$. So for
the response it is the self-consistent state of a small pair field set by hand,
$\Delta-UF$. A pair field breaks the phase symmetry: the phase mode has a gap, and the charge
is not conserved.

Measured on the attractive chain ($U=-2$, onsite 0.4, $T=0.1$, `fermi=0.`, nk=12,
$\delta=10^{-3}$ in every row, loop tolerance $10^{-10}$, and $10^{-6}$ for `"kpm"`). The
residual is $\|(1-\chi_0V)g\|$ on the phase generator, and the last two columns are
$|\chi_{nn}(q=0)|$ at $\omega=0.02$ and 0.3:

| loop | pairing | residual | 0.02 | 0.3 |
|---|---|---|---|---|
| `"ed"` | 0.386748 | $2.7\times10^{-11}$ | $2.4\times10^{-4}$ | $1.6\times10^{-5}$ |
| `"triangle"` | 0.394414 | $7.7\times10^{-3}$ | 0.92 | $5.6\times10^{-2}$ |
| `"kpm"`, 200 polynomials | 0.386184 | $5.7\times10^{-4}$ | 0.43 | $3.8\times10^{-3}$ |
| `"kpm"`, 800 polynomials | 0.386712 | not measured | $5.2\times10^{-2}$ | $2.4\times10^{-4}$ |
| `"ed"`, started from the triangle state | 0.386748 | $2.4\times10^{-11}$ | $2.4\times10^{-4}$ | $1.6\times10^{-5}$ |

- The numbers of `"ed"` are of the order of $\delta$: $2.4\times10^{-5}$ and
  $1.6\times10^{-6}$ at $\delta=10^{-4}$.
- A finer mesh does not cure the triangle at this temperature. At nk=40 the pairing is
  0.363738 after `"ed"` and 0.365290 after `"triangle"`, the residual $4.1\times10^{-11}$ and
  $1.4\times10^{-3}$, and the response at $\omega=0.02$ $4.9\times10^{-4}$ and 0.83.
- `"kpm"` is an under-resolved `"ed"`: its state and its response approach those of `"ed"`
  with the number of polynomials, slowly.
- At $T=10^{-7}$ the triangle of a Nambu Hamiltonian is the step of `"ed"` on the same mesh.
  The two converged Hamiltonians differ by $6.7\times10^{-16}$, and both give
  $2.9\times10^{-8}$ and $1.3\times10^{-10}$. So the mismatch of the triangle is the one of
  its weights at a finite temperature.

### The three candidates

1. Refuse the state, and name `integration="ed"`. This is what is built.
2. Take the converged mean field as a seed, converge it again with `"ed"` inside the
   response, and dress that state. Not taken, for three reasons. The converged Hamiltonian
   does not carry what a loop needs: not the bare Hamiltonian nor the mean field, not the
   filling of a Nambu loop (`h.filling` is not written with Nambu), not the constraints and
   not the tolerance. The response would be the one of another state than the one the caller
   holds, a pairing of 0.3867 where `h` has 0.3944. And it is not cheap: the loop of `"ed"`
   started from the triangle state takes 80 iterations, and 105 from the guess (tolerance
   $10^{-10}$). The caller has the bare Hamiltonian and the options of the loop, and runs
   this in one call, with `mf=` as the seed.
3. Build the bare response on the weights of the loop. A prototype at $q=0$, by hand: the
   pairs of different energy with $w_n(k)-w_m(k)$ in place of the difference of the Fermi
   functions, the degenerate pairs as now. On the triangle state it gives
   $2.2\times10^{-4}$ and $1.5\times10^{-5}$, the level of `"ed"`. The reason is that at
   $q=0$ the two states of a pair sit at the same $k$, so the identity that conserves the
   charge holds for any weights that the gap equation shares. It is not built, because it is
   right at $q=0$ only:
   - At $q\neq0$ the pair needs the weight at $k+q$, which exists only for a $q$ on the
     mesh. The phase mode at small $q$ would be summed with other weights than at $q=0$.
   - The static response as the derivative of the loop needs the derivative of the weights
     with respect to the energies of the vertices of a simplex, which couples different $k$.
   - For `"kpm"` the weight is a polynomial $p(E)$ of the energy, so the bubble with $p$ in
     place of $f$ is the exact derivative of the loop at every $q$ (the divided differences
     of a matrix function). The Hamiltonian would have to record the polynomial (the scale,
     the number of polynomials, the kernel), and the loop converges to about $10^{-6}$ only.

   The triangle integration that the response has already (`integration="triangle"` of
   `chiAB_q`, `chitk/simplexchi.py`) is not this bubble. It is another quadrature of the
   Lindhard sum, with the matrix elements interpolated linearly, and the derivative of no
   loop: the dressed charge response with it is 0.57 and 14 after a loop of `"ed"`, and 0.57
   and 8.6 after a loop of `"triangle"`. It is refused for a superconductor too.

The rules of 1 December decide between them. A routine refuses a case it cannot do right,
and a new formalism is built when a calculation needs it. The refusal costs a caller little:
the response diagonalizes $H(k)$ on the mesh, so a loop of `"ed"` on that mesh is affordable
whenever the response is. And on a Nambu Hamiltonian the triangle buys nothing over `"ed"`,
since no simplex is partly occupied.

### What is built

- The record `h.integration`: how the loop that made the Hamiltonian summed its density
  matrix, the name of its `integration=`. It is None in `Hamiltonian.__init__`. The seven
  engines write it where they write `h.nk`: `densitydensity` (`"ed"`, `"triangle"`,
  `"qtci"`), `spinspin` (`"ed"`, `"kpm"`, `"ultracell"`), `densitydensity_kpm` (`"kpm"`,
  `"ultracell"`), the two jax engines (`"ed"`), and None for `kondolattice` and
  `andersonlattice`, which have their own responses. Measured: a spinful, a spinless and a
  Nambu loop record the name they were given, `use_jax=True` records `"ed"`, a 2D loop of
  `"qtci"` records `"qtci"`. `copy`, `get_supercell` and `get_multicell().get_dense()` keep
  it. A loop of `"ed"` started from the mean field of a triangle state records `"ed"`.
- `channelchi.require_grid_sum(h,kwargs)` raises `NotImplementedError` for a superconductor
  (`is_superconducting`) whose record is neither `"ed"` nor None, and for
  `integration="triangle"` of the call. `loop_kwargs` calls it, so it sits where the
  temperature, the occupations and the k-mesh of the loop are inherited: in
  `get_spinchi_full`, `get_densitychi_RPA`, the local response, `get_iets_ldos` and
  `get_qdos_iets`, when the recorded interaction dresses the response. The supercell of a
  triangle state is refused too.
- Served as before: the bare response (`RPA=False`), a normal state from any loop (since
  25 December 2026 a normal metal from a loop of `"triangle"` or `"qtci"` is refused, see "The
  normal state" at the end), a Nambu
  Hamiltonian without a condensate (the attractive chain at $T=0.8$ from a loop of
  `"triangle"`), a gap set by hand (see "A gap set by hand" below for the one order that is
  not), and a Hamiltonian from no loop or from a file saved before the record existed (None).
- A gapped state from a loop of `"triangle"` at $T=0$ is refused by the name of its loop,
  where its response would be right. A condition on the temperature and on the gap was not
  taken: the loop of `"ed"` gives the same state there.

### A gap set by hand

The first build refused a case that the base served, found by the second read: a gap set by
hand on a normal state from a loop of `"triangle"`. The loop of the normal state recorded
`"triangle"`, the Hamiltonian then got the Nambu spinor and a pairing with `add_swave`, and
the gate read the record of a loop that never made that pairing. The pairing is an external
pair field there, the charge is not conserved with any loop, and there is nothing for the
gate to protect.

The repair is in the record and not in the gate: creating the Nambu spinor clears it. This
is one line in `superconductivity.turn_nambu`, the one place where `has_eh` becomes True,
which `setup_nambu_spinor`, `add_swave` and `add_pairing` go through. The reason is that a
loop of the normal state converged no pairing, so a pairing added after the spinor is set by
hand. A loop of a Hamiltonian that has the spinor writes its own record afterwards. The other
candidate, a record written only by a loop of a Nambu Hamiltonian, was not taken: it keeps
the record through `remove_nambu`, and it drops the record of every normal state.

Measured on the ferromagnetic chain ($U=4$, onsite 1.0, nk=40, $T=0.1$, `fermi=0.`) with
`add_swave(0.1)`, $|\chi_{nn}(q=0)|$ at $\omega=0.02$ and 0.3, $\delta=10^{-3}$, on the base
9841460e, on the first build 9be4182e and now:

| order | loop | base | first build | now |
|---|---|---|---|---|
| loop, `setup_nambu_spinor`, `add_swave` | `"ed"` | 0.0126, 0.0231 | the same | the same |
| loop, `setup_nambu_spinor`, `add_swave` | `"triangle"` | 0.0126, 0.0210 | raises | 0.0126, 0.0210 |
| loop, `add_swave` | `"triangle"` | 0.0126, 0.0210 | raises | 0.0126, 0.0210 |
| `setup_nambu_spinor`, loop, `add_swave` | `"ed"` | 0.0126, 0.0231 | the same | the same |
| `setup_nambu_spinor`, loop, `add_swave` | `"triangle"` | 0.0128, 0.0153 | raises | raises |
| superconductor of a loop, `remove_nambu`, `setup_nambu_spinor`, `add_swave` | `"triangle"` | 0.8536, 0.5044 | raises | 0.8536, 0.5044 |

The last row is the attractive chain of the first table. So a gap set by hand is served as
before in every order that creates the spinor after the loop. One order is still refused, the
fifth row: a loop of a Hamiltonian that has the spinor already and ends without a condensate
(its pairing is exactly zero there) keeps its record, and a gap set by hand after it raises
when the loop was not `"ed"`. To serve it, the record would have to say whether the loop
ended with a condensate, which means a test of the pairing at the end of every engine, also
on a large sparse Hamiltonian, where `pairing_amplitude` makes its blocks dense. It is not
built, and it is for the maintainer.

### The ultracell

A loop of `"ultracell"` is refused too, and the reason is not a quadrature. The ultracell
fills its states with the Fermi-Dirac weights, as `"ed"` does. But it keeps only the states
inside its energy cut (`emax=`, `window=`), and the states outside do not respond
(`ultracelltk/meanfield.py`). So with a cut its pairing is the fixed point of a cut sum, and
the bare response sums over every state.

Measured on the base, where the call was served: a chain of 6 cells with the onsite
modulation $0.3\cos(2\pi x/6)$ ($U=-2$, onsite 0.4, `filling=0.28`, $T=0.02$, nk=3, loop
tolerance $10^{-9}$, $\delta=10^{-3}$), the total charge response $|\sum\chi_{nn}(q=0)|$ at
$\omega=0.02$ and 0.3:

| loop | pairing | 0.02 | 0.3 |
|---|---|---|---|
| `"ed"` on the supercell | 0.416164 | $2.2\times10^{-6}$ | $9.7\times10^{-9}$ |
| `"ultracell"`, `emax=1.5` | 0.422176 | 3.7 | 0.13 |
| `"ultracell"`, no cut | 0.416164 | $1.5\times10^{-5}$ | $6.6\times10^{-8}$ |

The second read measured 4.8 and 0.82 against $2.5\times10^{-9}$ and $1.1\times10^{-11}$ on
its own case of the same kind (6 cells, modulation 0.3, `emax=1.5`, `filling=0.28`,
$T=0.02$, nk=3). So the refusal keeps a large wrong number from a caller.

Without a cut the ultracell is the supercell, and its state conserves the charge. It is
refused all the same, by the name of its loop. Serving it would need the record to say
whether the loop had a cut. It is not built, and it is for the maintainer.

### The normal state

The same question for a magnetized normal state, the ferromagnetic chain ($U=4$, onsite 1.0,
nk=40, `mf="ferro"`, loop tolerance $10^{-11}$), against the finite difference of its own
loop, measured with the density matrix of the integration of that loop.

| $T=0.1$ | derivative of the loop | response on nk=40 | response on nk=60 |
|---|---|---|---|
| $zz$, `"ed"`, `fermi=0.` | -0.076043314 | -0.076043308 | -0.077069950 |
| $zz$, `"triangle"`, `fermi=0.` | -0.076192271 | -0.076261396 | -0.077279610 |
| $nn$, `"ed"`, `fermi=0.` | -0.187392719 | -0.187392717 | -0.189715099 |
| $nn$, `"triangle"`, `fermi=0.` | -0.189985750 | -0.187409935 | -0.189704530 |
| $zz$, `"ed"`, filling held | -0.038949134 | -0.038949124 | -0.039060115 |
| $zz$, `"triangle"`, filling held | -0.037760510 | -0.039230727 | -0.039342073 |

- No conservation law is lost. $|\chi_{nn}(q=0,\omega=0.3)|$ at $\delta=10^{-3}$ is
  $7.3\times10^{-4}$ after both loops at `fermi=0.`, the term $g(\omega)C$, and $10^{-19}$
  after both loops at a held filling. The total number has no matrix element between two
  different states of any Hamiltonian, so this does not need a self-consistent state, and
  the projection of "The loop that held its filling" is an identity of the bare response.
- The response is the one of the mean field of the loop summed over the mesh, and it is not
  the derivative of a triangle loop: off by $9\times10^{-4}$ in $zz$ and $1.4\times10^{-2}$
  in $nn$ at `fermi=0.`, and by $3.9\times10^{-2}$ in $zz$ at a held filling, relative. A
  loop of `"ed"` read on the default nk=60 is off by $1.3\times10^{-2}$, $1.2\times10^{-2}$
  and $2.8\times10^{-3}$. So this is the size of the mismatch of the mesh, which the normal
  state has by its default.
- At $T=0.02$ the mesh of 40 points does not resolve the Fermi function. After a loop of
  `"ed"`, $zz$ is -0.00625 on nk=40, the derivative of that loop, and -0.104 on nk=60. The
  derivative of the triangle loop is -0.0467, and the grid response of its state is -0.00625
  and -0.104 too. There the triangle state is the better mean field and the grid response
  is the weak part, with any loop.

On 14 December a normal state was therefore not refused, in line with its k-mesh, which was
not inherited either. This changed on 25 December 2026 (`bug_audit_18.md`, `scfroutes-1`). At a
low temperature the mismatch is not small: the static transverse response of a triangular
ferromagnet is wrong by up to a factor 4, and its magnon at q=0 is at 0.04 and not at zero.
A normal state takes the mesh of its loop now, and a metal whose loop used `"triangle"` or
`"qtci"` is refused by `channelchi.require_mesh_occupations`. An insulator has the same
occupations in both sums, and it is served.

One thing in this measurement is not about the integration and is left open. The rotation of
the spin of a magnet is a zero mode of the kernel in the same way as the phase of a
superconductor, and it also holds only for a loop of `"ed"` read on its own mesh. The
residual of $1-\chi_0V$ on the generator of the rotation, at $T=0.1$: $2\times10^{-12}$ for
the loop of `"ed"` on nk=40, $4.3\times10^{-4}$ for the same state on the default nk=60,
$3.7\times10^{-4}$ for the triangle state on nk=40 and $7.9\times10^{-4}$ on nk=60. At
$T=0.02$: $8\times10^{-13}$, $2.4\times10^{-2}$, $2.2\times10^{-2}$ and $1.6\times10^{-3}$.
So the sentence of "The temperature and the k-mesh" that a normal state loses nothing on
another mesh holds for the charge and not for the Goldstone mode of a magnet: with the
default nk the kernel has no exact zero at $q=0$, $\omega=0$. The gap that this gives the
magnon was not measured.
Whether a magnet should take the mesh of its loop, as the superconductor does, is for the
maintainer. Nothing is changed here.

### The test

`test_superconductor_response_needs_the_sum_of_its_loop`. The chain of the table at nk=12:
the charge response of the triangle state raises; the loop of `"ed"` started from the mean
field of that state gives less than $10^{-4}$ at $q=0$, $\omega=0.3$ (measured
$1.6\times10^{-5}$); and the triangle state summed over the mesh through
`channelchi.dressed_response`, which takes what it is given, is more than 1000 times larger
($5.6\times10^{-2}$), which is the number that the refusal keeps from a caller. Two cases
mark where the refusal ends. `integration="triangle"` of the call raises on the state of
`"ed"`: this is a second refusal, another branch of `require_grid_sum`, on the keyword of the
call and not on the record of the loop, and it has no other test. And the gap set by hand on
the ferromagnet of a triangle loop is served, with a charge response more than 100 times the
one of the superconductor of `"ed"` ($2.1\times10^{-2}$). On an archive copy of 9841460e the
test fails at the first assertion, the call did not raise, and on one of 9be4182e at the
last, the gap set by hand raised.

### What moves for a caller

- `get_spinchi_full`, `get_densitychi_RPA`, the local response, `get_iets_ldos` and
  `get_qdos_iets` raise `NotImplementedError` on a superconductor from a loop of any
  integration but `"ed"` (measured for `"triangle"`, `"kpm"` and `"ultracell"`; `"qtci"` is
  refused by its name alone, with no superconductor measured), and with
  `integration="triangle"` in the call. No number of a state that is served moves.
- No test, example, notebook or snippet of the guide made such a call. The guide states the
  old behaviour in `spin-response.md`, in the paragraph "The mean-field calculation and the
  response must also sum over the k-mesh in the same way".

### Not built

- The bare response on the weights of the loop, candidate 3: at $q=0$ for a triangle loop,
  and at every $q$ for `"kpm"` with the polynomial recorded.
- A response that converges the state again, candidate 2.
- The k-mesh of the loop for the Goldstone mode of a normal magnet, see "The normal state"
  above.
- A gap set by hand after a loop of a Nambu Hamiltonian that ended without a condensate,
  and the ultracell without a cut, see "A gap set by hand" and "The ultracell" above. Both
  are refused where the response would be the one of the base.

### For the maintainer, not regressions

These were seen on the way. They are the same on the base and now, and nothing is changed.

- A superconductor read with an `nk` of the call that is not the one of its loop is still
  served: `dressed_response` and the entry points take the `nk` they are given. On the
  chain converged with the defaults of the loop (nk=8) this is the 0.46 at $\omega=0.02$ on
  nk=60 of "The public behaviour", against $1.6\times10^{-4}$ on the mesh of the loop. It
  is the same loss of the conservation as the one refused here, by another route.
- `h.get_transverse_spinchi()` raises `IndexError` ("index 2 is out of bounds for axis 1
  with size 2") on a Nambu Hamiltonian, on the superconductor and on a normal Nambu state
  alike (measured on the chain with `q=[0.1]`, `energies=[0.1]`).
- The second read reports that `get_iets_ldos` and `get_qdos_iets` raise `ValueError`
  ("inhomogeneous shape") on the superconductor of `"ed"`. This was not reproduced here: on
  the attractive chain from loops at `fermi=0.`, at `filling=0.3` and with the defaults of
  the loop, the two calls were served with their defaults, with `nk=12`, with an array of
  energies and with `q=[0.]`. The arguments of the failing call are not known here.
