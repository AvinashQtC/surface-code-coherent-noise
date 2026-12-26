# Surface code under coherent vs Pauli-twirled noise

This repository computes **exact** logical failure rates of the rotated surface code at distances
$`d = 3`$ and $`d = 5`$ for two noise models:

- **Coherent:** every data qubit undergoes the same rotation $`e^{-i\theta Z}`$.
- **Pauli-twirled:** each qubit independently suffers a $`Z`$ error with probability $`p = \sin^2\theta`$.

The twirled model is what standard decoders and threshold studies assume. The question is how
much it underestimates the coherent case. No Monte Carlo sampling is used: every number comes from
an exact count over error patterns.

![Coherent vs twirled logical failure rates](results/coherent_vs_twirled.png)

## Result

At low noise the twirled model underestimates the logical failure rate, and the gap grows with code
distance:

| distance | $`p=\sin^2\theta`$ | coherent (MWPM) | twirled (MWPM) | ratio |
|:-:|:-:|:-:|:-:|:-:|
| 3 | $`10^{-3}`$ | $`4.97\times10^{-5}`$ | $`1.79\times10^{-5}`$ | 2.78 |
| 5 | $`10^{-3}`$ | $`1.23\times10^{-6}`$ | $`2.90\times10^{-7}`$ | 4.25 |

These low-noise ratios are exactly $`\sum k^2 / \sum k`$ over minimum-weight error cosets
([Why the ratio is larger than one](#why-the-ratio-is-larger-than-one)). Near threshold the gap
closes. With optimal decoding the coherent rate drops below the twirled one for $`p \gtrsim 0.12`$
at $`d = 5`$ and $`p \gtrsim 0.18`$ at $`d = 3`$.

## Setup

**Code.** The rotated surface code has $`n = d^2`$ data qubits, with $`(n-1)/2`$ $`X`$-type stabilizers
$`S^X_k`$ and $`(n-1)/2`$ $`Z`$-type stabilizers. The noise contains only $`Z`$ errors, so only the
$`X`$-stabilizer syndrome matters. Syndrome measurement is perfect (the code-capacity setting), and
the logical state is $`\lvert +_L\rangle`$, so a logical error shows up as a flip of $`X_L`$.

**Coherent noise.** The noise is the unitary

```math
U_\theta \;=\; \prod_{j=1}^{n} e^{-i\theta Z_j}.
```

**Pauli-twirled noise.** On one qubit, the rotation acts on a density matrix as

```math
e^{-i\theta Z}\rho\, e^{i\theta Z}
\;=\; \cos^2\theta\,\rho \;+\; \sin^2\theta\, Z\rho Z \;+\; i\sin\theta\cos\theta\,\big(\rho Z - Z\rho\big).
```

Averaging over conjugation by random Paulis removes the last, off-diagonal term. That leaves the
dephasing channel $`\mathcal{E}_p(\rho) = (1-p)\rho + p\,Z\rho Z`$ with $`p = \sin^2\theta`$, applied
independently to each qubit. The off-diagonal term is the only difference between the two models.

## Exact method

### 1. Expanding the coherent error

Write $`Z^E = \prod_{j \in E} Z_j`$ for a set of qubits $`E \subseteq \{1,\dots,n\}`$. Expanding each
factor $`e^{-i\theta Z_j} = \cos\theta\, I - i \sin\theta\, Z_j`$ gives

```math
U_\theta \;=\; \sum_{E} a_E\, Z^E,
\qquad
a_E \;=\; (\cos\theta)^{\,n-|E|}\,(-i\sin\theta)^{|E|}.
```

So the coherent error is a superposition of all $`2^n`$ Pauli $`Z`$ errors. Note that
$`|a_E|^2 = p^{|E|}(1-p)^{n-|E|}`$, which is exactly the probability of $`E`$ in the twirled model.

### 2. Syndromes and logical classes

Each error $`E`$ has an $`X`$-syndrome $`s(E)`$, whose $`k`$-th bit is the parity of $`|E \cap \mathrm{supp}\,S^X_k|`$.
It also has a logical class

```math
c(E) \;=\; |E \cap \mathrm{supp}\,X_L| \bmod 2 .
```

Two errors with the same syndrome differ either by a product of $`Z`$ stabilizers or by such a
product times $`Z_L`$. $`Z`$ stabilizers overlap $`X_L`$ on an even number of qubits, and $`Z_L`$ on an odd
number. So $`c`$ is constant within each coset and flips between the two cosets of a syndrome.

Errors in the same coset act identically on the code space. A perfect syndrome measurement with
outcome $`s`$ therefore leaves the code in

```math
\lvert \psi_s \rangle \;\propto\; A_s(0)\,\lvert +_L\rangle' \;+\; A_s(1)\,\lvert -_L\rangle',
\qquad
A_s(c) \;=\; \sum_{E:\; s(E)=s,\; c(E)=c} a_E ,
```

where the primes mark the images of the logical states in the subspace with syndrome $`s`$. The joint probabilities of
syndrome and class are then

```math
P_{\mathrm{coh}}(s,c) \;=\; \big|A_s(c)\big|^2,
\qquad
P_{\mathrm{tw}}(s,c) \;=\; \sum_{E:\; s(E)=s,\; c(E)=c} |a_E|^2 .
```

### 3. Where the difference comes from

Expanding the square makes the relation between the two models explicit. For errors $`E, E'`$ in the
same coset $`(s, c)`$,

```math
P_{\mathrm{coh}}(s,c)
\;=\; \underbrace{\sum_{E} |a_E|^2}_{P_{\mathrm{tw}}(s,c)}
\;+\; \underbrace{\sum_{E \neq E'} a_E\, a_{E'}^{*}}_{\text{interference}} .
```

Coherent noise adds **amplitudes** within a coset before squaring. Twirled noise adds
**probabilities**. Everything in this repository is a measurement of the interference term.

### 4. One table for all angles

$`a_E`$ depends on $`E`$ only through its weight $`w = |E|`$. Let $`N(s,c,w)`$ count the errors with
syndrome $`s`$, class $`c`$ and weight $`w`$. Then

```math
A_s(c) \;=\; \sum_{w=0}^{n} N(s,c,w)\,(\cos\theta)^{n-w}(-i\sin\theta)^{w},
\qquad
P_{\mathrm{tw}}(s,c) \;=\; \sum_{w=0}^{n} N(s,c,w)\,p^{w}(1-p)^{n-w}.
```

$`N`$ is built in one pass over all $`2^n`$ error patterns: $`2^9 = 512`$ for $`d=3`$ and
$`2^{25} \approx 3.4\times 10^{7}`$ for $`d=5`$ (about 2 s with NumPy). After that, each angle $`\theta`$
costs one small matrix–vector product. At $`d = 7`$ there are $`2^{49}`$ patterns, which is out of
reach for this brute-force approach.

### 5. Decoding

A decoder maps each syndrome $`s`$ to a recovery $`R(s)`$. Decoding succeeds when the recovery lands in
the same class as the error, so

```math
P_{\mathrm{fail}} \;=\; \sum_{s} P\big(s,\; 1 \oplus c(R(s))\big),
\qquad
P^{\mathrm{opt}}_{\mathrm{fail}} \;=\; \sum_{s} \min_{c} P(s,c).
```

The repository uses two decoders:

- **MWPM:** minimum-weight perfect matching (PyMatching, uniform edge weights), tabulated once for
  all $`2^{(n-1)/2}`$ syndromes.
- **Optimal:** for each syndrome, pick the more likely class. This is the best any decoder can do
  under the given noise model.

## Why the ratio is larger than one

At small $`\theta`$, logical failures come from minimum-weight errors in the wrong class, of weight
$`t = (d+1)/2`$. Suppose a failing coset contains $`k`$ such errors. All of them carry the same phase
$`(-i)^t`$, so they interfere constructively:

```math
P_{\mathrm{coh}} \approx k^2\, p^{t},
\qquad
P_{\mathrm{tw}} \approx k\, p^{t}
\quad\Longrightarrow\quad
\frac{P^{\mathrm{coh}}_{\mathrm{fail}}}{P^{\mathrm{tw}}_{\mathrm{fail}}}
\;\xrightarrow{\;p\to 0\;}\; \frac{\sum k^2}{\sum k},
```

with the sums running over failing cosets. Counting gives $`25/9 \approx 2.78`$ for $`d=3`$
(largest $`k = 4`$) and $`\approx 4.25`$ for $`d=5`$ (largest $`k = 8`$). Both match the exact curves.
Larger codes have more minimum-weight paths per coset, so the coherent penalty grows with $`d`$ at
fixed low noise.

## Verification

`tests/test_exactness.py` runs three kinds of check:

- **Independent simulation:** the coset formula is compared with a full state-vector simulation of
  the $`d=3`$ code. The simulation encodes $`\lvert +_L\rangle`$, applies $`U_\theta`$, measures the $`X`$
  stabilizers in the Hadamard basis, applies the MWPM correction and reads out $`X_L`$. The two agree
  to $`10^{-12}`$ at several angles.
- **Low-noise limit:** the exact ratio at $`\theta = 10^{-4}`$ matches $`\sum k^2/\sum k`$.
- **Consistency:** both distributions are normalised, and every MWPM correction reproduces its
  syndrome.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q tests
python scripts/run_experiment.py   # writes results/logical_failure_rates.csv and the figure
```

## Limitations and next steps

- Code capacity only: perfect syndrome measurement, with no circuit-level or measurement noise.
- Uniform $`Z`$ rotations only. Mixed $`X/Z`$ coherent errors, random angles, and continuous-time
  Lindblad noise with coherent parts are natural extensions.
- Exact results stop at $`d=5`$. Larger distances need the fermionic linear-optics method of Bravyi
  et al. or tensor-network contraction.

## References

- S. Bravyi, M. Englbrecht, R. König and N. Peard, *Correcting coherent errors with surface codes*,
  npj Quantum Information **4**, 55 (2018).
- O. Higgott and C. Gidney, *Sparse Blossom: correcting a million errors per core second with
  minimum-weight matching*, arXiv:2303.15933 (PyMatching v2).
