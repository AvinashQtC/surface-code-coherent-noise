# Surface code under coherent vs Pauli-twirled noise

Exact logical failure rates of the rotated surface code (distance 3 and 5) when every data qubit
suffers the same coherent rotation exp(−iθZ), compared with the Pauli-twirled model in which each
qubit independently suffers Z with probability p = sin²θ. No Monte Carlo sampling is used: every
number is computed exactly from a coset weight enumerator.

![Coherent vs twirled logical failure rates](results/coherent_vs_twirled.png)

## Result

The Pauli twirl underestimates the logical failure rate of coherent noise, and at low noise the
gap grows with code distance:

| distance | p = sin²θ | coherent (MWPM) | twirled (MWPM) | ratio |
|---|---|---|---|---|
| 3 | 1e-3 | 4.97e-5 | 1.79e-5 | 2.8 |
| 5 | 1e-3 | 1.23e-6 | 2.90e-7 | 4.2 |

At low p the minimum-weight decoder (MWPM) and the optimal (maximum-likelihood) decoder give the
same ratio. Near threshold the ratios fall. With optimal decoding the coherent rate drops below the twirled
one for p above about 0.12 (d = 5) and 0.18 (d = 3).

## Model and method

**Code.** Rotated surface code with n = d² data qubits, (n−1)/2 X-type and (n−1)/2 Z-type
stabilizers. The noise is Z-type, so only the X-stabilizer syndrome matters. Syndrome measurement
is perfect (code-capacity setting).

**Coherent noise.** U = ∏ⱼ exp(−iθZⱼ) = Σ_E cos(θ)^(n−|E|) (−i sin θ)^|E| Z^E acting on |+_L⟩.
A perfect syndrome measurement with outcome s keeps all errors E with that syndrome. Errors that
differ by a stabilizer act identically on the code space, and errors that differ by Z_L flip the
logical state. Grouping the errors by logical class c ∈ {0, 1} gives amplitudes

  A(s, c) = Σ_w N(s, c, w) cos(θ)^(n−w) (−i sin θ)^w,

with joint probability P(s, c) = |A(s, c)|². Here N(s, c, w) counts the Z-error patterns of
weight w with syndrome s and class c. Within a class, amplitudes add before squaring. This
interference is exactly what the stochastic model leaves out.

**Twirled noise.** P(s, c) = Σ_w N(s, c, w) p^w (1−p)^(n−w), with p = sin²θ.

**Class label.** c(E) is the parity of |E ∩ supp(X_L)|. Z stabilizers commute with X_L and Z_L
anticommutes with it, so c is constant on each coset and flips between the two cosets of a
syndrome.

**Decoders.** MWPM (PyMatching, uniform weights) is tabulated once for all 2^((n−1)/2) syndromes.
It fails when the class of its recovery differs from the error's class. The optimal decoder picks
the more likely class for each syndrome, so its failure rate is Σ_s min_c P(s, c).

**Enumeration.** The table N(s, c, w) needs one pass over all 2ⁿ Z-error patterns: 512 for d = 3,
about 3.4 × 10⁷ for d = 5 (around 2 s with NumPy). Every angle θ then costs one small matrix–vector
product. d = 7 (2⁴⁹ patterns) is out of reach for brute-force enumeration.

## Verification

`tests/test_exactness.py` checks the coset formula against an independent state-vector simulation
of the d = 3 code. That simulation encodes |+_L⟩, applies the coherent rotation, measures the X
stabilizers in the Hadamard basis, applies the MWPM correction and reads out X_L. The two agree to
10⁻¹² across several angles. The tests also check that both distributions are normalised and that
every MWPM correction reproduces its syndrome.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q tests
python scripts/run_experiment.py   # writes results/logical_failure_rates.csv and the figure
```

## Limitations and next steps

- Code capacity only: perfect syndrome measurement, no circuit-level or measurement noise.
- Uniform Z rotations only. Mixed X/Z coherent errors, random angles and continuous-time Lindblad
  noise with coherent parts are natural extensions.
- Exact results stop at d = 5. Larger distances need the fermionic-linear-optics method of
  Bravyi et al. or tensor-network contraction.

## Reference

S. Bravyi, M. Englbrecht, R. König and N. Peard, *Correcting coherent errors with surface codes*,
npj Quantum Information 4, 55 (2018).
