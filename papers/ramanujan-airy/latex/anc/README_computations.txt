NUMERICAL SUPPLEMENT
Uniform Airy expansions for Ramanujan's function and the Stieltjes--Wigert edge kernel
Yu-Tian Li
15 November 2026

FILES
  verify_fixed_neighborhood.py     Checks the new uniform expansion and
                                  refined logarithmic zero formulas
  verify_numerics.py               Direct series/root routines imported
                                  by the checker
  fixed_neighborhood_results.json  Full archived results
  fixed_neighborhood_results.txt   Human-readable archived results
  verify_sw_kernel.py              Checks the Stieltjes--Wigert kernel
  sw_kernel_results.json           Full archived kernel checks
  sw_kernel_results.txt            Human-readable kernel checks
  requirements.txt                mpmath version used in the calculations

REPRODUCTION
Use Python 3 with mpmath 1.3.0. From this directory, run:
  python3 verify_fixed_neighborhood.py --output-dir recomputed

The default working precision is 220 decimal digits. Selected calculations
are repeated at 180 digits. The output directory is created automatically.
The two output files are written under recomputed, preserving the archived
results supplied here. The scalar checker and reference routines must remain together unless the path
to verify_numerics.py is supplied with --reference-checker.

To reproduce the kernel checks, run from this directory:
  python3 verify_sw_kernel.py --output-dir recomputed_kernel

This also uses 220 digits, with selected 180-digit repeats. The two new
result files are saved in recomputed_kernel, preserving the archived data.
The kernel checker imports verify_numerics.py from its own directory.

The checkers need no network access. The run may take several minutes.
Importing verify_numerics.py does not execute its separate historical test
suite. Running that older script directly produces checks for the previous
compact-scale manuscript, including results no longer in the submission.

WHAT IS CHECKED
Thirty-five function values use seven fixed real/complex x values and five
epsilon values. The defining series is evaluated directly, with decreasing
term ratios and a geometric bound for the absolute series tail. Table 1 of
the manuscript takes the maxima of the absolute error and the error divided
by epsilon^2 E over these seven points, separately for each epsilon.

Fifteen zero-branch calculations use n = 1, 2, 3 at the same five epsilon
values. Newton iteration is applied to the directly summed normalized
function, starting from a_n - a_n^2 epsilon^(2/3)/30. Table 2 prints the
logarithmic residual divided by epsilon^(8/3).

The JSON records the working precisions, mpmath version, reference checker
SHA-256, coefficients, values, series diagnostics, residuals, and precision
repeats. The reference checker hash is:
90915f590d825fdeee6d5c0e473ec1abcd91f8c6bba140af6ee459a406cba6fa

KERNEL CHECKS
Thirty values use six real pairs (three diagonal) and five epsilon values.
Table 3 reports three pairs. Direct A_q series and first derivatives give
the kernel; no Airy approximation is used to evaluate the exact kernel.
The script also compares finite orthonormal sums with the infinite CD
formula at q=1/2, checks the actual positive Jacobian independently, and
repeats selected values at lower precision. Recorded halving orders after
the correction approach 4/3. The report includes the reference-checker hash.

SCOPE
These are archived calculations used in preparing the scalar expansion
and random-matrix application in the integrated manuscript. The full suites were not rerun for packaging; one kernel value was repeated
to verify the portable import in the 14 November revision. No numerical
recomputation was needed for the title, citation, and class-default revision
of 15 November; the numerical programs and archived results are unchanged.
The finite checks do not prove analytic uniformity, certify a numerical
neighborhood radius, or establish global zero indices at every tabulated
epsilon. The manuscript proves global indexing for sufficiently small
epsilon and each fixed n.

The kernel samples do not prove compact uniformity, a joint matrix-size
and q limit, or a Fredholm determinant limit on an unbounded interval.
