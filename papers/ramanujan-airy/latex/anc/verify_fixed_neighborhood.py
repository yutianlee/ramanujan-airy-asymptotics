#!/usr/bin/env python3
"""Finite numerical tests of the fixed-neighborhood Ramanujan Airy formula.

Requires Python 3, mpmath, and the previously verified verify_numerics.py.
The reference checker is sought beside this script or in ../work/; an
explicit path may be supplied with --reference-checker.  No existing
verification source/results are modified.  Output filenames are
fixed_neighborhood_results.json and fixed_neighborhood_results.txt.

These tests do not certify a neighborhood radius or a uniform remainder.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import mpmath as mp


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-checker", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--dps", type=int, default=220)
    return parser.parse_args()


def load_reference(path):
    if path is None:
        here = Path(__file__).resolve().parent
        candidates = (here / "verify_numerics.py", here.parent / "work" / "verify_numerics.py")
        path = next((p for p in candidates if p.is_file()), None)
    if path is None or not path.is_file():
        raise FileNotFoundError("Supply verify_numerics.py with --reference-checker")
    spec = importlib.util.spec_from_file_location("ramanujan_reference_checker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # Guarded main: imports without running prior tests.
    return module, hashlib.sha256(path.read_bytes()).hexdigest()


def number(value, digits=65):
    if isinstance(value, mp.mpc):
        return {"real": mp.nstr(value.real, digits), "imag": mp.nstr(value.imag, digits)}
    return mp.nstr(value, digits)


def serialize(value):
    if isinstance(value, dict):
        return {k: serialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize(v) for v in value]
    if isinstance(value, (mp.mpf, mp.mpc)):
        return number(value)
    return value


def fixed_coefficients(x):
    """Principal s=sqrt/atanh route; c is continued from c(1/4)=1.

    tanh(s*t)/s is even in s.  On the tested neighborhood c remains
    close to 1, so its principal fractional powers select the stated
    analytic branch.  The removable values at x=1/4 are assigned exactly.
    """
    if x == mp.mpf("0.25"):
        return {"x": x, "d": mp.mpf(0), "s": mp.mpf(0), "c": mp.mpf(1),
                "chi": mp.mpf(0), "a": mp.mpf(1), "b": mp.mpf(1)/560}
    d = mp.sqrt(1-4*x)
    s = mp.atanh(d)
    c = 3*mp.quad(lambda t: t*mp.tanh(s*t)/s, [0, 1])
    chi = s*s*mp.power(c, mp.mpf(2)/3)
    a = mp.power(chi/(1-4*x), mp.mpf(1)/4)
    b = ((1+16*x)*a**6-5)/(48*a**7*(1-4*x)**2)
    return {"x": x, "d": d, "s": s, "c": c, "chi": chi, "a": a, "b": b}


def function_test(base, eps, coefficients):
    x = coefficients["x"]
    chi, a, b = (coefficients[k] for k in ("chi", "a", "b"))
    scale = mp.power(eps, mp.mpf(2)/3)
    xi = chi/scale
    C = mp.log(x)**2/4-mp.pi**2/12
    z = mp.exp(-eps/2)*x
    raw, _, diagnostics = base.aq_series(eps, z)
    prefactor = mp.power(eps, mp.mpf(1)/6)/(2*mp.sqrt(mp.pi))*mp.exp(-C/eps)
    exact_numerical = prefactor*raw
    approximation = (a*(1+eps/48)*mp.airyai(xi)
                     + mp.power(eps, mp.mpf(4)/3)*b*mp.airyai(xi, 1))
    envelope = (mp.power(1+abs(xi), -mp.mpf(1)/4)
                * mp.exp(-mp.mpf(2)/3*mp.re(mp.power(xi, mp.mpf(3)/2))))
    error = exact_numerical-approximation
    absolute_error = abs(error)
    tail = abs(prefactor)*mp.mpf(diagnostics["tail_bound"])
    return {"eps": eps, "x": x, "chi": chi, "xi": xi,
            "F_direct_series": exact_numerical, "airy_approximation": approximation,
            "complex_error": error, "absolute_error": absolute_error,
            "envelope": envelope, "error_over_envelope": absolute_error/envelope,
            "error_over_eps2_envelope": absolute_error/(eps**2*envelope),
            "transformed_series_tail_bound": tail,
            "series_diagnostics": diagnostics}


def zero_test(base, eps, n):
    result = base.zero(eps, n)
    airy_zero = result["airy_zero"]
    scale = mp.power(eps, mp.mpf(2)/3)
    exact_log = mp.log(4*result["rho"])
    approximation = (-airy_zero*scale-eps/2+airy_zero**2*scale**2/30
                     +(mp.mpf(1)/560-airy_zero**3/525)*eps**2)
    residual = exact_log-approximation
    return {"eps": eps, "n": n, "airy_zero": airy_zero, "rho": result["rho"],
            "log_4rho_direct_series_root": exact_log,
            "log_4rho_approximation": approximation, "residual": residual,
            "residual_over_eps8thirds": residual/mp.power(eps, mp.mpf(8)/3),
            "normalized_root_residual": result["normalized_residual"],
            "iterations": result["iterations"]}


def short(z, digits=15):
    if isinstance(z, mp.mpc) and not z.imag:
        return mp.nstr(z.real, digits)
    return mp.nstr(z, digits)


def main():
    args = parse_args()
    if args.dps < 180:
        raise ValueError("Use at least 180 decimal digits for these cancellation-sensitive tests")
    base, reference_hash = load_reference(args.reference_checker)
    mp.mp.dps = args.dps
    eps_strings = ("0.1", "0.05", "0.025", "0.0125", "0.00625")
    x_specs = (("0.23", "0.23", "0"), ("0.25", "0.25", "0"),
               ("0.27", "0.27", "0"), ("0.24+0.01i", "0.24", "0.01"),
               ("0.24-0.01i", "0.24", "-0.01"),
               ("0.26+0.01i", "0.26", "0.01"),
               ("0.26-0.01i", "0.26", "-0.01"))
    coefficients = {label: fixed_coefficients(mp.mpc(real, imag) if imag != "0" else mp.mpf(real))
                    for label, real, imag in x_specs}
    function_rows = []
    per_eps = []
    previous = {}
    for eps_string in eps_strings:
        eps = mp.mpf(eps_string)
        block = []
        for label, _, _ in x_specs:
            row = function_test(base, eps, coefficients[label])
            row["x_label"] = label
            row["eps_label"] = eps_string
            if label in previous:
                row["observed_order_after_envelope"] = mp.log(
                    previous[label]["error_over_envelope"]/row["error_over_envelope"], 2)
            previous[label] = row
            function_rows.append(row)
            block.append(row)
        worst = max(block, key=lambda row: row["error_over_eps2_envelope"])
        per_eps.append({"eps": eps, "worst_x": worst["x_label"],
                        "max_error_over_eps2_envelope": worst["error_over_eps2_envelope"],
                        "max_absolute_error": max(row["absolute_error"] for row in block)})

    zero_rows = []
    for n in (1, 2, 3):
        previous_zero = None
        for eps_string in eps_strings:
            row = zero_test(base, mp.mpf(eps_string), n)
            row["eps_label"] = eps_string
            if previous_zero is not None:
                row["observed_residual_order"] = mp.log(abs(previous_zero["residual"]/row["residual"]), 2)
            previous_zero = row
            zero_rows.append(row)

    repeats = []
    with mp.workdps(180):
        for label, real, imag in x_specs:
            if "-0.01i" in label:
                continue
            x = mp.mpc(real, imag) if imag != "0" else mp.mpf(real)
            repeated = function_test(base, mp.mpf("0.00625"), fixed_coefficients(x))
            original = next(row for row in function_rows
                            if row["x_label"] == label and row["eps_label"] == "0.00625")
            repeats.append({"item": "F and approximation at eps=0.00625, x="+label,
                            "F_difference": abs(repeated["F_direct_series"]-original["F_direct_series"]),
                            "approximation_difference": abs(repeated["airy_approximation"]-original["airy_approximation"]),
                            "error_ratio_difference": abs(repeated["error_over_eps2_envelope"]-original["error_over_eps2_envelope"])})
        for n in (1, 3):
            repeated = zero_test(base, mp.mpf("0.00625"), n)
            original = next(row for row in zero_rows if row["n"] == n and row["eps_label"] == "0.00625")
            repeats.append({"item": f"log zero n={n}, eps=0.00625",
                            "log_root_difference": abs(repeated["log_4rho_direct_series_root"]-original["log_4rho_direct_series_root"]),
                            "scaled_residual_difference": abs(repeated["residual_over_eps8thirds"]-original["residual_over_eps8thirds"])})

    worst = max(function_rows, key=lambda row: row["error_over_eps2_envelope"])
    report = {"working_precision_digits": args.dps, "repeat_precision_digits": 180,
              "mpmath_version": mp.__version__, "reference_checker_sha256": reference_hash,
              "scope": "Finite samples only; neither a certified neighborhood radius nor a proof of uniform remainder or zero indexing.",
              "branch_convention": "Principal sqrt and atanh; c fractional powers continued from c=1; positive a at x=1/4; principal xi^(3/2) in the envelope.",
              "coefficients": coefficients, "function_tests": function_rows,
              "worst_ratios_by_eps": per_eps,
              "overall_worst": {"eps": worst["eps"], "x": worst["x_label"],
                                "error_over_eps2_envelope": worst["error_over_eps2_envelope"]},
              "log_zero_tests": zero_rows, "precision_repeats": repeats}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"fixed_neighborhood_results.json").write_text(json.dumps(serialize(report), indent=2)+"\n")

    lines = ["FIXED-NEIGHBORHOOD AIRY FORMULA: INDEPENDENT NUMERICAL TESTS",
             f"Working precision: {args.dps} decimal digits; selected 180-digit repeats.",
             "Reference: direct A_q term recurrence in verify_numerics.py (imported without running its tests).",
             "These are finite samples, not a uniform-bound proof or a certified neighborhood radius.",
             "", "Coefficient values: x ; chi ; a ; b"]
    for label, _, _ in x_specs:
        row = coefficients[label]
        lines.append(label+" ; "+" ; ".join(short(row[key], 22) for key in ("chi", "a", "b")))
    lines.extend(("", "Worst sampled bound ratios: eps ; x ; max |F-approx|/(eps^2 E) ; max absolute error"))
    for row in per_eps:
        lines.append(" ; ".join((short(row["eps"]), row["worst_x"],
                                short(row["max_error_over_eps2_envelope"], 18),
                                short(row["max_absolute_error"], 18))))
    lines.extend(("", "Pointwise values: eps ; x ; F ; approximation ; absolute error ; envelope ; |error|/(eps^2 E) ; observed order of |error|/E"))
    for row in function_rows:
        lines.append(" ; ".join((row["eps_label"], row["x_label"], short(row["F_direct_series"], 21),
                                short(row["airy_approximation"], 21), short(row["absolute_error"], 13),
                                short(row["envelope"], 13), short(row["error_over_eps2_envelope"], 13),
                                short(row.get("observed_order_after_envelope", mp.nan), 10))))
    lines.extend(("", "Improved fixed-index log-zero formula:",
                  "L = -a_n eps^(2/3) -eps/2 +a_n^2 eps^(4/3)/30 +(1/560-a_n^3/525)eps^2.",
                  "n ; eps ; rho ; log(4rho) ; L ; residual ; residual/eps^(8/3) ; observed residual order"))
    for row in zero_rows:
        lines.append(" ; ".join((str(row["n"]), row["eps_label"], short(row["rho"], 22),
                                short(row["log_4rho_direct_series_root"], 22),
                                short(row["log_4rho_approximation"], 22), short(row["residual"], 13),
                                short(row["residual_over_eps8thirds"], 15),
                                short(row.get("observed_residual_order", mp.nan), 10))))
    lines.extend(("", "Precision repeats: differences between main precision and 180 digits"))
    for row in repeats:
        lines.append(row["item"]+": "+"; ".join(key+"="+short(value, 10) for key, value in row.items() if key != "item"))
    lines.extend(("", "Overall worst sampled ratio: "+short(worst["error_over_eps2_envelope"], 22)
                  +", at eps="+worst["eps_label"]+", x="+worst["x_label"]+"."))
    (args.output_dir/"fixed_neighborhood_results.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines[:18]))
    print("\nImproved zero residuals: n eps residual/eps^(8/3) observed_order")
    for row in zero_rows:
        print(row["n"],row["eps_label"],short(row["residual_over_eps8thirds"], 15),
              short(row.get("observed_residual_order", mp.nan),10))
    print("\nSaved fixed_neighborhood_results.json and fixed_neighborhood_results.txt")


if __name__ == "__main__":
    main()
