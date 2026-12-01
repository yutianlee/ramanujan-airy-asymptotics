#!/usr/bin/env python3
"""Independent series checks for the Ramanujan A_q manuscript.

Run with Python 3 and mpmath.  Outputs numerical_results.json and .txt next
to this script.  These finite numerical checks do not verify the analytic
proofs or global zero enumeration.  All formulas are evaluated directly
from the series in the supplied baseline manuscript.
"""
from pathlib import Path
import json
from decimal import Decimal
import mpmath as mp

DPS = 220
mp.mp.dps = DPS
OUT = Path(__file__).resolve().parent
CHECKS = []


def tolerance():
    # Thirty guard digits, in addition to the cancellation diagnostic.
    return mp.power(10, -(mp.mp.dps - 30))


def textnum(value, digits=65):
    if isinstance(value, (mp.mpc, complex)):
        return {"real": mp.nstr(mp.re(value), digits),
                "imag": mp.nstr(mp.im(value), digits)}
    return mp.nstr(value, digits)


def normalizer(eps, zeta):
    eta = mp.root(eps, 3)
    L = mp.log(4)
    return (mp.root(eps, 6) / (2 * mp.sqrt(mp.pi)) *
            mp.exp((mp.pi**2 - 3 * L**2) / (12 * eps)
                   - L * zeta / (2 * eta) - eta * zeta**2 / 4))


def aq_series(eps, z):
    """A_q and dA_q/dz by recurrence, with a geometric tail bound.

    The absolute term ratios decrease strictly with k.  Once the next
    ratio is <1, |T_(k+1)|/(1-ratio) bounds the remaining absolute tail.
    Terms and derivative terms are combined using mpmath.fsum.
    """
    q = mp.exp(-eps)
    qnext = q
    qodd = q
    term = mp.mpf(1)
    terms = [term]
    weighted = [mp.mpf(0)]
    running = term
    largest = mp.mpf(1)
    for k in range(1, 20000):
        term *= -z * qodd / (1 - qnext)
        terms.append(term)
        weighted.append(k * term)
        running += term
        largest = max(largest, abs(term))
        qodd *= q * q
        qnext *= q
        rnext = abs(z) * qodd / (1 - qnext)
        if rnext < 1:
            bound = abs(term) * rnext / (1 - rnext)
            if bound < tolerance() * max(1, abs(running)):
                result = mp.fsum(terms)
                derivative = mp.fsum(weighted) / z if z else -q / (1-q)
                lost = mp.log10(largest / abs(result)) if result else mp.inf
                return result, derivative, {"terms": len(terms),
                        "tail_bound": textnum(bound),
                        "largest_term": textnum(largest),
                        "estimated_cancellation_digits": textnum(lost, 12)}
    raise ArithmeticError("A_q series exceeded iteration limit")


def normalized(eps, zeta):
    eta = mp.root(eps, 3)
    z = mp.exp(-eps/2 - eta**2 * zeta) / 4
    aq, derivative, info = aq_series(eps, z)
    N = normalizer(eps, zeta)
    u = N * aq
    du = N * ((-mp.log(4)/(2*eta)-eta*zeta/2)*aq - eta**2*z*derivative)
    info["normalized_tail_bound"] = textnum(abs(N) * mp.mpf(info["tail_bound"]))
    return u, du, info


def correction(zeta):
    return (4*zeta*mp.airyai(zeta) + zeta**2*mp.airyai(zeta, 1)) / 30


def zero(eps, n):
    """Newton iteration in the scaled variable, started at the Airy zero.

    The residual is for the directly summed normalized function, not for
    the asymptotic expansion.  Index n labels the nearby Airy zero; the
    theorem's global enumeration is not assumed numerically proved.
    """
    a = mp.airyaizero(n)
    scale = mp.root(eps, 3)**2
    x = a - a*a*scale/30
    for iteration in range(40):
        value, derivative, info = normalized(eps, x)
        step = value/derivative
        x -= step
        if abs(step) < mp.mpf("1e-105"):
            break
    else:
        raise ArithmeticError("Newton iteration failed to converge")
    residual, _, info = normalized(eps, x)
    if abs(residual) > mp.mpf("1e-95"):
        raise ArithmeticError("Insufficient numerical root residual")
    rho = mp.exp(-eps/2 - scale*x)/4
    approximation = mp.exp(-eps/2-a*scale+a*a*scale**2/30)/4
    left = normalized(eps, x-mp.mpf("0.05"))[0]
    right = normalized(eps, x+mp.mpf("0.05"))[0]
    assert mp.re(left)*mp.re(right) < 0
    return {"n": n, "eps": eps, "airy_zero": a, "zeta": x,
            "rho": rho, "exponential_approximation": approximation,
            "relative_error": abs(rho-approximation)/abs(rho),
            "D": (x-a)/scale, "S": (4*rho-1)/scale,
            "normalized_residual": abs(residual),
            "iterations": iteration+1, "series_diagnostics": info}


def theta_series(p, x):
    """Bilateral theta series, independently summed in both directions."""
    terms = [mp.mpf(1)]
    counts = []
    bounds = []
    for direction in (1, -1):
        term = mp.mpf(1)
        # positive: T_n/T_(n-1)=x*p^(n-1);
        # negative: T_-n/T_-(n-1)=p^n/x.
        ratio = x if direction == 1 else p/x
        running = mp.mpf(1)
        for n in range(1, 20000):
            term *= ratio
            terms.append(term)
            running += term
            ratio *= p
            rnext = abs(ratio)
            if rnext < 1:
                bound = abs(term)*rnext/(1-rnext)
                if bound < tolerance()*max(1, abs(running)):
                    counts.append(n)
                    bounds.append(bound)
                    break
        else:
            raise ArithmeticError("theta series exceeded iteration limit")
    return mp.fsum(terms), {"positive_terms": counts[0],
                           "negative_terms": counts[1],
                           "tail_bound": textnum(sum(bounds))}


def qairy_series(p, y):
    # 1phi1(0;-p;p,-y) = sum p^(n(n-1)/2)*y^n/(p^2;p^2)_n.
    term = mp.mpf(1)
    terms = [term]
    running = term
    pn = mp.mpf(1)
    p2next = p*p
    for n in range(1, 20000):
        term *= y*pn/(1-p2next)
        terms.append(term)
        running += term
        pn *= p
        p2next *= p*p
        rnext = abs(y)*pn/(1-p2next)
        if rnext < 1:
            bound = abs(term)*rnext/(1-rnext)
            if bound < tolerance()*max(1, abs(running)):
                return mp.fsum(terms), {"terms": len(terms),
                                       "tail_bound": textnum(bound)}
    raise ArithmeticError("q-Airy series exceeded iteration limit")


def q_product(q):
    # Direct product; the omitted relative tail is bounded by
    # exp(q^(n+1)/((1-q)*(1-q^(n+1))))-1.
    value = mp.mpf(1)
    power = q
    for n in range(1, 100000):
        value *= 1-power
        power *= q
        log_bound = power/((1-q)*(1-power))
        if log_bound < tolerance():
            return value, n
    raise ArithmeticError("q-product exceeded iteration limit")


def morita_bi(eps, zeta=mp.mpf(1)):
    p = mp.exp(-eps/2)
    eta = mp.root(eps, 3)
    x = -2j*p*mp.exp(eta**2*zeta/2)
    t1, t1info = theta_series(p, x/p)
    t2, t2info = theta_series(p, -x/p)
    a1, a1info = qairy_series(p, -x)
    a2, a2info = qairy_series(p, x)
    product, n = q_product(p*p)
    value = normalizer(eps, zeta)*1j*(t1*a1-t2*a2)/(2*product)
    symmetric = normalizer(eps,zeta)*(t1*a1+t2*a2)/(2*product)
    direct = normalized(eps,zeta)[0]
    return value, {"theta_positive_branch":t1info,
                   "theta_negative_branch":t2info,
                   "qairy_positive_branch":a1info,
                   "qairy_negative_branch":a2info,
                   "product_terms":n,
                   "symmetric_connection_absolute_error":textnum(abs(symmetric-direct))}


def check(label, actual, printed):
    """Check against half a unit in the last printed decimal place."""
    decimal = Decimal(printed)
    allowance = mp.mpf("0.5")*mp.power(10, decimal.as_tuple().exponent)
    difference = abs(actual-mp.mpf(printed))
    passed = bool(difference <= allowance)
    CHECKS.append({"item":label, "printed":printed, "actual":textnum(actual),
                   "absolute_difference":textnum(difference),
                   "rounding_allowance":textnum(allowance), "matches":passed})


def serialize(data):
    if isinstance(data, dict):
        return {key:serialize(val) for key,val in data.items()}
    if isinstance(data, (list,tuple)):
        return [serialize(val) for val in data]
    if isinstance(data, (mp.mpf,mp.mpc)):
        return textnum(data)
    return data


def main():
    epslist = [mp.mpf(x) for x in ("0.2","0.1","0.05","0.025","0.0125")]
    testset = [("-1",mp.mpf(-1)),("0",mp.mpf(0)),("1",mp.mpf(1)),
               ("i",mp.mpc(0,1)),("1+i",mp.mpc(1,1))]
    rates = []
    values = []
    for eps in epslist:
        entries = []
        for label,zeta in testset:
            value,derivative,info = normalized(eps,zeta)
            ai = mp.airyai(zeta)
            ca = correction(zeta)
            scale = mp.root(eps,3)**2
            entries.append({"zeta_label":label,"zeta":zeta,"U":value,
                            "Ai":ai,"correction":ca,"E0":abs(value-ai),
                            "E1":abs(value-ai-scale*ca),
                            "scaled_difference":(value-ai)/scale,
                            "series_diagnostics":info})
        e0=max(item["E0"] for item in entries)
        e1=max(item["E1"] for item in entries)
        row={"eps":eps,"E0":e0,"E1":e1,
             "E0_maximizer":max(entries,key=lambda d:d["E0"])["zeta_label"],
             "E1_maximizer":max(entries,key=lambda d:d["E1"])["zeta_label"]}
        if rates:
            row["p0"]=mp.log(rates[-1]["E0"]/e0,2)
            row["p1"]=mp.log(rates[-1]["E1"]/e1,2)
        rates.append(row)
        values.append({"eps":eps,"points":entries})

    expected_rates=[("2.4605735e-2",None,"2.0498505e-3",None),
                    ("1.5370678e-2","0.67881","1.0443571e-3","0.97290"),
                    ("9.6291810e-3","0.67470","5.3029458e-4","0.97775"),
                    ("6.0431045e-3","0.67212","2.6835729e-4","0.98264"),
                    ("3.7968985e-3","0.67047","1.3541616e-4","0.98676")]
    for row,expected in zip(rates,expected_rates):
        for key,printed in zip(("E0","p0","E1","p1"),expected):
            if printed is not None:check(f"main-rate eps={row['eps']} {key}",row[key],printed)

    expected_ai=[("0.1400811683","0.01400240","0.5130736722","-0.06575300"),
                 ("0.1382662297","0.01380322","0.5211478602","-0.06689933"),
                 ("0.1371410776","0.01362105","0.5263536385","-0.06783956"),
                 ("0.1364434153","0.01346217","0.5296949752","-0.06860808")]
    for row,expected in zip(values,expected_ai):
        points={p["zeta_label"]:p for p in row["points"]}
        for label,actual,printed in zip(("U(1)","scaled(1)","U(-1)","scaled(-1)"),
                 (points["1"]["U"],points["1"]["scaled_difference"],
                  points["-1"]["U"],points["-1"]["scaled_difference"]),expected):
            check(f"Ai-limit eps={row['eps']} {label}",actual,printed)
    points={p["zeta_label"]:p for p in values[-1]["points"]}
    check("complex example real",mp.re(points["i"]["scaled_difference"]),"0.0583836303")
    check("complex example imaginary",mp.im(points["i"]["scaled_difference"]),"0.0395074128")
    check("complex correction real",mp.re(correction(1j)),"0.0567430699")
    check("complex correction imaginary",mp.im(correction(1j)),"0.0409308455")

    zeros=[]
    scaled=[]
    for eps in epslist[1:]:
        first=zero(eps,1)
        second=zero(eps,2)
        zeros.extend((first,second))
        scaled.append({"eps":eps,"D1":first["D"],"D2":second["D"],
                       "S1":first["S"],"S2":second["S"],
                       "G":(second["rho"]-first["rho"])/mp.root(eps,3)**2})
    expected_scaled=[("-0.187753","-0.585687","2.729028","6.304300","0.893818"),
                     ("-0.185733","-0.575051","2.535614","5.280802","0.686297"),
                     ("-0.184444","-0.568367","2.429782","4.755526","0.581436"),
                     ("-0.183627","-0.564168","2.371657","4.466421","0.523691")]
    for row,expected in zip(scaled,expected_scaled):
        for key,printed in zip(("D1","D2","S1","S2","G"),expected):
            check(f"zero-scaled eps={row['eps']} {key}",row[key],printed)
    expected_zeros={
      (1,"0.1"):("0.3969878219","0.3968859734","2.566e-4"),
      (1,"0.05"):("0.3360339315","0.3360122192","6.461e-5"),
      (1,"0.025"):("0.3019358521","0.3019309538","1.622e-5"),
      (2,"0.1"):("0.5895550563","0.5887717785","1.329e-3"),
      (2,"0.05"):("0.4291787718","0.4290364421","3.316e-4"),
      (2,"0.025"):("0.3516479279","0.3516188224","8.277e-5")}
    for row in zeros:
        expected=expected_zeros.get((row["n"],mp.nstr(row["eps"])))
        if expected:
            for key,printed in zip(("rho","exponential_approximation","relative_error"),expected):
                check(f"zero-limit n={row['n']} eps={row['eps']} {key}",row[key],printed)
    a1=mp.airyaizero(1);a2=mp.airyaizero(2)
    for key,actual,printed in zip(("D1","D2","S1","S2","G"),
         (-a1*a1/30,-a2*a2/30,-a1,-a2,(a1-a2)/4),
         ("-0.182225","-0.557044","2.338107","4.087949","0.437461")):
        check("zero-scaled limit "+key,actual,printed)

    bi=[]
    expected_bi=[("1.2790680589","0.20948968"),("1.2516520490","0.20529030"),
                 ("1.2348711896","0.20223561"),("1.2245196566","0.19995675")]
    for eps,expected in zip(epslist[:4],expected_bi):
        value,info=morita_bi(eps)
        error=(value-mp.airybi(1))/mp.root(eps,3)**2
        row={"eps":eps,"normalized_companion":value,"scaled_error":error,
             "diagnostics":info}
        bi.append(row)
        check(f"Bi-limit eps={eps} value",value,expected[0])
        check(f"Bi-limit eps={eps} scaled error",error,expected[1])

    repeats=[]
    with mp.workdps(180):
        for label,zeta in (("-1",mp.mpf(-1)),("1+i",mp.mpc(1,1))):
            repeated=normalized(mp.mpf("0.0125"),zeta)[0]
            original=next(p["U"] for p in values[-1]["points"] if p["zeta_label"]==label)
            repeats.append({"item":"U(0.0125,"+label+")", "difference":abs(repeated-original)})
        for n in (1,2):
            repeated=zero(mp.mpf("0.0125"),n)
            original=next(row for row in zeros if row["n"]==n and mp.nstr(row["eps"],8)=="0.0125")
            repeats.append({"item":f"rho_{n}(0.0125)","difference":abs(repeated["rho"]-original["rho"])})
        repeated,_=morita_bi(mp.mpf("0.025"))
        repeats.append({"item":"Bi companion eps=0.025", "difference":abs(repeated-bi[-1]["normalized_companion"])})

    failures=[item for item in CHECKS if not item["matches"]]
    report={"working_precision_digits":DPS,"repeat_precision_digits":180,
            "scope":"Finite numerical checks only; not proof verification or global zero enumeration.",
            "main_rate":rates,"normalized_values":values,"zeros":zeros,
            "scaled_zeros":scaled,"bi_companion":bi,"precision_repeats":repeats,
            "rounding_checks":CHECKS,"total_rounding_checks":len(CHECKS),
            "failed_rounding_checks":len(failures)}
    (OUT/"numerical_results.json").write_text(json.dumps(serialize(report),indent=2)+"\n")
    lines=["Independent numerical checks for the Ramanujan A_q manuscript",
           "220 decimal digits; selected 180-digit repeats; direct term recurrence.",
           "The checks concern finite samples, not analytic proofs or global zero indexing.",
           "", "Main error table: eps E0 p0 E1 p1"]
    for row in rates:
        lines.append(" ".join(mp.nstr(row.get(key,mp.nan),14) for key in ("eps","E0","p0","E1","p1")))
    lines.extend(("","Positive roots near the first two Airy zeros:","eps n rho zeta relative_error"))
    for row in zeros:
        lines.append(" ".join([mp.nstr(row["eps"],8),str(row["n"]),mp.nstr(row["rho"],24),
                              mp.nstr(row["zeta"],24),mp.nstr(row["relative_error"],12)]))
    lines.extend(("","Scaled zero table: eps D1 D2 S1 S2 G"))
    for row in scaled:
        lines.append(" ".join(mp.nstr(row[key],14) for key in ("eps","D1","D2","S1","S2","G")))
    lines.extend(("","Morita companion: eps value scaled_error symmetric_connection_residual"))
    for row in bi:
        lines.append(" ".join([mp.nstr(row["eps"],8),mp.nstr(row["normalized_companion"],24),
                              mp.nstr(row["scaled_error"],16),row["diagnostics"]["symmetric_connection_absolute_error"]]))
    lines.extend(("","220-versus-180-digit repeats:"))
    for row in repeats:lines.append(row["item"]+": "+mp.nstr(row["difference"],12))
    lines.extend(("",f"Printed numerical entries checked: {len(CHECKS)}; rounding mismatches: {len(failures)}."))
    for row in failures:
        lines.append(row["item"]+": printed "+row["printed"]+"; actual "+str(row["actual"]))
    (OUT/"numerical_results.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":main()
