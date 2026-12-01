#!/usr/bin/env python3
"""Finite numerical checks of the genuine Stieltjes--Wigert edge kernel.

Uses direct A_q series and its first derivative from the accompanying verify_numerics.py.
The tests check constants, signs, diagonal evaluation and asymptotic orders;
they are not proofs of uniform convergence or of an operator limit.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import mpmath as mp

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / 'verify_numerics.py'
spec = importlib.util.spec_from_file_location('ramanujan_reference', REFERENCE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def serial(value):
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if isinstance(value, mp.mpf):
        return mp.nstr(value, 65)
    return value


def airy_kernel(s, t):
    a, ap = mp.airyai(s), mp.airyai(s, 1)
    b, bp = mp.airyai(t), mp.airyai(t, 1)
    if s == t:
        return ap*ap-s*a*a
    return (a*bp-ap*b)/(s-t)


def correction(s, t):
    a, ap = mp.airyai(s), mp.airyai(s, 1)
    b, bp = mp.airyai(t), mp.airyai(t, 1)
    return ((s+t)*ap*bp-(s*s+s*t+t*t)*a*b+4*(a*bp+ap*b))/30


def u_and_v(eps, s):
    eta = mp.root(eps, 3)
    u, up, info = base.normalized(eps, s)
    um, ump, info_m = base.normalized(eps, s-eta)
    gauge = mp.exp(-eta*eta*s/2)
    v = (u-gauge*um)/eta
    vp = (up-gauge*(ump-eta*eta*um/2))/eta
    return u, up, v, vp, [info, info_m]


def scaled_kernel(eps, s, t):
    eta = mp.root(eps, 3)
    qt = mp.exp(-4*mp.pi**2/eps)
    modular_product, _ = base.q_product(qt)
    pref = mp.exp(5*eps/24)/modular_product
    u, up, v, vp, diag = u_and_v(eps, s)
    if s == t:
        value = pref*(up*v-u*vp)
        return value, diag
    ut, upt, vt, vpt, diag_t = u_and_v(eps, t)
    delta = s-t
    ratio = (eta*eta*delta/2)/mp.sinh(eta*eta*delta/2)
    return pref*ratio*(u*vt-ut*v)/delta, diag+diag_t


def weight(eps, u):
    return mp.exp(-mp.log(u)**2/(2*eps))/mp.sqrt(2*mp.pi*eps)


def exact_sw_kernel(eps, u, v):
    q = mp.exp(-eps)
    sq = mp.sqrt(q)
    product, _ = base.q_product(q)
    a, da, _ = base.aq_series(eps, sq*u)
    b, db, _ = base.aq_series(eps, u/sq)
    if u == v:
        quotient = sq*da*b-a*db/sq
    else:
        av, _, _ = base.aq_series(eps, sq*v)
        bv, _, _ = base.aq_series(eps, v/sq)
        quotient = (a*bv-av*b)/(u-v)
    return mp.sqrt(weight(eps,u)*weight(eps,v))*quotient/product


def sw_polynomials(q, u, nmax):
    products = [mp.mpf(1)]
    for k in range(1, nmax+1):
        products.append(products[-1]*(1-q**k))
    out = []
    for n in range(nmax):
        terms = [products[n]/(products[k]*products[n-k])
                 * q**(mp.mpf(k*k)+mp.mpf(k)/2)*(-u)**k
                 for k in range(n+1)]
        out.append((-1)**n*q**(mp.mpf(n)/2+mp.mpf(1)/4)
                   *mp.fsum(terms)/mp.sqrt(products[n]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='recomputed_kernel',
                        help='Directory for new results; defaults to recomputed_kernel.')
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    mp.mp.dps = 220
    eps_values = ('0.1','0.05','0.025','0.0125','0.00625')
    pairs = (('-2','-1'),('0','1'),('1','2'),('-2','-2'),('0','0'),('2','2'))
    rows = []
    for ss,tt in pairs:
        s,t = mp.mpf(ss),mp.mpf(tt)
        leading = airy_kernel(s,t)
        k2 = correction(s,t)
        previous = None
        for es in eps_values:
            eps = mp.mpf(es)
            eta = mp.root(eps,3)
            exact, diagnostics = scaled_kernel(eps,s,t)
            leading_error = exact-leading
            remainder = exact-leading-eta**2*k2
            row = {'eps':eps,'eps_label':es,'s':s,'t':t,'scaled_kernel':exact,
                   'airy_kernel':leading,'correction_coefficient':k2,
                   'leading_error':leading_error,'remainder':remainder,
                   'remainder_over_eps4thirds':remainder/eta**4,
                   'largest_estimated_series_cancellation_digits':max(
                       mp.mpf(d['estimated_cancellation_digits']) for d in diagnostics)}
            if previous is not None:
                row['observed_leading_error_order'] = mp.log(abs(previous['leading_error']/leading_error),2)
                row['observed_corrected_error_order'] = mp.log(abs(previous['remainder']/remainder),2)
            previous = row
            rows.append(row)

    # Independent direct finite orthonormal sum versus the infinite CD formula.
    eps = mp.log(2)
    q = mp.mpf('0.5')
    finite_rows = []
    for us,vs in (('0.2','0.3'),('0.2','0.2')):
        u,v = mp.mpf(us),mp.mpf(vs)
        exact = exact_sw_kernel(eps,u,v)
        pu,pv = sw_polynomials(q,u,80),sw_polynomials(q,v,80)
        weighted = mp.sqrt(weight(eps,u)*weight(eps,v))
        for n in (20,40,80):
            value = weighted*mp.fsum(pu[j]*pv[j] for j in range(n))
            finite_rows.append({'q':q,'u':u,'v':v,'N':n,'finite_sum':value,
                                'infinite_CD':exact,'difference':value-exact,
                                'difference_over_qN':(value-exact)/q**n})

    # Check the change of variables against the positive u-kernel directly.
    mapping_rows = []
    eps = mp.mpf('0.05')
    eta = mp.root(eps,3)
    for ss,tt in (('0','1'),('0','0')):
        s,t = mp.mpf(ss),mp.mpf(tt)
        u,v = mp.exp(-eta**2*s)/4,mp.exp(-eta**2*t)/4
        transformed = eta**2*mp.sqrt(u*v)*exact_sw_kernel(eps,u,v)
        canonical,_ = scaled_kernel(eps,s,t)
        mapping_rows.append({'eps':eps,'s':s,'t':t,'direct_scaled_SW':transformed,
                             'canonical_formula':canonical,'difference':transformed-canonical})

    repeats = []
    with mp.workdps(180):
        for ss,tt in (('-2','-1'),('0','0'),('2','2')):
            eps,s,t = mp.mpf('0.00625'),mp.mpf(ss),mp.mpf(tt)
            repeated,_ = scaled_kernel(eps,s,t)
            original = next(r for r in rows if r['eps_label']=='0.00625' and r['s']==s and r['t']==t)
            repeats.append({'eps':eps,'s':s,'t':t,'precision_repeat_difference':repeated-original['scaled_kernel']})

    report = {'scope':'Finite numerical checks only; no proof of a uniform or operator bound.',
              'working_precision_digits':220,'repeat_precision_digits':180,
              'reference_sha256':hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
              'asymptotic_tests':rows,'finite_polynomial_sum_tests':finite_rows,
              'measure_change_tests':mapping_rows,'precision_repeats':repeats}
    (output_dir/'sw_kernel_results.json').write_text(json.dumps(serial(report),indent=2)+'\n')
    lines = ['GENUINE STIELTJES--WIGERT KERNEL: FINITE NUMERICAL CHECKS',
             '220 decimal digits; selected 180-digit repeats.',
             'Direct A_q series and first derivative; no asymptotic A_q evaluation is used.',
             's t eps : kernel ; (kernel-K_Ai-eta^2*K2)/eta^4 ; observed corrected order']
    for r in rows:
        lines.append(' '.join(mp.nstr(r[k],10) for k in ('s','t','eps'))+' : '
                     +mp.nstr(r['scaled_kernel'],20)+' ; '
                     +mp.nstr(r['remainder_over_eps4thirds'],15)+' ; '
                     +mp.nstr(r.get('observed_corrected_error_order',mp.nan),10))
    lines += ['','Finite orthonormal sums: q u v N ; sum-infinite-CD ; difference/q^N']
    for r in finite_rows:
        lines.append(' '.join(str(r[k]) if k=='N' else mp.nstr(r[k],8) for k in ('q','u','v','N'))
                     +' ; '+mp.nstr(r['difference'],12)+' ; '+mp.nstr(r['difference_over_qN'],15))
    lines += ['','Measure-change checks: '+json.dumps(serial(mapping_rows)),
              'Precision repeats: '+json.dumps(serial(repeats))]
    (output_dir/'sw_kernel_results.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
