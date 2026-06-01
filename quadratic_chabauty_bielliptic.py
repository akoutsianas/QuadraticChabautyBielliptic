r"""
Class implementation of quadratic Chabauty on a genus 2, rank 2 bielliptic curve.

This is a class-based reimplementation of the function `quadratic_chabauty_bielliptic`
from `qc_g2_bielliptic.sage`.

The main entry point is the class `QuadraticChabautyBielliptic`. A typical use is::

    sage: load("quadratic_chabauty_bielliptic.py")
    sage: R.<x> = PolynomialRing(Rationals())
    sage: f = x^6 - 2*x^4 - 7*x^2 + 4
    sage: H = HyperellipticCurve(f)
    sage: QC = QuadraticChabautyBielliptic(H, 7, prec=20)
    sage: rat_points, other_points = QC.solve()

!!NB!!: This file uses Sage preparser syntax (``^`` for powers, ``R.<x> = ...``,
        etc.) and must be loaded/attached from within Sage, not imported as a
        plain Python module.

The curve is `X: y^2 = f(x)` with `f = a_6 x^6 + a_4 x^4 + a_2 x^2 + a_0`,
`a_i \in \ZZ`, and the two associated elliptic curves
`E_1: y^2 = x^3 + a_4 x^2 + a_2 a_6 x + a_0 a_6^2` and
`E_2: y^2 = x^3 + a_2 x^2 + a_0 a_4 x + a_0^2 a_6` should each have rank 1.

See `qc_g2_bielliptic.sage` for the original function, full documentation and
references ([BD18], [Bia20], [BP22], [Kay22], ...).
"""

import itertools

from sage.all import (QQ, ZZ, EllipticCurve, Qp, GF, RR, O,
                      factor, prod, log, gcd, algdep, PolynomialRing,
                      Integer, KodairaSymbol, genus2reduction, magma_free,
                      Integers, exists, LaurentSeriesRing,
                      HyperellipticCurve, NumberField, gp, sage_eval, Set)

class QuadraticChabautyBielliptic:
    r"""
    Quadratic Chabauty on a genus `2`, rank `2` bielliptic curve.

    INPUT:

    - ``H`` -- a hyperelliptic curve  over `\QQ` of the form `y^2 = a_6 x^6 + a_4 x^4 + a_2 x^2 + a_0`,
      `a_i \in \ZZ`. The two elliptic curves
      `E_1: y^2 = x^3 + a_4 x^2 + a_2 a_6 x + a_0 a_6^2` and
      `E_2: y^2 = x^3 + a_2 x^2 + a_0 a_4 x + a_0^2 a_6` should have rank `1`
      over `\QQ` (or, in the case `X = X_0(37)`, over `F = \QQ(i)`).
    - ``p`` -- an odd prime not equal to `3` such that `E_1` and `E_2` have good
      ordinary reduction at `p`.
    - ``Omega`` -- list of the values in `Omega` from [BP22] (w.r.t. minimal
      models for the elliptic curves). If not provided (default ``[]``), a finite
      set containing `Omega` is computed.
    - ``potential_good_primes`` -- bool (default ``True``): if ``True`` and
      ``Omega`` is not provided, use that there is only one contribution at the
      primes of potential good reduction for `H`.
    - ``up_to_auto`` -- bool (default ``False``): if ``True``, points are returned
      up to the automorphisms `(x,y) \mapsto (\pm x, \pm y)`.
    - ``omega_info`` -- bool (default ``False``): if ``True``, the output is
      partitioned according to the elements of `Omega`.
    - ``F`` -- the base field (default ``QQ``); may be `\QQ(i)` for `X_0(37)` [JB2023].
    - ``prec`` -- working `p`-adic precision (default ``50``).
    """

    def __init__(self, H, p, Omega=None, potential_good_primes=True, up_to_auto=False, omega_info=False, F=QQ, prec=50):
        # ---- store parameters / options ----
        self.H = H
        self.f = H.hyperelliptic_polynomials()[0]
        self.p = p
        self.prec = prec
        self.Omega = [] if Omega is None else Omega
        self.potential_good_primes = potential_good_primes
        self.up_to_auto = up_to_auto
        self.omega_info = omega_info
        self.F = F

        # ---- basic curve setup (original lines 988-998) ----
        self.a6 = self.f[6]
        self.a4 = self.f[4]
        self.a2 = self.f[2]
        self.a0 = self.f[0]
        self.E1 = EllipticCurve([0, self.a4, 0, self.a2 * self.a6, self.a0 * self.a6**2])
        self.E2 = EllipticCurve([0, self.a2, 0, self.a0 * self.a4, self.a0**2 * self.a6])

        assert self.E1.has_good_reduction(p) and self.E2.has_good_reduction(p), \
            "p needs to be a prime of good reduction for the given model."
        assert self.E1.is_ordinary(p) and self.E2.is_ordinary(p), \
            "Currently implemented only for ordinary primes (precision analysis is easier)."
        assert p != 3, "p cannot be 3"

        self.K = Qp(p, self.prec)

        # Step 1: minimal models, p-adic heights and the constants alpha_i
        self._setup_heights()

        # Step 2: residue discs and division polynomials
        self._residue_discs()

        # Step 3: the set Omega
        self._compute_omega()

    # ==================================================================
    # Trivial static helpers
    # ==================================================================

    @staticmethod
    def f7(seq):
        r"""
        Remove duplicates from a list while preserving order (unlike ``list(Set())``).

        Code taken from:
        https://stackoverflow.com/questions/480214/how-do-you-remove-duplicates-from-a-list-whilst-preserving-order
        """
        seen = set()
        seen_add = seen.add
        return [x for x in seq if not (x in seen or seen_add(x))]

    @staticmethod
    def smallpol(polynomial):
        r"""
        Return ``True`` if all coefficients of ``polynomial`` are smaller than 1000 in absolute value.
        """
        return all(abs(coef) < 1000 for coef in polynomial.coefficients())

    @staticmethod
    def embeddings(K, p, prec):
        r"""
        The embedding(s) `K = \QQ(\sqrt{D}) \hookrightarrow \QQ_p`.

        Added to the forked repo, JB2023.
        """
        Q = Qp(p, prec)
        OK = K.maximal_order()
        pOK = factor(p * OK)
        if (len(pOK) == 2 and pOK[0][1] == 1):
            R = Q['x']
            r1, r2 = R(K.defining_polynomial()).roots()
            psi1 = K.hom([r1[0]])
            psi2 = K.hom([r2[0]])
            return [psi1, psi2]
        else:
            Fext = Q.extension(K.defining_polynomial(), names='a')
            a = Fext.gen()
            psi = [K.hom([a])]
            return psi

    @staticmethod
    def cyc_padic_height_quad(E, K, P, p):
        r"""
        The cyclotomic `p`-adic height of `P` on the elliptic curve `E`, where `P`
        is defined over the quadratic field `K`.

        Added to the forked repo, JB2023.
        """
        psi1, psi2 = QuadraticChabautyBielliptic.embeddings(K, p, 20)
        m0 = prod(E.tamagawa_numbers())
        K = E.base_field()
        Kdeg = K.degree()
        A = m0 * P
        if A == E(0, 1, 0):
            return 0
        if A[0] in QQ:
            A0 = QQ(A[0])
            deg = 1
        else:
            A0 = A[0]
            deg = 2
        if deg == 2:
            MP = A0.minpoly()
            if MP[0] in ZZ and MP[1] in ZZ and MP[2] in ZZ:
                minpol = MP
            else:
                minpol = (MP[0].denominator()) * MP
                gminpoly = gcd([x for x in minpol.list()])
                if gminpoly == 1:
                    minpol = ZZ['x'](minpol)
                else:
                    minpol = ZZ['x'](minpol / gminpoly)
        else:
            minpol = algdep(A0, deg)
        bP = (minpol[deg]).prime_to_m_part(p)
        calD = bP**(Kdeg / (2 * deg))
        F = Qp(p, 20)
        EF = E.change_ring(QQ).change_ring(F)
        Ep = E.change_ring(QQ).change_ring(GF(p))
        sig = E.change_ring(QQ).padic_sigma(p)
        sigmavals = []
        divpolyvals = []
        if len(factor(p * K)) == 2:
            A1 = EF(psi1(A[0]), psi1(A[1]))
            A2 = EF(psi2(A[0]), psi2(A[1]))
            if A1[0].valuation() < 0:
                m1 = 1
            else:
                m1 = Ep(A1).additive_order()
            if A2[0].valuation() < 0:
                m2 = 1
            else:
                m2 = Ep(A2).additive_order()
            m = max(m1, m2)
            for Q in [A1, A2]:
                P = Q
                Q = m * Q
                val_for_sig = -Q[0] / Q[1]
                sval = sig(val_for_sig)
                if m % 2 == 0:
                    fn = E.change_ring(QQ).division_polynomial(m, two_torsion_multiplicity=1)
                    fnval = fn(P[0], P[1])
                else:
                    fn = E.change_ring(QQ).division_polynomial(m)
                    fnval = fn(P[0])
                sigmavals = sigmavals + [sval.norm()]
                divpolyvals = divpolyvals + [fnval.norm()]
        ord = m * m0
        return ZZ(1) / ZZ(p * ord**2) * (log(prod(sigmavals) / prod(divpolyvals), 0) - m**2 * log(F(calD)))

    @staticmethod
    def adjusted_prec_Log(n, p):
        r"""
        Compute sufficient `t`-adic precision so that the formal group logarithm
        on an elliptic curve returns correct results modulo `p^n`.
        For `n \le p^p - p`, uses the proof of [Proposition 3.11, BBCF+19].
        """
        if n <= p**p - p:
            M = n
            r = n
            while r % p != 0:
                r += 1
            if r - r.valuation(p) < n:
                M = r + 1
        else:
            M = n
            while M - RR(log(M) / log(p)).floor() < n:
                M += 1
            # m - ord_p(m) >= m - (log_p(m)).floor()
            # the RHS is increasing as (log_p(m+1)).floor() <= (log_p(m)).floor() + 1
            # so it suffices to find the smallest M for which M - (log_p(M)).floor() >= n.
        return M

    @staticmethod
    def Dpol(pol, E):
        r"""
        Given an elliptic curve ``E`` and a polynomial ``pol`` in x or x,y,
        return the image of ``pol`` under the invariant derivation dual to
        `dx/(2y + E.a_1 x + E.a_3)`, together with ``pol`` itself viewed as a
        polynomial in x, y.
        """
        R = PolynomialRing(pol.base_ring(), names=('x', 'y'))
        x, y = R.gens()
        pol = R(pol)
        f = x**3 + E.a2() * x**2 + E.a4() * x + E.a6()
        return (pol.derivative(x) * (2 * y + E.a1() * x + E.a3())
                + pol.derivative(y) * (f.derivative(x) - E.a1() * y), pol)

    # ------------------------------------------------------------------
    # Maps X -> E_1, X -> E_2 (from the [BD18] code)
    # ------------------------------------------------------------------

    @staticmethod
    def X_to_E1map(Xpt, E1, a6):
        if Xpt[2] == 0 or Xpt == 'inf+' or Xpt == 'inf-':
            return E1(0, 1, 0)
        else:
            x, y, _ = Xpt
            return E1(a6 * x**2, a6 * y)

    @staticmethod
    def X_to_E2map(Xpt, E2, a0, a6):
        if Xpt[2] == 0:
            return E2(0, a0 * a6.sqrt())
        elif Xpt == 'inf+' or Xpt == 'inf-':
            # only for curves over Q
            sqr = a6.sqrt()
            if (sqr > 0 and Xpt == 'inf+') or (sqr < 0 and Xpt == 'inf-'):
                return E2(0, sqr * a0)
            else:
                return E2(0, -sqr * a0)
        else:
            x, y, _ = Xpt
            if x != 0:
                return E2(a0 * x**(-2), a0 * y * x**(-3))
            else:
                return E2(0, 1, 0)

    @staticmethod
    def param_f1(x, y, a6):
        r"""
        Return the coordinates of `f_1(z)` in terms of the local coordinate with
        respect to which `z = (x, y)`.
        """
        return a6 * x**2, a6 * y

    @staticmethod
    def param_f2(x, y, a0):
        r"""
        Return the coordinates of `f_2(z)` in terms of the local coordinate with
        respect to which `z = (x, y)`.
        """
        return a0 * x**(-2), a0 * y * x**(-3)

    # ------------------------------------------------------------------
    # Lifting points and local coordinates
    # ------------------------------------------------------------------

    @staticmethod
    def Q_lift(CK, Q, p):
        r"""
        Compute a point lifting a given affine point over `\GF p`.

        INPUT:

        - ``CK`` -- a hyperelliptic curve over `\QQ_p`, given by `y^2 = f(x)`,
          with good reduction at `p`.
        - ``Q`` -- a point in `CK(\GF p)`.
        - ``p`` -- the prime of the first two input items.

        OUTPUT: the point `P` on ``CK`` lifting `Q` with `x(P) \in \ZZ`,
        `0 \le x(P) \le p-1` if `y(Q) \neq 0`, and `y(P) = 0` if `y(Q) = 0`.
        """
        pol1, pol2 = CK.hyperelliptic_polynomials()
        assert pol2 == 0, "Need CK in the form y^2 = f(x)"
        xQ = Integers()(Q[0])
        yQ = Integers()(Q[1])
        if yQ == 0:
            r = pol1.roots()
            Q_lift = CK(exists(r, lambda a: (Integers()(a[0]) - xQ) % p == 0)[1][0], 0)
        else:
            K = CK.base_ring()
            xQ = K(xQ)
            lifts = CK.lift_x(xQ, all=True)
            for i in range(len(lifts)):
                if (Integers()(lifts[i][1]) - yQ) % p == 0:
                    Q_lift = lifts[i]
        return Q_lift

    @staticmethod
    def local_coordinates_at_infinity_g2_even(H, prec=20, name='t'):
        r"""
        Return local coordinates at one of the points at infinity on `H`, given by
        `y^2 = f(x)` where `\deg f` is even.
        """
        pols = H.hyperelliptic_polynomials()
        assert pols[1] == 0, "Need H in the form y^2 = f(x)"
        pol = pols[0]
        K = LaurentSeriesRing(H.base_ring(), name, prec + 2)
        t = K.gen()
        x = t**(-1)
        y = (pol(x))**(QQ(1) / 2)
        return x + O(t**(prec + 2)), y + O(t**(prec + 2))

    # ------------------------------------------------------------------
    # Integral of the second kind on an elliptic curve
    # ------------------------------------------------------------------

    @staticmethod
    def int_w1_b(E, P, p, m, prec, fm=False, Dfm=False):
        r"""
        Given an elliptic curve ``E`` (over `\QQ` or `\QQ_p`) and a non-torsion
        point ``P`` in `E(\QQ_p)`, return the integral of
        `x\, dx/(2y + E.a_1 x + E.a_3)` from a tangential base point at infinity
        to ``P``.

        This does not use Coleman integration, only transformation properties
        under the group law and formal group integrals; ``p`` need not be of good
        reduction.

        INPUT:

        - ``E`` -- an elliptic curve over `\QQ` or `\QQ_p`.
        - ``P`` -- a point on ``E`` over `\QQ_p`.
        - ``p`` -- the prime of the first two input items.
        - ``m`` -- an integer such that `mP` lies in the formal group at `p`.
        - ``prec`` -- the desired absolute precision of the output.
        - ``fm`` -- the `m`-th division polynomial for ``E`` or ``False``.
        - ``Dfm`` -- the image of ``fm`` under the invariant derivation, or ``False``.
        """
        if fm == False:
            if m % 2 == 1:
                fm = E.division_polynomial(m)
            else:
                fm = E.division_polynomial(m, two_torsion_multiplicity=1)
        else:
            R = PolynomialRing(fm.base_ring(), names=('x', 'y'))
            fm = R(fm)
        if Dfm == False:
            Dfm, fm = QuadraticChabautyBielliptic.Dpol(fm, E)
        else:
            R = PolynomialRing(fm.base_ring(), names=('x', 'y'))
            Dfm = R(Dfm)
        fmP = fm(P[0], P[1])
        DfmP = Dfm(P[0], P[1])
        mP = m * P
        tmP = -mP[0] / mP[1]
        assert tmP % p == 0, "mP is not in the formal group."
        Ef = E.formal_group()
        des_prec = prec + m.valuation(p)
        adj_prec = QuadraticChabautyBielliptic.adjusted_prec_Log(des_prec, p)
        xinf = Ef.x(prec=adj_prec)
        omegainf = Ef.differential(prec=adj_prec + 2)
        omega1 = xinf * omegainf
        t = omega1.parent().gens()[0]
        intmP = (omega1.integral() + t**(-1)).power_series().truncate()(tmP) - tmP**(-1) + E.a1() / 2
        # note: E.a1()/2 is the constant of integration that makes the integral odd.
        out = 1 / m * (intmP + 1 / m * DfmP / fmP) + O(p**prec)
        prec_rel = out.precision_relative()
        return Qp(p, prec_rel)(out)

    # ------------------------------------------------------------------
    # Local height machinery (from [Bia20] / modified Sage builtins)
    # ------------------------------------------------------------------

    @staticmethod
    def has_potential_good_reduction(H, p):
        r"""
        Return ``True`` if ``H`` has potential good reduction at ``p`` and
        ``False`` otherwise.

        INPUT:

        - ``H`` -- a hyperelliptic curve over `\QQ` of genus `2`.
        - ``p`` -- a prime.
        """
        pol_0, pol_1 = H.hyperelliptic_polynomials()
        R = genus2reduction(pol_1, pol_0)
        try:
            if '(I)' in R.local_data[p]:
                return True
            else:
                return False
        except KeyError:
            return True

    @staticmethod
    def non_archimedean_local_height(P, v, p, prec, weighted=False, is_minimal=None):
        r"""
        Return the local `p`-adic height of `P` at the place `v`.

        This is a modified version of the built-in ``non_archimedean_local_height``:
        the symbolic (or real) logarithm is replaced by the `p`-adic logarithm.

        INPUT:

        - ``P`` -- a point on an elliptic curve over a number field `K`.
        - ``v`` -- a non-archimedean place of `K` or ``None``.
        - ``p`` -- an odd prime.
        - ``prec`` -- integer; the precision of the computation.
        - ``weighted`` -- bool; if ``False`` (default), the height is normalised
          to be invariant under extension of `K`.

        OUTPUT:

        A `p`-adic number: the `v`-adic component of the `p`-adic height of `P`
        if `v` is a place; the sum of the components away from `p` if `v` is ``None``.
        """
        # Note: the following is not checked in the original Sage code, but it is
        # assumed in some places.
        assert P.curve().integral_model() == P.curve(), \
            "You need to input a point wrt to an integral model."

        if v is None:
            D = P.curve().discriminant()
            K = P.curve().base_ring()
            nalh = QuadraticChabautyBielliptic.non_archimedean_local_height
            if K is QQ:
                factorD = D.factor()
                if P[0] == 0:
                    c = 1
                else:
                    c = P[0].denominator()
                # The last sum is for bad primes that divide c where
                # the model is not minimal.
                h = (log(Qp(p, prec)(c))
                     + sum(nalh(P, q, p, prec, weighted=True, is_minimal=(e < 12))
                           for q, e in factorD if not q.divides(c))
                     + sum(nalh(P, q, p, prec, weighted=True)
                           - c.valuation(q) * log(Qp(p, prec)(q))
                           for q, e in factorD if e >= 12 and q.divides(c)))
            else:
                factorD = K.factor(D)
                if P[0] == 0:
                    c = K.ideal(1)
                else:
                    c = K.ideal(P[0]).denominator()
                # The last sum is for bad primes that divide c where
                # the model is not minimal.
                h = (log(Qp(p, prec)(c.norm()))
                     + sum(nalh(P, v, p, prec, weighted=True, is_minimal=(e < 12))
                           for v, e in factorD if not v.divides(c))
                     + sum(nalh(P, v, p, prec, weighted=True)
                           - c.valuation(v) * log(Qp(p, prec)(v.norm()))
                           for v, e in factorD if e >= 12 and v.divides(c)))
                if not weighted:
                    h /= K.degree()
            return h

        if is_minimal:
            E = P.curve()
            offset = ZZ.zero()
            Pmin = P
        else:
            E = P.curve().local_minimal_model(v)
            Pmin = P.curve().isomorphism_to(E)(P)
            # Silverman's normalization is not invariant under change of model,
            # but it all cancels out in the global height.
            offset = (P.curve().discriminant() / E.discriminant()).valuation(v)

        a1, a2, a3, a4, a6 = E.a_invariants()
        b2, b4, b6, b8 = E.b_invariants()
        c4 = E.c4()
        x, y = Pmin.xy()
        D = E.discriminant()
        N = D.valuation(v)
        A = (3 * x**2 + 2 * a2 * x + a4 - a1 * y).valuation(v)
        B = (2 * y + a1 * x + a3).valuation(v)
        C = (3 * x**4 + b2 * x**3 + 3 * b4 * x**2 + 3 * b6 * x + b8).valuation(v)
        if A <= 0 or B <= 0:  # good reduction
            r = max(0, -x.valuation(v))
        elif c4.valuation(v) == 0:  # multiplicative reduction
            n = min(B, N / 2)
            r = -n * (N - n) / N
        elif C >= 3 * B:  # additive reduction of type IV or IV*
            r = -2 * B / 3
        else:  # additive reduction of type III, III*, or I*M
            r = -C / 4
        r -= offset / 6
        if not r:
            return Qp(p, prec)(0)
        else:
            if E.base_ring() is QQ:
                Nv = Integer(v)
            else:
                Nv = v.norm()
                if not weighted:
                    r = r / (v.ramification_index() * v.residue_class_degree())
            return r * log(Qp(p, prec)(Nv))

    @staticmethod
    def local_heights_at_bad_primes_new(E, Enonmin, K):
        r"""
        Compute the set of primes `q` at which `W_q` is larger than `\{0\}` for
        ``Enonmin`` and `W_q` for such primes (up to a translation). See Lemma 6.4
        of [Bia20].

        INPUT:

        - ``E`` -- a minimal model for ``Enonmin`` over `\QQ`.
        - ``Enonmin`` -- an integral model for an elliptic curve over `\QQ`.
        - ``K`` -- a `p`-adic field, where ``Enonmin`` has good reduction at `p`.

        OUTPUT: a tuple ``(L, W)`` where ``L`` lists the primes `q \neq p` at
        which the local heights on `q`-adically integral points can be nonzero,
        and ``W[i]`` is `W_{L[i]} - 1/6 \log|\Delta_{Enonmin}/\Delta_E|_q`.
        """
        assert E == E.integral_model(), "E should be given by an integral model"
        bad_primes = E.base_ring()(E.discriminant()).support()
        delta = Enonmin.discriminant() / E.discriminant()
        factors_delta = [f[0] for f in delta.factor()]
        W = []
        bad_primes_new = []
        for q in bad_primes:
            if E.tamagawa_number(q) == 1:
                continue
            bad_primes_new.append(q)
            ks = E.kodaira_symbol(q)
            if E.has_additive_reduction(q):
                if ks == KodairaSymbol(3):  # III
                    W.append([-1/2 * (K(q)).log()])
                elif ks == KodairaSymbol(4):  # IV
                    W.append([-2/3 * K(q).log()])
                elif ks == KodairaSymbol(-1):  # I0*
                    W.append([-K(q).log()])
                elif ks == KodairaSymbol(-4):  # IV*
                    W.append([-(4/3) * K(q).log()])
                elif ks == KodairaSymbol(-3):  # III*
                    W.append([-(3/2) * K(q).log()])
                else:  # Im*
                    if E.tamagawa_number(q) == 2:
                        W.append([-K(q).log()])
                    else:
                        n = Integer(-5)
                        while ks != KodairaSymbol(n):
                            n = n - 1
                        m = -n - 4
                        W.append([-K(q).log(), -(m + 4)/4 * K(q).log()])
            else:  # multiplicative
                n = Integer(5)
                while ks != KodairaSymbol(n):
                    n = n + 1
                m = n - 4
                if E.tamagawa_number(q) == 2:
                    W.append([-m/4 * K(q).log()])
                else:
                    W.append([-i * (m - i)/m * (K(q)).log() for i in range(1, (m/2).floor() + 1)])

        for j in range(len(W)):
            q = bad_primes_new[j]
            if q == 2:
                if E.has_split_multiplicative_reduction(q):
                    continue
            W[j] = [0] + W[j]
            if delta.valuation(q) > 0:
                W[j] = QuadraticChabautyBielliptic.f7(
                    W[j] + [2 * k * K(q).log() for k in range(1, ZZ(delta.valuation(q)/12) + 1)])

        bad_primes_new_new = bad_primes_new
        for q in factors_delta:
            if q not in bad_primes_new:
                if (q == 2 and E.Np(2) == 1) or (q == 3 and E.Np(3) == 1):
                    W.append([2 * k * K(q).log() for k in range(1, ZZ(delta.valuation(q)/12) + 1)])
                else:
                    W.append([2 * k * K(q).log() for k in range(0, ZZ(delta.valuation(q)/12) + 1)])
                bad_primes_new_new.append(q)
        return bad_primes_new_new, W

    # ------------------------------------------------------------------
    # The set Omega
    # ------------------------------------------------------------------

    def _omega_set(self):
        r"""
        Compute a finite set containing `Omega` (original lines 800-904).

        Uses ``self.f``, ``self.p``, ``self.prec``, the elliptic curves
        ``self.E1``/``self.E2`` and their minimal models ``self.E1m``/``self.E2m``,
        and ``self.potential_good_primes``.

        OUTPUT: a list of `p`-adic numbers.
        """
        f = self.f
        p = self.p
        a0 = self.a0
        a6 = self.a6
        H = self.H
        E1 = self.E1
        E2 = self.E2
        E1min = self.E1m
        E2min = self.E2m
        K = Qp(p, self.prec)

        bad_primes_1, W1 = self.local_heights_at_bad_primes_new(E1min, E1, K)
        bad_primes_2, W2 = self.local_heights_at_bad_primes_new(E2min, E2, K)
        bad_primes_3 = self.f7(ZZ(a0).prime_factors() + ZZ(a6).prime_factors())
        bad_primes = self.f7(bad_primes_1 + bad_primes_2 + bad_primes_3)
        Wqprimelist = []
        for q in bad_primes:
            if self.potential_good_primes == True:
                if self.has_potential_good_reduction(H, q) == True:
                    # check for the existence of a point (KF2025)
                    instring = ("R<x>:=PolynomialRing(Rationals());X:=HyperellipticCurve("
                                + str(f) + ");IsLocallySolvable(X," + str(q) + ");")
                    haspoint = magma_free(instring)
                    if haspoint[0:4] == 'true':
                        phi1 = E1.isomorphism_to(E1min)
                        phi2 = E2.isomorphism_to(E2min)
                        Hq = H.change_ring(Qp(q, self.prec))
                        for xq in ([Integer(i) for i in range(1, q + 1)]
                                   + [q**(-1), q**(-2), q**(-3), q**(-4)]):
                            try:
                                Pq = Hq.lift_x(xq)
                                f1Pq = self.X_to_E1map(Pq, E1.change_ring(Qp(q, self.prec)), a6)
                                f2Pq = self.X_to_E2map(Pq, E2.change_ring(Qp(q, self.prec)), a0, a6)
                                break
                            except ValueError:
                                pass
                        try:
                            lambdaqf1P_min = self.non_archimedean_local_height(phi1(f1Pq), q, p, self.prec, is_minimal=True)
                            lambdaqf2P_min = self.non_archimedean_local_height(phi2(f2Pq), q, p, self.prec, is_minimal=True)
                            Wqprime = [-lambdaqf1P_min + lambdaqf2P_min - 2 * (Pq[0].valuation(q)) * log(K(q))]
                            Wqprimelist.append(Wqprime)
                            continue
                        except TypeError:
                            pass

            if q in bad_primes_1:
                WE1q = W1[bad_primes_1.index(q)]
            else:
                if q == 2 and E1.Np(2) == 1:
                    WE1q = []
                elif q == 3 and E1.Np(3) == 1:
                    WE1q = []
                elif q == 2 and E1.has_split_multiplicative_reduction(2) == True and E1.kodaira_symbol(2) == KodairaSymbol(5):
                    WE1q = []
                else:
                    WE1q = [0]
            if q in bad_primes_2:
                WE2q = W2[bad_primes_2.index(q)]
            else:
                if q == 2 and E2.Np(2) == 1:
                    WE2q = []
                elif q == 3 and E2.Np(3) == 1:
                    WE2q = []
                elif q == 2 and E2.has_split_multiplicative_reduction(2) == True and E2.kodaira_symbol(2) == KodairaSymbol(5):
                    WE2q = []
                else:
                    WE2q = [0]

            evenq = [2 * i for i in range(((-(a6).valuation(q)) / 2).ceil(), ((a0).valuation(q) / 2).floor() + 1)]
            W1W2evenq = [WE1q, WE2q, evenq]
            Wqprime = self.f7(
                [-w1 - a0.valuation(q) * log(K(q)) + O(p**self.prec) for w1 in WE1q]
                + [-w1w2n[0] + w1w2n[1] - w1w2n[2] * log(K(q)) + O(p**self.prec)
                   for w1w2n in itertools.product(*W1W2evenq)]
                + [w2 + a6.valuation(q) * log(K(q)) + O(p**self.prec) for w2 in WE2q])
            Wqprimelist.append(Wqprime)

        Wlist = list(itertools.product(*Wqprimelist))
        Omega = []
        for i in Wlist:
            Omega.append(sum(list(i)))
        Omega = self.f7(Omega)
        return Omega

    def _compute_omega(self):
        r"""
        Set ``self.Omega`` and ``self.size_Omega`` (original lines 1125-1132).

        If ``self.Omega`` is empty, a finite set containing `Omega` is computed
        and its size is printed.
        """
        if self.Omega == []:
            self.Omega = self._omega_set()
            self.size_Omega = len(self.Omega)
            print("Number of elements in Omega =", self.size_Omega)
        else:
            self.size_Omega = len(self.Omega)

    # ==================================================================
    # Step 1: minimal models, p-adic heights and the constants alpha_i
    # ==================================================================

    def _setup_heights(self):
        r"""
        Compute minimal models of `E_1, E_2`, the `p`-adic heights of the
        generators, the formal-group logarithms and the constants
        ``self.alpha1``, ``self.alpha2`` (original lines 1000-1097).

        Besides ``alpha1``/``alpha2`` this also sets the auxiliary constants used
        by the later steps: ``E1m``/``E2m``, ``delta1``/``delta2``,
        ``HK``, ``E1K``/``E2K``, ``E1p``/``E2p``, ``m1``/``m2``,
        ``sigma1``/``sigma2``, ``c1``/``c2`` and ``Log1``/``Log2``.

        NB: heights are computed with respect to *minimal* models, due to a bug
        in Sage for heights on non-minimal models.
        """
        p = self.p
        K = self.K
        S = self.F
        E1 = self.E1
        E2 = self.E2
        H = self.H

        # minimal models and isomorphisms to/from them
        E1m = E1.minimal_model()
        E2m = E2.minimal_model()
        self.E1m = E1m
        self.E2m = E2m
        self.delta1 = E1.discriminant() / E1m.discriminant()
        self.delta2 = E2.discriminant() / E2m.discriminant()

        E1mS = E1m.change_ring(S)
        E2mS = E2m.change_ring(S)
        P1m = E1mS.gens()[0]
        P2m = E2mS.gens()[0]
        E1S = E1.change_ring(S)
        E2S = E2.change_ring(S)
        psi1 = E1mS.isomorphism_to(E1S)
        psi2 = E2mS.isomorphism_to(E2S)
        D = S.discriminant()
        if D != 1:
            hP1 = self.cyc_padic_height_quad(E1mS, S, P1m, p)
            hP2 = self.cyc_padic_height_quad(E2mS, S, P2m, p)
        else:
            hP1 = E1mS.padic_height(p, self.prec)(P1m)
            hP2 = E2mS.padic_height(p, self.prec)(P2m)
        P1 = psi1(P1m)
        P2 = psi2(P2m)

        # base changes
        self.HK = H.change_ring(K)
        E1K = E1.change_ring(K)
        E2K = E2.change_ring(K)
        self.E1K = E1K
        self.E2K = E2K
        E1p = E1.change_ring(GF(p))
        E2p = E2.change_ring(GF(p))
        self.E1p = E1p
        self.E2p = E2p
        m1 = E1p.abelian_group().exponent()
        m2 = E2p.abelian_group().exponent()
        self.m1 = m1
        self.m2 = m2

        # p-adic E2, sigma and the constants c1, c2
        E2_p_1 = E1.padic_E2(p, self.prec + p.valuation(3), check_hypotheses=False)
        E2_p_2 = E2.padic_E2(p, self.prec + p.valuation(3), check_hypotheses=False)
        try:
            sigma1 = E1.padic_sigma(p, self.prec, E2=E2_p_1).truncate()
        except ValueError:
            E2_p_1 = E1.padic_E2(p, self.prec + p.valuation(3) + 5, check_hypotheses=False)
            sigma1 = E1.padic_sigma(p, self.prec, E2=E2_p_1).truncate()
        try:
            sigma2 = E2.padic_sigma(p, self.prec, E2=E2_p_2).truncate()
        except ValueError:
            E2_p_2 = E2.padic_E2(p, self.prec + p.valuation(3) + 5, check_hypotheses=False)
            sigma2 = E2.padic_sigma(p, self.prec, E2=E2_p_2).truncate()
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        self.c1 = (E1.a1()**2 + 4 * E1.a2() - E2_p_1) / 12
        self.c2 = (E2.a1()**2 + 4 * E2.a2() - E2_p_2) / 12

        # formal group logarithms
        Log_prec = self.adjusted_prec_Log(self.prec + max([m1.valuation(p), m2.valuation(p)]), p)
        Log1 = E1.formal_group().log(prec=Log_prec).truncate()
        Log2 = E2.formal_group().log(prec=Log_prec).truncate()
        self.Log1 = Log1
        self.Log2 = Log2

        # logarithms of the generators
        if D != 1:
            frakp = factor(p * S)
            frakp0 = frakp[0][0]
            ordP1 = P1.reduction(frakp0).order()
        else:
            ordP1 = E1p(P1).order()
        mP1 = ordP1 * P1
        if D != 1:
            ordP2 = P2.reduction(frakp0).order()
        else:
            ordP2 = E2p(P2).order()
        mP2 = ordP2 * P2
        if D != 1:
            # fix an embedding S_frakp0 into Qp
            emb2, emb1 = self.embeddings(S, p, self.prec)
            Log1P1 = 1 / ordP1 * Log1(K(-emb1(mP1[0] / mP1[1]))) + O(p**self.prec)
            Log2P2 = 1 / ordP2 * Log2(K(-emb1(mP2[0] / mP2[1]))) + O(p**self.prec)
        else:
            Log1P1 = 1 / ordP1 * Log1(K(-(mP1[0] / mP1[1]))) + O(p**self.prec)
            Log2P2 = 1 / ordP2 * Log2(K(-(mP2[0] / mP2[1]))) + O(p**self.prec)

        Log1P1 = Qp(p, self.prec - Log1P1.valuation())(Log1P1)
        Log2P2 = Qp(p, self.prec - Log2P2.valuation())(Log2P2)

        # the constants alpha1, alpha2
        if D != 1:
            self.alpha1 = -p * hP1 / Log1P1**2
            self.alpha2 = -p * hP2 / Log2P2**2
        else:
            self.alpha1 = hP1 / Log1P1**2
            self.alpha2 = hP2 / Log2P2**2

    # ==================================================================
    # Step 2: residue discs and division polynomials
    # ==================================================================

    def _residue_discs(self):
        r"""
        Compute the residue discs to examine and the division polynomials used in
        the height computations (original lines 1099-1123).

        The residue discs are the points of `H(\GF p)`, modded out by the
        automorphisms `(x,y) \mapsto (\pm x, \pm y)` (and with the point at
        infinity `(0:1:0)` removed when `a_6` is not a square mod `p`).

        Sets ``self.discs`` and the division polynomials ``self.fm1``/``self.Dfm1``,
        ``self.fm2``/``self.Dfm2``.
        """
        p = self.p
        a6 = self.a6
        E1 = self.E1
        E2 = self.E2
        m1 = self.m1
        m2 = self.m2

        Hp = self.H.change_ring(GF(p))
        discs = Hp.points()[:]
        if GF(p)(a6).is_square() == False:
            # Sage >= 10.x: the points at infinity are (1:+-1:0). When a6 is a
            # non-square they are not GF(p)-rational, hence not in Hp.points(),
            # so this loop is typically empty; it mirrors the original intent of
            # dropping the disc(s) at infinity.
            for Pinf in Hp.points_at_infinity():
                if Pinf in discs:
                    discs.remove(Pinf)
        # mod out by the automorphisms (x,y) -> (+-x, +-y)
        discs_new = []
        for P in discs:
            if (Hp(P[0], -P[1], P[2]) in discs_new
                    or Hp(-P[0], P[1], P[2]) in discs_new
                    or Hp(-P[0], -P[1], P[2]) in discs_new):
                continue
            discs_new.append(P)
        self.discs = discs_new

        if m1 % 2 != 0:
            fm1 = E1.division_polynomial(m1)
        else:
            fm1 = E1.division_polynomial(m1, two_torsion_multiplicity=1)
        self.Dfm1, self.fm1 = self.Dpol(fm1, E1)

        if m2 % 2 != 0:
            fm2 = E2.division_polynomial(m2)
        else:
            fm2 = E2.division_polynomial(m2, two_torsion_multiplicity=1)
        self.Dfm2, self.fm2 = self.Dpol(fm2, E2)

    # ==================================================================
    # Step 4: the quadratic Chabauty function rho on a residue disc
    # ==================================================================

    def _rho_for_disc(self, P):
        r"""
        Compute the quadratic Chabauty function ``rho`` on the residue disc of the
        mod-`p` point ``P`` (original lines 1136-1272).

        OUTPUT: a tuple ``(rho, Q, xx, yy, t)`` where ``rho`` is the power series
        of the QC function on the disc, ``Q`` is the chosen point of `H(\QQ_p)`
        in the disc (or the point at infinity), ``xx``, ``yy`` are the local
        coordinates on `H` at ``Q``, and ``t`` is the disc parameter.
        """
        p = self.p
        K = self.K
        a0 = self.a0
        a6 = self.a6
        E1 = self.E1
        E2 = self.E2
        E1K = self.E1K
        E2K = self.E2K
        m1 = self.m1
        m2 = self.m2
        HK = self.HK

        if P[2] != 0:
            Q = self.Q_lift(HK, P, p)
            f1 = self.X_to_E1map(Q, E1K, a6)
            f2 = self.X_to_E2map(Q, E2K, a0, a6)
            xx, yy = HK.local_coord(Q, prec=self.prec)
        else:
            # Sage >= 10.x: even-degree models use weighted projective coords;
            # the point at infinity is (1:+-1:0), not (0:1:0). Any infinity point
            # works here since the X_to_E* maps only test that the third
            # coordinate vanishes.
            Q = HK.points_at_infinity()[0]
            f1 = self.X_to_E1map(Q, E1K, a6)
            if a6.is_square() == False:
                f2 = self.X_to_E2map(Q, E2K, a0, K(a6))
            else:
                f2 = self.X_to_E2map(Q, E2K, a0, a6)
            xx, yy = self.local_coordinates_at_infinity_g2_even(HK, prec=self.prec)

        # ---- constants attached to f1 ----
        if f1[2] == 0:
            Logf1 = 0
            int_w1_b_f1 = 0
            hf1 = 0
        elif m1 * f1 == E1K(0, 1, 0):
            Logf1 = 0
            if not hasattr(self, '_H1K'):
                self._H1K = HyperellipticCurve(E1K.hyperelliptic_polynomials()[0])
            int_w1_b_f1 = self._H1K.coleman_integrals_on_basis(self._H1K(-f1), self._H1K(f1))[1] * (QQ(1)/2)
            if f1[1] != 0:
                f1alg_x = QQ(f1[0])
                try:
                    f1alg = E1.lift_x(f1alg_x)
                except ValueError:
                    polE1 = E1.defining_polynomial()
                    x1, y1, z1 = polE1.parent().gens()
                    polval = polE1(f1alg_x, y1, 1)
                    Rx = PolynomialRing(QQ, "x")
                    xv = Rx.gen()
                    L = NumberField(polval[0, 0, 0] + xv**2 * polval[0, 2, 0], names=('f1alg_y',))
                    E1L = E1.change_ring(L)
                    f1alg = E1L.lift_x(f1alg_x)
                hf1 = -self.non_archimedean_local_height(f1alg, None, p, self.prec)
            else:
                hf1 = QQ(1)/2 * log(K(3 * f1[0]**2 + 2 * E1.a2() * f1[0] + E1.a4()))  # [BBM16, Lemma 4.1]
        else:
            mf1 = m1 * f1
            Logf1 = 1/m1 * self.Log1(-K(mf1[0]/mf1[1]))
            int_w1_b_f1 = self.int_w1_b(E1, f1, p, m1, self.prec, fm=self.fm1, Dfm=self.Dfm1)
            hf1 = -2/m1**2 * log(self.sigma1(-mf1[0]/mf1[1]) / self.fm1(f1[0], f1[1]))

        # ---- constants attached to f2 ----
        if f2[2] == 0:
            Logf2 = 0
            int_w1_b_f2 = 0
            hf2 = 0
        elif m2 * f2 == E2K(0, 1, 0):
            Logf2 = 0
            if not hasattr(self, '_H2K'):
                self._H2K = HyperellipticCurve(E2K.hyperelliptic_polynomials()[0])
                # NB: matches the original code, which uses (f2, f2) here (a typo
                # in the [KF2025] edit) but (-f2, f2) on subsequent discs.
                int_w1_b_f2 = self._H2K.coleman_integrals_on_basis(self._H2K(f2), self._H2K(f2))[1] * (QQ(1)/2)
            else:
                int_w1_b_f2 = self._H2K.coleman_integrals_on_basis(self._H2K(-f2), self._H2K(f2))[1] * (QQ(1)/2)
            if f2[1] != 0:
                f2alg_x = QQ(f2[0])
                try:
                    f2alg = E2.lift_x(f2alg_x)
                except ValueError:
                    polE2 = E2.defining_polynomial()
                    x2, y2, z2 = polE2.parent().gens()
                    polval = polE2(f2alg_x, y2, 1)
                    Rx = PolynomialRing(QQ, "x")
                    xv = Rx.gen()
                    L = NumberField(polval[0, 0, 0] + xv**2 * polval[0, 2, 0], names=('f2alg_y',))
                    E2L = E2.change_ring(L)
                    f2alg = E2L.lift_x(f2alg_x)
                hf2 = -self.non_archimedean_local_height(f2alg, None, p, self.prec)
            else:
                hf2 = QQ(1)/2 * log(K(3 * f2[0]**2 + 2 * E2.a2() * f2[0] + E2.a4()))  # [BBM16, Lemma 4.1]
        else:
            mf2 = m2 * f2
            Logf2 = 1/m2 * self.Log2(-K(mf2[0]/mf2[1]))
            int_w1_b_f2 = self.int_w1_b(E2, f2, p, m2, self.prec, fm=self.fm2, Dfm=self.Dfm2)
            hf2 = -2/m2**2 * log(self.sigma2(-mf2[0]/mf2[1]) / self.fm2(f2[0], f2[1]))

        int_w1bar_b_f1 = int_w1_b_f1 + self.c1 * Logf1
        int_w1bar_b_f2 = int_w1_b_f2 + self.c2 * Logf2

        # ---- series expansions of functions on E1 ----
        x_in_disk_of_f1, y_in_disk_of_f1 = self.param_f1(xx, yy, a6)
        t = x_in_disk_of_f1.parent().gens()[0]
        x_f1_new = x_in_disk_of_f1(p * t)
        y_f1_new = y_in_disk_of_f1(p * t)
        w0_1 = x_f1_new.derivative() / (2 * y_f1_new)
        w1_1 = x_f1_new * w0_1
        w0_1_int = w0_1.integral()
        log_near_f1 = Logf1 + w0_1_int
        w1_1_int = w1_1.integral()
        if f1[2] == 0:
            # last term to account for the non-normalised parameter; +t^(-1)
            # before integrating is equivalent to ignoring -2*log(t) in h_nearf1.
            double1 = (w0_1 * w1_1_int + t**(-1)).integral() + log(K(a6))/2
        else:
            double1 = (w0_1 * w1_1_int).integral()
        twice_double_int_near_f1 = self.c1 * w0_1_int**2 + 2 * double1
        h_nearf1 = hf1 + twice_double_int_near_f1 + 2 * int_w1bar_b_f1 * w0_1_int

        # ---- series expansions of functions on E2 ----
        x_in_disk_of_f2, y_in_disk_of_f2 = self.param_f2(xx, yy, a0)
        if P[2] == 0:
            if f2[1] != y_in_disk_of_f2(Integer(0)):
                y_in_disk_of_f2 = -y_in_disk_of_f2
                assert y_in_disk_of_f2(Integer(0)) - f2[1] == 0, "Something is wrong in mapping the disk at infinity to E2"

        x_f2_new = x_in_disk_of_f2(p * t)
        y_f2_new = y_in_disk_of_f2(p * t)
        w0_2 = x_f2_new.derivative() / (2 * y_f2_new)
        w1_2 = x_f2_new * w0_2
        w0_2_int = w0_2.integral()
        log_near_f2 = Logf2 + w0_2_int
        w1_2_int = w1_2.integral()
        if f2[2] == 0:
            double2 = (w0_2 * w1_2_int + t**(-1)).integral() + log(K(a0))/2
        else:
            double2 = (w0_2 * w1_2_int).integral()
        twice_double_int_near_f2 = self.c2 * w0_2_int**2 + 2 * double2
        h_nearf2 = hf2 + twice_double_int_near_f2 + 2 * int_w1bar_b_f2 * w0_2_int

        # ---- so on the minimal models ----
        h_nearf1 = h_nearf1 - log(K(self.delta1)) / 6
        h_nearf2 = h_nearf2 - log(K(self.delta2)) / 6

        if f1[2] != 0 and f2[2] != 0:
            rho = (h_nearf1 - h_nearf2 - 2 * log(xx(p * t)/xx[0]) - 2 * log(xx[0])
                   - self.alpha1 * log_near_f1**2 + self.alpha2 * log_near_f2**2)
        else:
            assert (f1[2] == 0 and xx == t**(-1)) or (f2[2] == 0 and xx == t)
            rho = h_nearf1 - h_nearf2 - self.alpha1 * log_near_f1**2 + self.alpha2 * log_near_f2**2

        try:
            rho = rho.power_series()
        except AttributeError:
            pass

        return rho, Q, xx, yy, t

    # ==================================================================
    # Step 5: find the common zeros over all residue discs and all omega
    # ==================================================================

    def _find_points(self):
        r"""
        Loop over the residue discs and, for each element of `Omega`, find the
        common zeros of the QC function (original lines 1133-1322).

        Sets ``self.points`` (a list of ``self.size_Omega`` lists of candidate
        points in `H(\QQ_p)`) and ``self.rho_list``.
        """
        p = self.p
        K = self.K
        m1 = self.m1
        m2 = self.m2
        HK = self.HK
        alpha1 = self.alpha1
        alpha2 = self.alpha2
        size_Omega = self.size_Omega
        Omega = self.Omega

        points = [[] for i in range(size_Omega)]
        rho_list = []
        for P in self.discs:
            rho, Q, xx, yy, t = self._rho_for_disc(P)
            rho_list.append(rho)

            M = rho.prec()
            epsilon = min([alpha1.valuation(), -2 * m1.valuation(p),
                           alpha2.valuation(), -2 * m2.valuation(p)])
            N = M - RR(log(M) / log(p)).floor() - RR(log(M - 1) / log(p)).floor() + epsilon

            for l in range(size_Omega):
                omega = Omega[l]
                rhoomega = rho - omega
                k = min(rhoomega[i].valuation(p) for i in range(M))
                rhoomega = (p**(-k) * rhoomega).truncate()
                rhoomega_new = 0
                deg = rhoomega.degree()
                if deg < M - 1:
                    M = deg + 1
                    N = M - RR(log(M) / log(p)).floor() - RR(log(M - 1) / log(p)).floor() + epsilon
                for j in range(M):
                    if rhoomega[j].valuation() >= N - k:
                        continue
                    rhoomega_new += (rhoomega[j] + O(p**(N - k))) * t**j
                rhoomega = rhoomega_new
                NNk = min([rhoomega[i].precision_absolute() for i in range(rhoomega.degree())])
                if NNk < N - k:
                    # print("hmm, interesting loss of precision", N, k)
                    N = NNk + k
                rhoomega_val = rhoomega.valuation()

                if rhoomega_val > 0:
                    if rhoomega_val > 1:
                        assert rhoomega_val == 2, "A root of multiplicity > 2."
                        assert Q[0] == 0 or Q[1] == 0 or Q[2] == 0, "A double root at a point not fixed by automorphisms."
                        points[l].append(Q)
                    else:
                        val_rho = N - k
                        val_der = rhoomega.derivative()(O(p**(N - k))).valuation()
                        assert val_der < (val_rho/2).ceil(), "Hensel not applicable."
                        points[l].append(HK(xx(O(p**(val_rho - val_der + 1))), yy(O(p**(val_rho - val_der + 1)))))

                roots = list(gp.polrootspadic(rhoomega / (rhoomega.parent().gen(0)**rhoomega_val), p, 1))
                roots = [p * r + O(p**(N - k + 1)) for r in roots if r.valuation(p) >= 0]
                for r in roots:
                    val_rho = min([rhoomega(K(sage_eval('%s' % r)) / p).valuation(), N - k])
                    val_der = (rhoomega.derivative()(K(sage_eval('%s' % r)) / p)).valuation()
                    assert val_der < (val_rho/2).ceil(), "Hensel not applicable."
                    roots[roots.index(r)] = r + O(p**(val_rho - val_der + 1))
                new_points = [HK(xx(K(sage_eval('%s' % t0))), yy(K(sage_eval('%s' % t0)))) for t0 in roots]
                points[l].extend(new_points)

        self.points = points
        self.rho_list = rho_list

    # ==================================================================
    # Step 6: classify candidate points and assemble the output
    # ==================================================================

    def _classify_points(self):
        r"""
        Sort the candidate points into rational points and unrecognised points,
        per element of `Omega` (original lines 1324-1393).

        OUTPUT: ``(rational_points, other_points)``, each a list of
        ``self.size_Omega`` sorted lists.
        """
        H = self.H
        HK = self.HK
        size_Omega = self.size_Omega
        points = self.points

        rational_points = [[] for i in range(size_Omega)]
        other_points = [[] for i in range(size_Omega)]
        for l in range(size_Omega):
            for P in points[l]:
                # Sage >= 10.x: a point at infinity has vanishing third
                # coordinate (the old (0:1:0) representative is no longer valid).
                if P[2] == 0:
                    rational_points[l].append(H.points_at_infinity()[0])
                    continue
                try:
                    RP = H.lift_x(QQ(P[0]))
                    if RP[1] - P[1] == 0:
                        rational_points[l].append(RP)
                    elif RP[1] + P[1] == 0:
                        RP = H(RP[0], -RP[1])
                        rational_points[l].append(RP)
                    else:
                        other_points[l].append(P)
                except ValueError:
                    pol = algdep(P[0], 1)
                    pol = PolynomialRing(QQ, "x")(pol)
                    try:
                        RP = H.lift_x(pol.roots()[0][0])
                        if RP[1] - P[1] == 0:
                            rational_points[l].append(RP)
                        elif RP[1] + P[1] == 0:
                            RP = H(RP[0], -RP[1])
                            rational_points[l].append(RP)
                        else:
                            other_points[l].append(P)
                    except ValueError:
                        other_points[l].append(P)

            assert (len(list(Set(rational_points[l])))) == len(rational_points[l])
            assert (len(list(Set(other_points[l])))) == len(other_points[l])

            if self.up_to_auto == False:
                rational_points_complete = []
                for P in rational_points[l]:
                    rational_points_complete.extend(
                        [P, H(P[0], -P[1], P[2]), H(-P[0], P[1], P[2]), H(-P[0], -P[1], P[2])])
                other_points_complete = []
                for P in other_points[l]:
                    other_points_complete.extend(
                        [P, HK(P[0], -P[1], P[2]), HK(-P[0], P[1], P[2]), HK(-P[0], -P[1], P[2])])
                rational_points[l] = list(Set(rational_points_complete))
                other_points[l] = list(Set(other_points_complete))
                # check for low-degree relations (KF2025); change the second
                # argument to algdep to change the degree.
                for P in other_points[l]:
                    try:
                        Falg = algdep(P[0], 2)
                        Galg = algdep(P[1], 2)
                        Kb = NumberField(Falg, names=('b',))
                        Lc = NumberField(Galg, names=('c',))
                        if Kb.is_isomorphic(Lc) or (self.smallpol(Falg) and self.smallpol(Galg)):
                            print(Falg, Galg)
                            print("Found something?")
                    except Exception:
                        pass
            else:
                rational_points_auto = []
                for P in rational_points[l]:
                    if (H(P[0], -P[1], P[2]) in rational_points_auto
                            or H(-P[0], P[1], P[2]) in rational_points_auto
                            or H(-P[0], -P[1], P[2]) in rational_points_auto):
                        continue
                    rational_points_auto.append(P)
                other_points_auto = []
                for P in other_points[l]:
                    if (HK(P[0], -P[1], P[2]) in other_points_auto
                            or HK(-P[0], P[1], P[2]) in other_points_auto
                            or HK(-P[0], -P[1], P[2]) in other_points_auto):
                        continue
                    other_points_auto.append(P)
                rational_points[l] = list(Set(rational_points_auto))
                other_points[l] = list(Set(other_points_auto))
            rational_points[l].sort()
            other_points[l].sort()

        return rational_points, other_points

    def solve(self):
        r"""
        Run the quadratic Chabauty computation and return the rational points and
        the points not recognised as rational (original lines 1133-1404).

        OUTPUT:

        If ``self.omega_info`` is ``False``: a tuple ``(rational_points, other_points)``
        of two sorted lists.

        If ``self.omega_info`` is ``True``: a tuple of two lists of lists, the
        `i`-th entry corresponding to the `i`-th element of `Omega`.
        """
        self._find_points()
        rational_points, other_points = self._classify_points()

        rational_points_new = list(set().union(*rational_points))
        other_points_new = list(set().union(*other_points))
        assert len(rational_points_new) == sum(len(rational_points[j]) for j in range(self.size_Omega)), \
            "Probably different omegas gave the same point because the precision is too low."
        assert len(other_points_new) == sum(len(other_points[j]) for j in range(self.size_Omega)), \
            "Probably different omegas gave the same point because the precision is too low."
        if self.omega_info == True:
            return rational_points, other_points
        else:
            rational_points_new.sort()
            other_points_new.sort()
            return rational_points_new, other_points_new