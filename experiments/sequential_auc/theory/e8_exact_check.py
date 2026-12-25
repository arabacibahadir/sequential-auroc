from fractions import Fraction as F
from math import comb


def pair_exact(n, g, p):
    q = 1 - p
    fu = [comb(n, u) * p**u * q**(n - u) for u in range(n + 1)]
    fa = [comb(g - 1, a) * p**a * q**(g - 1 - a) for a in range(g)]
    tot = F(0)
    for u in range(n + 1):
        si = F(u + 1, n + 2)
        for a in range(g):
            w = fu[u] * fa[a]
            for y, want in ((1, 1), (0, -1)):
                late = F(u + 1 + y + a, n + g + 2)
                d = (si - late) * want
                tot += w * (1 if d > 0 else F(1, 2) if d == 0 else 0)
    return tot / 2


if __name__ == "__main__":
    p = F(1, 10)
    for g in (3, 4):
        for n in range(1, 12):
            c0, c1 = pair_exact(n, g, p), pair_exact(n + 1, g, p)
            if c1 > c0:
                print(f"p=1/10 g={g}: C({n})={float(c0):.6f} < C({n + 1})={float(c1):.6f}")
                break


def theta_exact(burn, T, p, min_gap=2):
    tot, den = F(0), 0
    for i in range(T):
        for j in range(i + min_gap, T):
            tot += pair_exact(burn + i, j - i, p)
            den += 1
    return tot / den


if __name__ == "__main__":
    a, b = theta_exact(55, 13, F(1, 10)), theta_exact(56, 13, F(1, 10))
    print(f"aggregate T=13 p=1/10: theta(55)={float(a):.7f} theta(56)={float(b):.7f} increase={float(b - a):.2e}")
