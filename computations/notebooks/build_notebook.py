#!/usr/bin/env python3
"""Build and execute cusp_asymptotics.ipynb (symbolic verification of Theorem 5.1)."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# Symbolic verification of the heterogeneous-cusp asymptotics (Theorem 5.1)

This notebook reproduces every expansion used in the proof of Theorem 5.1 of
*Collective Hysteresis and Multistability in Threshold Networks*.

Notation follows the paper: mean and contrast fields $\\zeta,\\xi$; even/odd parts
$\\bar f,\\hat f$ of $f$ and $\\bar g,\\hat g$ of $f'$; fold numerator $\\mathcal R$;
cusp numerator $\\mathcal K$; blow-up $\\beta=\\beta_c+t^2$, $\\zeta=z_c+t^2Z$, $\\xi=tY$.
The threshold CDF is replaced by its seventh-order Taylor polynomial about the density
mode $z_c$, with $f_0=f(z_c)=1/\\beta_c$, $f_1=f'(z_c)=0$ and symbolic $f_2,\\dots,f_6$.
The stimulus sensitivity is absorbed into $u$ ($\\alpha=1$)."""),
    code("""import sympy as sp
sp.init_printing()
h, t, Z, Y = sp.symbols('h t Z Y', real=True)
zeta_off, xi, beta, bc, xc = sp.symbols('r xi beta beta_c x_c')
f2, f3, f4, f5, f6 = sp.symbols('f_2 f_3 f_4 f_5 f_6')
f0 = 1/bc
# F(z_c + h) with f(z_c) = 1/beta_c and f'(z_c) = 0
F = xc + f0*h + f2*h**3/6 + f3*h**4/24 + f4*h**5/120 + f5*h**6/720 + f6*h**7/5040
f = sp.diff(F, h); fp = sp.diff(f, h)
at = lambda e, x: e.subs(h, x)
Fp, Fm = at(F, zeta_off + xi), at(F, zeta_off - xi)
M  = (Fp + Fm)/2;  D  = (Fp - Fm)/2
fb = (at(f, zeta_off+xi) + at(f, zeta_off-xi))/2;  fh = (at(f, zeta_off+xi) - at(f, zeta_off-xi))/2
gb = (at(fp, zeta_off+xi) + at(fp, zeta_off-xi))/2; gh = (at(fp, zeta_off+xi) - at(fp, zeta_off-xi))/2
R  = beta*xi*fh**2 - (1 - beta*fb)*(D - xi*fb)          # fold numerator (A.1)
Rz = sp.diff(R, zeta_off); Rx = sp.diff(R, xi)
K  = (D - xi*fb)*Rz + xi*fh*Rx                            # cusp numerator (A.4)
blow = {beta: bc + t**2, zeta_off: t**2*Z, xi: t*Y}

def lead(expr, order=12):
    s = sp.series(sp.expand(expr.subs(blow)), t, 0, order).removeO().expand()
    for p in range(order):
        c = sp.factor(s.coeff(t, p))
        if c != 0:
            return p, c
    return None"""),
    md("### Expansions of $\\mathcal M$, $\\mathcal D$, $\\bar f$, $\\hat f$ in blow-up coordinates"),
    code("""for name, e in [('M', M), ('D', D), ('fbar', fb), ('fhat', fh)]:
    print(name, '=', sp.series(sp.expand(e.subs(blow)), t, 0, 5).removeO().collect(t))"""),
    md("### Fold numerator: $\\mathcal R=-\\tfrac{f_2Y^3}{3}t^5R_1+O(t^6)$ with $R_1=1/\\beta_c+\\beta_cf_2Y^2/2$"),
    code("""pR, cR = lead(R)
R1 = 1/bc + bc*f2*Y**2/2
print('order', pR); print('coefficient', cR)
print('matches -f2 Y^3 R1/3:', sp.simplify(cR + f2*Y**3*R1/3) == 0)"""),
    md("### Cusp numerator: lowest order $t^8$ and its decomposition into $R_1$ and $R_2=Z+f_3Y^2/(8f_2)$"),
    code("""pK, cK = lead(K, order=14)
R2 = Z + f3*Y**2/(8*f2)
decomp = sp.Rational(16, 9)*f2**2*Y**4/bc*R2 - Y**4*f2*(100*Z*f2 + 10*Y**2*f3)/36*R1
print('order', pK); print('coefficient', cK)
print('t^-8 K - [16 f2^2 Y^4/(9 bc) R2 - Y^4 f2 (100 Z f2 + 10 Y^2 f3)/36 R1] =', sp.simplify(cK - decomp))"""),
    md("### Leading-order cusp solution and nondegeneracy of $(R_1,R_2)$"),
    code("""sol = sp.solve([R1, R2], [Y, Z], dict=True)
print(sol)
J = sp.Matrix([R1, R2]).jacobian([Y, Z])
print('det d(R1,R2)/d(Y,Z) =', sp.factor(J.det()), ' (= beta_c f2 Y)')"""),
    md("### Parameter values: $\\varepsilon_c=t^2/(3\\beta_c)$, $u_c(\\beta)-u_c=-x_ct^2$, $|x_1-x_2|=2tY/\\beta_c$"),
    code("""U = zeta_off - beta*M          # zeta - z_c - beta*M; the constant z_c is added below
E = sp.Rational(1, 2)*(1 - xi/(beta*D))
Ys2 = -2/(bc**2*f2)
Us = sp.series(sp.expand(U.subs(blow)), t, 0, 3).removeO()
Es = sp.series(E.subs(blow), t, 0, 3).removeO()
print('U - z_c       =', sp.simplify(Us))                  # = -beta_c x_c - x_c t^2 = (u_c - z_c) - x_c t^2
print('E             =', sp.simplify(Es))
print('E on cusp     =', sp.simplify(Es.subs(Y**2, Ys2)))
print('nu = D        =', sp.series(sp.expand(D.subs(blow)), t, 0, 2).removeO())"""),
    md("### Whitney-cusp genericity in blow-up coordinates (genericity expansion in the proof)"),
    code("""Usc = sp.series(sp.expand(U.subs(blow)), t, 0, 7).removeO().expand()
Esc = sp.series(E.subs(blow), t, 0, 7).removeO().expand()
Phi = sp.Matrix([[sp.diff(Usc, Z), sp.diff(Usc, Y)], [sp.diff(Esc, Z), sp.diff(Esc, Y)]]).det()
k = sp.Matrix([sp.diff(Esc, Y), -sp.diff(Esc, Z)])
Lk = lambda g: k[0]*sp.diff(g, Z) + k[1]*sp.diff(g, Y)   # derivative along the kernel field
D2 = sp.expand(Lk(Lk(Phi)))                               # iterated derivative L_k^2 Phi
def lead_t(expr, order=18):
    s = sp.series(sp.expand(expr), t, 0, order).removeO().expand()
    for p in range(order):
        c = s.coeff(t, p)
        if sp.simplify(c) != 0:
            return p, c
on_cusp_eval = lambda e: sp.factor(sp.rem(sp.expand(sp.expand(e).subs(Z, -f3*Ys2/(8*f2))), Y**2 - Ys2, Y))
p2, c2 = lead_t(D2)
pY, cY = lead_t(sp.diff(Phi, Y))
print('L_k^2 Phi: order', p2, ' coefficient on cusp', on_cusp_eval(c2))
print('Phi_Y   : order', pY, ' coefficient on cusp', on_cusp_eval(cY))"""),
    md("""The iterated derivative along the kernel field has leading coefficient
$-\\tfrac{2}{27}\\beta_c^2f_2^3Y$, which equals $\\tfrac{1}{27}\\beta_c^4f_2^4Y^3$ on the cusp branch
(where $Y^2=-2/(\\beta_c^2f_2)$), at order $t^{12}$, and $\\Phi_Y$ has coefficient $f_2/3$ at order $t^6$,
as stated in the proof."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=3600, kernel_name="python3").execute()
nbf.write(nb, HERE / "cusp_asymptotics.ipynb")
print("written", HERE / "cusp_asymptotics.ipynb")
