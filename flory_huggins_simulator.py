"""
Flory–Huggins Phase Diagram & Miscibility Simulator
====================================================

Lattice (Flory–Huggins) model of a binary polymer (2) + solvent (1) solution.
Each solvent molecule occupies 1 lattice site; each polymer chain occupies N
sites (N = polymer molar volume / solvent molar volume).

Free energy of mixing per lattice site, in units of k_B*T (or R*T per mole of sites):

    f(phi) = ΔG_m / (n_sites k_B T) = (phi/N) ln(phi) + (1-phi) ln(1-phi) + chi*phi*(1-phi)

where phi = polymer volume fraction (phi_2 in the brief).

What the script does
--------------------
1. f(phi), f'(phi), f''(phi)                          -> free-energy curves
2. Spinodal   f''(phi) = 0                            -> limit of local stability
3. Critical point  f'' = f''' = 0                     -> phi_c = 1/(1+sqrt N), chi_c = 1/2 (1+1/sqrt N)^2
4. Binodal (coexistence): equal chemical potentials of solvent AND polymer
   in the two phases, solved numerically by continuation from the critical point
   (checked against an independent convex-hull / common-tangent construction)
5. Temperature mapping chi(T) = A + B/T
      * UCST  (B > 0): polystyrene / cyclohexane, chi = 1/2 - psi1 (1 - theta/T)
      * LCST  (B < 0): illustrative PNIPAM-type aqueous system (hydrogel relevance)
6. Shultz–Flory relation for the molecular-weight dependence of T_c
7. Figures (PNG) + CSV tables

Run:  python flory_huggins_simulator.py
Requires: numpy, scipy, matplotlib, pandas
"""

import numpy as np
import pandas as pd
from scipy.optimize import fsolve
from scipy.special import expit, logit
import matplotlib.pyplot as plt

# ============================================================================
# 1. Free energy of mixing and its derivatives
# ============================================================================

def f_mix(phi, N, chi):
    """Dimensionless free energy of mixing per lattice site, ΔG_m/(n k_B T)."""
    phi = np.asarray(phi, dtype=float)
    return (phi / N) * np.log(phi) + (1 - phi) * np.log1p(-phi) + chi * phi * (1 - phi)


def df_mix(phi, N, chi):
    """First derivative d f / d phi."""
    return (np.log(phi) + 1) / N - np.log1p(-phi) - 1 + chi * (1 - 2 * phi)


def d2f_mix(phi, N, chi):
    """Second derivative d2 f / d phi2 ; negative inside the spinodal."""
    return 1.0 / (N * phi) + 1.0 / (1 - phi) - 2 * chi


# ============================================================================
# 2. Chemical potentials (exchange quantities used for the binodal)
# ============================================================================

def mu_solvent(phi, N, chi):
    """(mu_1 - mu_1^0)/k_B T  per solvent molecule."""
    return np.log1p(-phi) + (1 - 1.0 / N) * phi + chi * phi**2


def mu_polymer(phi, N, chi, log_phi=None):
    """(mu_2 - mu_2^0)/k_B T  per polymer chain."""
    lp = np.log(phi) if log_phi is None else log_phi
    return lp - (N - 1) * (1 - phi) + chi * N * (1 - phi) ** 2


# ============================================================================
# 3. Critical point and spinodal
# ============================================================================

def critical_point(N):
    """Analytical critical point of the Flory–Huggins model."""
    phi_c = 1.0 / (1.0 + np.sqrt(N))
    chi_c = 0.5 * (1.0 + 1.0 / np.sqrt(N)) ** 2
    return phi_c, chi_c


def chi_spinodal(phi, N):
    """chi on the spinodal for a given phi (from f'' = 0)."""
    return 0.5 * (1.0 / (N * phi) + 1.0 / (1.0 - phi))


def spinodal_phis(chi, N):
    """The two spinodal compositions at a given chi (> chi_c).
    f''=0  ->  2 chi N phi^2 + (N - 1 - 2 chi N) phi + 1 = 0
    """
    a, b, c = 2 * chi * N, (N - 1 - 2 * chi * N), 1.0
    disc = b * b - 4 * a * c
    if disc < 0:
        return np.nan, np.nan
    r = np.sqrt(disc)
    return (-b - r) / (2 * a), (-b + r) / (2 * a)


# ============================================================================
# 4. Binodal: equal chemical potentials in coexisting phases
# ============================================================================

def _binodal_equations(x, N, chi):
    # unknowns: x0 = ln(phi_a) (dilute phase, can be ~1e-30 for long chains)
    #           x1 = logit(phi_b) (concentrated phase)
    log_a = x[0]
    a = np.exp(log_a)
    b = expit(x[1])
    log_b = -np.log1p(np.exp(-x[1]))
    eq1 = mu_solvent(a, N, chi) - mu_solvent(b, N, chi)
    eq2 = (mu_polymer(a, N, chi, log_a) - mu_polymer(b, N, chi, log_b)) / N
    return [eq1, eq2]


def binodal(N, chi_values):
    """Coexisting compositions (phi_dilute, phi_concentrated) for each chi.

    Uses numerical continuation: start just above chi_c where both phases are
    close to phi_c, then march to larger chi using the previous solution as
    the initial guess. Returns two arrays (NaN where chi <= chi_c or no
    convergence).
    """
    phi_c, chi_c = critical_point(N)
    chi_values = np.asarray(chi_values, dtype=float)
    order = np.argsort(chi_values)
    pa = np.full(chi_values.shape, np.nan)
    pb = np.full(chi_values.shape, np.nan)
    prev = None
    for idx in order:
        chi = chi_values[idx]
        if chi < chi_c:
            continue                          # one phase: no coexistence
        if chi <= chi_c * (1 + 1e-5):
            pa[idx] = pb[idx] = phi_c         # at the critical point
            continue
        s_lo, s_hi = spinodal_phis(chi, N)
        # candidate starting guesses: previous solution first, then guesses built
        # around the spinodal (near the critical point the binodal is ~sqrt(3)
        # times wider than the spinodal)
        guesses = [] if prev is None else [prev]
        for k in (np.sqrt(3), 1.3, 2.5):
            a0 = max(phi_c - k * (phi_c - s_lo), 1e-3 * s_lo)
            b0 = min(phi_c + k * (s_hi - phi_c), 1 - 1e-3 * (1 - s_hi))
            guesses.append([np.log(a0), logit(b0)])
        guesses.append([np.log(1e-3 * s_lo), logit(0.5 * (1 + s_hi))])
        prev = None
        for g in guesses:
            sol, info, ier, msg = fsolve(_binodal_equations, g, args=(N, chi),
                                         full_output=True, xtol=1e-13, maxfev=4000)
            a, b = np.exp(sol[0]), expit(sol[1])
            resid = np.max(np.abs(info["fvec"]))
            # a valid binodal pair brackets the spinodal: a < s_lo < s_hi < b
            if resid < 1e-9 and a < s_lo and b > s_hi:
                pa[idx], pb[idx] = a, b
                prev = list(sol)
                break
    return pa, pb


def binodal_convex_hull(N, chi, n=20001):
    """Independent check: common-tangent construction via the lower convex hull
    of f(phi) on a log/linear grid. Returns (phi_a, phi_b) of the widest
    tangent segment."""
    phi = np.unique(np.concatenate([np.logspace(-14, -1, n // 2),
                                    np.linspace(0.05, 1 - 1e-9, n // 2)]))
    f = f_mix(phi, N, chi)
    hull = []  # monotone-chain lower hull
    for i in range(len(phi)):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            cross = (phi[i2] - phi[i1]) * (f[i] - f[i1]) - (f[i2] - f[i1]) * (phi[i] - phi[i1])
            if cross <= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    hull = np.array(hull)
    gaps = np.diff(phi[hull])
    k = np.argmax(gaps)
    return phi[hull[k]], phi[hull[k + 1]]


# ============================================================================
# 5. Temperature mapping
# ============================================================================

def chi_of_T(T, theta, psi1):
    """Flory: chi = 1/2 - psi1 (1 - theta/T)  =  A + B/T,
    A = 1/2 - psi1 (entropic), B = psi1*theta (enthalpic).
    psi1 > 0 -> UCST ; psi1 < 0 -> LCST."""
    return 0.5 - psi1 * (1.0 - theta / np.asarray(T, dtype=float))


def T_of_chi(chi, theta, psi1):
    """Invert chi(T)."""
    return psi1 * theta / (np.asarray(chi, dtype=float) - 0.5 + psi1)


def T_critical(N, theta, psi1):
    """Shultz–Flory: 1/T_c = (1/theta) [1 + (1/psi1)(1/sqrt(N) + 1/(2N))]."""
    return theta / (1.0 + (1.0 / psi1) * (1.0 / np.sqrt(N) + 1.0 / (2.0 * N)))


def chain_length(M_polymer, rho_polymer, V_solvent):
    """N = V_polymer / V_solvent (molar volumes, cm3/mol)."""
    return (M_polymer / rho_polymer) / V_solvent


# ============================================================================
# 6. System parameters
# ============================================================================

# --- Polystyrene / cyclohexane (classic UCST system) ---
PS_CH = dict(
    theta=307.15,       # K (~34 C), theta temperature of PS in cyclohexane
    psi1=1.056,         # Flory entropy parameter, Shultz & Flory (1952) [check source]
    rho_PS=1.05,        # g/cm3, polystyrene density
    V_CH=108.7,         # cm3/mol, cyclohexane molar volume (84.16 g/mol / 0.774 g/cm3)
)

# --- Illustrative LCST system (PNIPAM-like hydrogel polymer in water) ---
# NOTE: parameters are chosen to place the LCST near 32 C; they are NOT a fit
# to PNIPAM data (real PNIPAM needs a concentration-dependent chi).
LCST_DEMO = dict(theta=300.15, psi1=-2.0, N=1000)


# ============================================================================
# 7. Calculations
# ============================================================================

def phase_diagram_T(N, theta, psi1, T_min, T_max, n=400):
    """Binodal + spinodal in (phi, T) space for one chain length."""
    phi_c, chi_c = critical_point(N)
    chi_far = chi_of_T(T_min if psi1 > 0 else T_max, theta, psi1)
    s = np.linspace(0, 1, n) ** 2  # cluster points near the critical point
    chis = chi_c * (1 + 1e-6) + (chi_far - chi_c) * s
    pa, pb = binodal(N, chis)
    T = T_of_chi(chis, theta, psi1)
    sp = np.array([spinodal_phis(c, N) for c in chis])
    return pd.DataFrame(dict(chi=chis, T_K=T, phi_binodal_dilute=pa,
                             phi_binodal_conc=pb, phi_spinodal_low=sp[:, 0],
                             phi_spinodal_high=sp[:, 1]))


def run_calculations():
    out = {}
    # (a) free-energy curves, N = 100
    N_a = 100
    out["N_a"] = N_a
    out["phic_a"], out["chic_a"] = critical_point(N_a)

    # (b) chi–phi diagrams for several N
    out["chi_phi"] = {}
    for N in [1, 10, 100, 1000]:
        phi_c, chi_c = critical_point(N)
        chis = chi_c * (1 + 1e-6) + (2.4 - chi_c) * np.linspace(0, 1, 300) ** 2
        pa, pb = binodal(N, chis)
        out["chi_phi"][N] = (chis, pa, pb)

    # (c) PS / cyclohexane, T–phi for three molecular weights
    out["ps"] = {}
    rows = []
    for M in [4.36e4, 2.0e5, 1.27e6]:
        N = chain_length(M, PS_CH["rho_PS"], PS_CH["V_CH"])
        df = phase_diagram_T(N, PS_CH["theta"], PS_CH["psi1"], T_min=279.0, T_max=None)
        out["ps"][M] = (N, df)
        phi_c, chi_c = critical_point(N)
        rows.append(dict(M_g_per_mol=M, N=N, phi_c=phi_c, chi_c=chi_c,
                         Tc_K=T_critical(N, PS_CH["theta"], PS_CH["psi1"]),
                         Tc_C=T_critical(N, PS_CH["theta"], PS_CH["psi1"]) - 273.15))
    out["ps_table"] = pd.DataFrame(rows)

    # (d) LCST demo
    N = LCST_DEMO["N"]
    out["lcst"] = phase_diagram_T(N, LCST_DEMO["theta"], LCST_DEMO["psi1"],
                                  T_min=None, T_max=345.0)
    return out


# ============================================================================
# 8. Figure
# ============================================================================

def make_figure(out):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axs.ravel()

    # ---- (a) free energy of mixing ----
    # Adding a straight line c*phi to f does not change any common tangent, so we
    # subtract the chord from phi=0 to phi=PHI_REF to make the curvature visible.
    N = out["N_a"]
    PHI_REF = 0.6
    phi = np.linspace(1e-6, PHI_REF, 3000)
    chic = out["chic_a"]
    cases = [(0.50, "#9aa5b1", "χ = 0.50 (one phase)"),
             (chic, "#56B4E9", f"χ = χc = {chic:.3f}"),
             (0.75, "#0072B2", "χ = 0.75 (two phases)")]

    def f_tilted(p, chi):
        return f_mix(p, N, chi) - (p / PHI_REF) * f_mix(PHI_REF, N, chi)

    for chi, col, lab in cases:
        ax_a.plot(phi, f_tilted(phi, chi), color=col, lw=1.4, label=lab)
    pa, pb = binodal(N, [0.75])
    pa, pb = pa[0], pb[0]
    fa, fb = f_tilted(pa, 0.75), f_tilted(pb, 0.75)
    xs = np.array([0, PHI_REF])
    ax_a.plot(xs, fa + (fb - fa) / (pb - pa) * (xs - pa), color="#D55E00",
              lw=0.9, ls="--", label="common tangent")
    ax_a.plot([pa, pb], [fa, fb], "o", color="#D55E00", ms=4, zorder=5)
    ax_a.set_xlabel("Polymer volume fraction, φ")
    ax_a.set_ylabel("ΔGₘ/(n k_B T) − linear term")
    ax_a.set_title(f"Common tangent appears above χc (N = {N})", loc="left")
    ax_a.set_xlim(0, PHI_REF)
    ax_a.set_ylim(-0.043, 0.004)
    ax_a.legend(loc="lower left", frameon=False)

    # ---- (b) chi–phi phase diagram for several N ----
    cols = {1: "#c6dbef", 10: "#6baed6", 100: "#2171b5", 1000: "#08306b"}
    for N, (chis, pa, pb) in out["chi_phi"].items():
        c = cols[N]
        ok = ~np.isnan(pa)
        x = np.concatenate([pa[ok][::-1], pb[ok]])
        y = np.concatenate([chis[ok][::-1], chis[ok]])
        ax_b.plot(x, y, color=c, lw=1.5, label=f"N = {N}")
        ph = np.linspace(1e-4, 0.999, 2000)
        cs = chi_spinodal(ph, N)
        m = cs <= 2.4
        ax_b.plot(ph[m], cs[m], color=c, lw=1.0, ls="--")
        phi_c, chi_c = critical_point(N)
        ax_b.plot(phi_c, chi_c, "o", color=c, ms=3.5, mec="k", mew=0.4, zorder=5)
    ax_b.axhline(0.5, color="0.6", lw=0.6, ls=":")
    ax_b.text(0.02, 0.47, "χ = 1/2 (θ, N → ∞)", fontsize=7, color="0.4", va="top",
              ha="left")
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0.0, 2.4)
    ax_b.set_xlabel("Polymer volume fraction, φ")
    ax_b.set_ylabel("Interaction parameter, χ")
    ax_b.set_title("Longer chains demix at lower χ", loc="left")
    ax_b.plot([], [], color="k", lw=1.5, label="binodal")
    ax_b.plot([], [], color="k", lw=1.0, ls="--", label="spinodal")
    ax_b.plot([], [], "o", color="w", mec="k", mew=0.6, ms=4, label="critical pt")
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.07, 0.80), frameon=False, ncol=2,
                columnspacing=0.8, handlelength=1.6)

    # ---- (c) PS / cyclohexane UCST ----
    cmap = ["#9ecae1", "#3182bd", "#08519c"]
    for (M, (N, df)), c in zip(out["ps"].items(), cmap):
        ok = df.phi_binodal_dilute.notna()
        TC = df.T_K - 273.15
        x = np.concatenate([df.phi_binodal_dilute[ok][::-1], df.phi_binodal_conc[ok]])
        y = np.concatenate([TC[ok][::-1], TC[ok]])
        ax_c.plot(x, y, color=c, lw=1.5)
        x2 = np.concatenate([df.phi_spinodal_low[::-1], df.phi_spinodal_high])
        y2 = np.concatenate([TC[::-1], TC])
        ax_c.plot(x2, y2, color=c, lw=1.0, ls="--")
        lab = f"{M/1e3:.0f}k" if M < 1e6 else f"{M/1e6:.2f}M"
        ax_c.text(critical_point(N)[0] + 0.002, TC.iloc[0] + 0.7, lab,
                  color=c, fontsize=7, va="bottom", ha="left")
    ax_c.axhline(PS_CH["theta"] - 273.15, color="0.6", lw=0.6, ls=":")
    ax_c.text(0.29, PS_CH["theta"] - 273.15 + 0.3, "θ = 34 °C", fontsize=7, color="0.4",
              ha="right")
    ax_c.set_xlim(0, 0.3)
    ax_c.set_ylim(5, 37)
    ax_c.plot([], [], color="0.3", lw=1.5, label="binodal (cloud point)")
    ax_c.plot([], [], color="0.3", lw=1.0, ls="--", label="spinodal")
    ax_c.legend(loc="upper right", frameon=False, bbox_to_anchor=(1.0, 0.93))
    ax_c.set_xlabel("Polystyrene volume fraction, φ")
    ax_c.set_ylabel("Temperature (°C)")
    ax_c.set_title("PS / cyclohexane: UCST rises with M", loc="left")

    # ---- (d) LCST demo ----
    df = out["lcst"]
    ok = df.phi_binodal_dilute.notna()
    TC = df.T_K - 273.15
    ax_d.fill(np.concatenate([df.phi_binodal_dilute[ok][::-1], df.phi_binodal_conc[ok]]),
              np.concatenate([TC[ok][::-1], TC[ok]]), color="#E69F00", alpha=0.15, lw=0)
    ax_d.plot(np.concatenate([df.phi_binodal_dilute[ok][::-1], df.phi_binodal_conc[ok]]),
              np.concatenate([TC[ok][::-1], TC[ok]]), color="#E69F00", lw=1.5, label="binodal")
    ax_d.plot(np.concatenate([df.phi_spinodal_low[::-1], df.phi_spinodal_high]),
              np.concatenate([TC[::-1], TC]), color="#E69F00", lw=1.0, ls="--", label="spinodal")
    ax_d.text(0.15, TC.max() - 2.5, "two phases\n(polymer collapses)", fontsize=7,
              color="#9a6a00", ha="center", va="top")
    ax_d.text(0.2, TC.min() - 2.5, "one phase (chains swollen)", fontsize=7, color="0.35",
              ha="center", va="center")
    ax_d.set_xlim(0, 0.4)
    ax_d.set_ylim(TC.min() - 4, TC.max())
    ax_d.set_xlabel("Polymer volume fraction, φ")
    ax_d.set_ylabel("Temperature (°C)")
    ax_d.set_title("LCST case (illustrative, χ rises with T)", loc="left")
    ax_d.legend(loc="lower right", frameon=False)

    for ax, L in zip(axs.ravel(), "abcd"):
        ax.text(-0.16, 1.03, L, transform=ax.transAxes, fontweight="bold",
                fontsize=10, va="bottom")
    return fig


# ============================================================================
# 9. Main
# ============================================================================

if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    out = run_calculations()

    # --- sanity checks ---
    N = 100
    phi_c, chi_c = critical_point(N)
    print(f"N={N}: analytic phi_c={phi_c:.5f}, chi_c={chi_c:.5f}; "
          f"f''(phi_c, chi_c)={d2f_mix(phi_c, N, chi_c):.2e}")
    pa, pb = binodal(N, [0.75])
    ha, hb = binodal_convex_hull(N, 0.75)
    print(f"Binodal N=100, chi=0.75: continuation ({pa[0]:.4e}, {pb[0]:.4f}) "
          f"vs convex hull ({ha:.4e}, {hb:.4f})")

    print("\nPS / cyclohexane critical points (Shultz–Flory):")
    print(out["ps_table"].round(4).to_string(index=False))
    out["ps_table"].to_csv("ps_cyclohexane_critical_points.csv", index=False)
    for M, (N, df) in out["ps"].items():
        df.to_csv(f"ps_cyclohexane_phase_diagram_M{int(M)}.csv", index=False)
    out["lcst"].to_csv("lcst_demo_phase_diagram.csv", index=False)

    fig = make_figure(out)
    fig.savefig("flory_huggins_phase_diagrams.png")
    plt.close(fig)
    print("\nSaved flory_huggins_phase_diagrams.png and CSV tables.")
