import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# USER SETTINGS
# ============================================================

FLOW_TYPE = "parallel"   # "parallel" ou "counterflow"

cp_h = 4180.0   # [J/kg/K]
cp_c = 4180.0   # [J/kg/K]

# ------------------------------------------------------------
# Données expérimentales
# ------------------------------------------------------------
data = pd.DataFrame({
    "Th_in":   [60.0, 60.0, 60.0, 60.0],
    "Th_out":  [51.0, 48.0, 45.0, 42.0],
    "Tc_in":   [20.0, 20.0, 20.0, 20.0],
    "Tc_out":  [28.0, 31.0, 34.0, 37.0],
    "m_dot_h": [0.10, 0.10, 0.10, 0.10],
    "m_dot_c": [0.08, 0.06, 0.05, 0.04],
})

# Nombre de points pour le tracé le long de l’échangeur
N_AXIAL = 300


# ============================================================
# FUNCTIONS
# ============================================================

def epsilon_parallel(ntu, cr):
    return (1.0 - np.exp(-ntu * (1.0 + cr))) / (1.0 + cr)

def epsilon_counterflow(ntu, cr):
    if np.isclose(cr, 1.0):
        return ntu / (1.0 + ntu)
    return (1.0 - np.exp(-ntu * (1.0 - cr))) / (
        1.0 - cr * np.exp(-ntu * (1.0 - cr))
    )

def lmtd_parallel(Th_in, Th_out, Tc_in, Tc_out):
    dT1 = Th_in - Tc_in
    dT2 = Th_out - Tc_out
    if np.isclose(dT1, dT2):
        return dT1
    return (dT1 - dT2) / np.log(dT1 / dT2)

def lmtd_counterflow(Th_in, Th_out, Tc_in, Tc_out):
    dT1 = Th_in - Tc_out
    dT2 = Th_out - Tc_in
    if np.isclose(dT1, dT2):
        return dT1
    return (dT1 - dT2) / np.log(dT1 / dT2)

def compute_point(row, cp_h, cp_c, flow_type):
    Th_in = row["Th_in"]
    Th_out = row["Th_out"]
    Tc_in = row["Tc_in"]
    Tc_out = row["Tc_out"]
    m_dot_h = row["m_dot_h"]
    m_dot_c = row["m_dot_c"]

    Ch = m_dot_h * cp_h
    Cc = m_dot_c * cp_c

    Cmin = min(Ch, Cc)
    Cmax = max(Ch, Cc)
    Cr = Cmin / Cmax

    Qh = Ch * (Th_in - Th_out)
    Qc = Cc * (Tc_out - Tc_in)
    Q = 0.5 * (Qh + Qc)

    Qmax = Cmin * (Th_in - Tc_in)
    epsilon = Q / Qmax

    if flow_type == "parallel":
        dTlm = lmtd_parallel(Th_in, Th_out, Tc_in, Tc_out)
    elif flow_type == "counterflow":
        dTlm = lmtd_counterflow(Th_in, Th_out, Tc_in, Tc_out)
    else:
        raise ValueError("flow_type must be 'parallel' or 'counterflow'")

    UA = Q / dTlm
    NTU = UA / Cmin

    return pd.Series({
        "Ch": Ch,
        "Cc": Cc,
        "Cmin": Cmin,
        "Cmax": Cmax,
        "Cr": Cr,
        "Qh": Qh,
        "Qc": Qc,
        "Q": Q,
        "Qmax": Qmax,
        "epsilon": epsilon,
        "LMTD": dTlm,
        "UA": UA,
        "NTU": NTU,
    })


# ============================================================
# T-A(x) PROFILES
# ============================================================

def temperature_profiles_parallel(Th_in, Tc_in, Ch, Cc, UA_total, n=300):
    """
    Solution analytique pour coflow / parallel flow.
    On travaille avec alpha = A(x)/A_total entre 0 et 1.
    """
    alpha = np.linspace(0.0, 1.0, n)
    UA_x = UA_total * alpha

    T_inf = (Ch * Th_in + Cc * Tc_in) / (Ch + Cc)
    DeltaT0 = Th_in - Tc_in
    K = (1.0 / Ch) + (1.0 / Cc)

    Th = T_inf + (Cc / (Ch + Cc)) * DeltaT0 * np.exp(-UA_x * K)
    Tc = T_inf - (Ch / (Ch + Cc)) * DeltaT0 * np.exp(-UA_x * K)

    return alpha, Th, Tc


def temperature_profiles_counterflow(Th_in, Tc_in, Ch, Cc, UA_total, n=300):
    """
    Résolution numérique pour counterflow.
    alpha = A(x)/A_total varie de 0 à 1 du côté entrée chaud vers sortie chaud.
    Le fluide froid circule en sens inverse.
    """

    alpha = np.linspace(0.0, 1.0, n)
    d_alpha = alpha[1] - alpha[0]

    def compute_profiles(Q_guess):
        Th_out_guess = Th_in - Q_guess / Ch
        Tc_out_guess = Tc_in + Q_guess / Cc

        Th = np.zeros(n)
        Tc = np.zeros(n)

        # Côté chaud : A=0 correspond à l'entrée chaud
        Th[0] = Th_in

        # Côté froid : à A=0 on est du côté sortie froid
        Tc[0] = Tc_out_guess

        for i in range(n - 1):
            dQ = UA_total * (Th[i] - Tc[i]) * d_alpha
            Th[i + 1] = Th[i] - dQ / Ch
            Tc[i + 1] = Tc[i] - dQ / Cc

        return Th, Tc

    def residual(Q_guess):
        Th, Tc = compute_profiles(Q_guess)
        # À alpha=1, la température du froid doit être Tc_in
        return Tc[-1] - Tc_in

    Cmin = min(Ch, Cc)
    Qmax = Cmin * (Th_in - Tc_in)

    Q_low = 0.0
    Q_high = 0.999 * Qmax

    r_low = residual(Q_low)

    for _ in range(100):
        Q_mid = 0.5 * (Q_low + Q_high)
        r_mid = residual(Q_mid)

        if r_low * r_mid <= 0:
            Q_high = Q_mid
        else:
            Q_low = Q_mid
            r_low = r_mid

    Q_final = 0.5 * (Q_low + Q_high)
    Th, Tc = compute_profiles(Q_final)

    return alpha, Th, Tc


# ============================================================
# CALCULATIONS
# ============================================================

results = data.apply(compute_point, axis=1, cp_h=cp_h, cp_c=cp_c, flow_type=FLOW_TYPE)
df = pd.concat([data, results], axis=1)

print("\n===== RESULTS =====\n")
print(df.round(4))


# ============================================================
# EPSILON-NTU DIAGRAM
# ============================================================

ntu_range = np.linspace(0.01, 6.0, 400)
cr_values = [0.0, 0.25, 0.50, 0.75, 1.00]

plt.figure(figsize=(8, 5))

for cr in cr_values:
    if FLOW_TYPE == "parallel":
        eps_curve = epsilon_parallel(ntu_range, cr)
    else:
        eps_curve = epsilon_counterflow(ntu_range, cr)

    plt.plot(ntu_range, eps_curve, label=fr"$C_r = {cr:.2f}$")

plt.scatter(df["NTU"], df["epsilon"], s=60, marker="o", label="Points expérimentaux")

for i, row in df.iterrows():
    plt.annotate(f"{i+1}", (row["NTU"], row["epsilon"]), textcoords="offset points", xytext=(5, 5))

plt.xlabel("NTU [-]")
plt.ylabel(r"Effectiveness $\varepsilon$ [-]")
plt.title(f"Diagramme $\epsilon$-NTU ({FLOW_TYPE})")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# T - A(x) DIAGRAMS
# ============================================================

for i, row in df.iterrows():
    Th_in = row["Th_in"]
    Tc_in = row["Tc_in"]
    Ch = row["Ch"]
    Cc = row["Cc"]
    UA = row["UA"]

    if FLOW_TYPE == "parallel":
        alpha, Th, Tc = temperature_profiles_parallel(
            Th_in=Th_in,
            Tc_in=Tc_in,
            Ch=Ch,
            Cc=Cc,
            UA_total=UA,
            n=N_AXIAL
        )
    else:
        alpha, Th, Tc = temperature_profiles_counterflow(
            Th_in=Th_in,
            Tc_in=Tc_in,
            Ch=Ch,
            Cc=Cc,
            UA_total=UA,
            n=N_AXIAL
        )

    plt.figure(figsize=(8, 5))
    plt.plot(alpha, Th, label="Hot fluid", color="red")
    plt.plot(alpha, Tc, label="Cold fluid", color="blue")

    # points expérimentaux si disponibles
    plt.scatter([0, 1], [row["Th_in"], row["Th_out"]], s=40, color="red", label="Hot fluid (exp)")
    if FLOW_TYPE == "parallel":
        plt.scatter([0, 1], [row["Tc_in"], row["Tc_out"]], s=40, color="blue", label="Cold fluid (exp)")
    else:
        # En counterflow, côté alpha=0 on est du côté sortie froid
        plt.scatter([0, 1], [row["Tc_out"], row["Tc_in"]], s=40, color="blue", label="Cold fluid (exp)")

    plt.xlabel(r"Reduced exchange area $\alpha = A(x)/A_{tot}$ [-]")
    plt.ylabel("Temperature [°C]")
    plt.title(f"T-A(x) diagram - point {i+1} ({FLOW_TYPE})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()