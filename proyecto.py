import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

SEED = 2026
THETA = 1 / 60
SIGMA = 0.04
DT = 0.1
T_FIN = 600.0
N_PASOS = int(round(T_FIN / DT))
T = np.linspace(0.0, T_FIN, N_PASOS + 1)
CAP_REPLICA = 8.0
N_TRAY = 1000
Z95 = 1.96


def base_m(t):
    return 8 + 17 * np.exp(-((t - 180) / 120) ** 2)


def var_estacionaria(theta=THETA, sigma=SIGMA):
    return sigma ** 2 / (2 * theta)


def simular_ou(n, rng, theta=THETA, sigma=SIGMA):
    X = np.empty((n, N_PASOS + 1))
    X[:, 0] = rng.normal(0.0, np.sqrt(var_estacionaria(theta, sigma)), n)
    Z = rng.standard_normal((n, N_PASOS))
    raiz_dt = sigma * np.sqrt(DT)
    for k in range(N_PASOS):
        X[:, k + 1] = X[:, k] - theta * X[:, k] * DT + raiz_dt * Z[:, k]
    return X


def simular_ou_final(n, rng, theta=THETA, sigma=SIGMA):
    x = rng.normal(0.0, np.sqrt(var_estacionaria(theta, sigma)), n)
    raiz_dt = sigma * np.sqrt(DT)
    for _ in range(N_PASOS):
        x += -theta * x * DT + raiz_dt * rng.standard_normal(n)
    return x


def lam_de(X):
    return base_m(T)[None, :] * np.exp(X)


def parte1(rng):
    print("PARTE 1: verificacion de la varianza estacionaria")
    X = simular_ou(N_TRAY, rng)
    v_teo = var_estacionaria()
    err_esp = np.sqrt(2 / N_TRAY)
    print(f"Varianza teorica sigma^2/(2 theta) = {v_teo:.5f}")
    print(f"Error relativo esperado ~ sqrt(2/N) = {err_esp:.3f}")
    for tt in (300, 600):
        v = X[:, int(round(tt / DT))].var(ddof=1)
        print(f"  t = {tt:3d} s: var muestral = {v:.5f}, "
              f"error relativo = {abs(v - v_teo) / v_teo:.3f}")

    print("\nEfecto de duplicar parametros (n = 1000, t = 600 s):")
    print(f"{'caso':>12} {'var teorica':>12} {'var muestral':>13} {'tiempo corr. 1/theta (s)':>26}")
    for nombre, th, sg in [("base", THETA, SIGMA), ("2*theta", 2 * THETA, SIGMA),
                           ("2*sigma", THETA, 2 * SIGMA)]:
        Xc = simular_ou(N_TRAY, rng, th, sg)
        print(f"{nombre:>12} {var_estacionaria(th, sg):12.5f} "
              f"{Xc[:, -1].var(ddof=1):13.5f} {1 / th:26.1f}")
    return X


def figura_trayectorias(X, archivo="fig1_trayectorias.png"):
    lam = lam_de(X[:5])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i in range(5):
        ax.plot(T, lam[i], lw=0.8, alpha=0.8)
    ax.plot(T, base_m(T), "k--", lw=2, label="curva base $m(t)$")
    ax.set_xlabel("Tiempo desde la apertura (s)")
    ax.set_ylabel(r"Tasa de peticiones $\lambda(t)$ (pet/s)")
    ax.set_title("Cinco trayectorias de $\\lambda(t)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(archivo, dpi=150)
    plt.close(fig)


def ic_media(x, z=Z95):
    x = np.asarray(x, dtype=float)
    media = x.mean()
    sem = z * x.std(ddof=1) / np.sqrt(len(x))
    return media, sem


def wilson(k, n, z=Z95):
    p = np.asarray(k, dtype=float) / n
    den = 1 + z ** 2 / n
    centro = (p + z ** 2 / (2 * n)) / den
    semi = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, np.clip(centro - semi, 0.0, 1.0), np.clip(centro + semi, 0.0, 1.0)


def validacion(rng, archivo="fig2_validacion.png"):
    print("PARTE 2a: validacion de Monte Carlo, P(X(600) > 0.2)")
    umbral = 0.2
    p_exacta = 1 - norm.cdf(umbral / np.sqrt(var_estacionaria()))
    x = simular_ou_final(100_000, rng)
    Ns = np.array([10, 100, 1000, 10_000, 100_000])
    ks = np.array([(x[:n] > umbral).sum() for n in Ns])
    p_hat, lo, hi = wilson(ks, Ns)
    err = np.abs(p_hat - p_exacta)
    semi = (hi - lo) / 2

    print(f"p exacta = {p_exacta:.5f}")
    print(f"{'N':>8} {'p_hat':>9} {'IC Wilson 95%':>22} {'|error|':>9} {'semiamplitud':>13} {'p en IC':>8}")
    for i, n in enumerate(Ns):
        dentro = lo[i] <= p_exacta <= hi[i]
        print(f"{n:8d} {p_hat[i]:9.5f} [{lo[i]:.5f}, {hi[i]:.5f}] "
              f"{err[i]:9.5f} {semi[i]:13.5f} {str(dentro):>8}")

    pend_semi = np.polyfit(np.log(Ns), np.log(semi), 1)[0]
    pend_err = np.polyfit(np.log(Ns), np.log(np.maximum(err, 1e-12)), 1)[0]
    print(f"Pendiente log-log de la semiamplitud: {pend_semi:.3f}  (teorica -0.5)")
    print(f"Pendiente log-log del error absoluto: {pend_err:.3f}  (ruidosa, ~ -0.5 en promedio)")

    ref = semi[0] * np.sqrt(Ns[0]) / np.sqrt(Ns)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.loglog(Ns, err, "o-", label=r"error absoluto $|\hat p_N - p|$")
    ax.loglog(Ns, semi, "s-", label="semiamplitud IC de Wilson")
    ax.loglog(Ns, ref, "k--", label=r"referencia $\propto 1/\sqrt{N}$")
    ax.set_xlabel("Numero de simulaciones $N$")
    ax.set_ylabel("Error (adimensional, probabilidad)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(archivo, dpi=150)
    plt.close(fig)


def metricas_saturacion(lam, c):
    umbral = CAP_REPLICA * c
    sat = lam > umbral
    hubo = sat.any(axis=1)
    tiempo = sat[:, :-1].sum(axis=1) * DT
    exceso = np.maximum(lam - umbral, 0.0)
    peticiones = 0.5 * (exceso[:, :-1] + exceso[:, 1:]).sum(axis=1) * DT
    return hubo, tiempo, peticiones


def decidir_replicas(X, c_lista=range(2, 8)):
    print(f"PARTE 2b: saturacion del servidor (N = {len(X)} trayectorias)")
    lam = lam_de(X)
    print(f"{'c':>2} | {'P(sat)':>7} {'Wilson 95%':>19} | "
          f"{'t en sat (s)':>20} | {'pet. sobre umbral':>22}")
    filas, elegido = [], None
    for c in c_lista:
        hubo, tiempo, pet = metricas_saturacion(lam, c)
        p, lo, hi = wilson(hubo.sum(), len(hubo))
        mt, st = ic_media(tiempo)
        mp, sp = ic_media(pet)
        filas.append((c, float(p), float(lo), float(hi), mt, st, mp, sp))
        print(f"{c:2d} | {p:7.3f} [{lo:.3f}, {hi:.3f}] | "
              f"{mt:9.2f} +- {st:7.2f} | {mp:11.1f} +- {sp:8.1f}")
        if elegido is None and hi < 0.05:
            elegido = c
    c_det = int(np.ceil(base_m(T).max() / CAP_REPLICA))
    print(f"\nReplicas recomendadas (extremo superior de Wilson < 5 %): c = {elegido}")
    print(f"Analisis determinista (solo pico de m(t) = {base_m(T).max():.1f} pet/s): "
          f"c = {c_det}")
    return filas, elegido, c_det


def main():
    rng = np.random.default_rng(SEED)
    X = parte1(rng)
    figura_trayectorias(X)
    validacion(rng)
    decidir_replicas(X)


if __name__ == "__main__":
    main()