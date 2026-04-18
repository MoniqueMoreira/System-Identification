import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter, lti, step, TransferFunction

# Compatibilidade NumPy < 2.0 (trapz) e >= 2.0 (trapezoid)
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

from scipy.signal import butter, filtfilt

def lowpass(y, fs, fc):
    b, a = butter(3, fc/(fs/2), btype='low')
    return filtfilt(b, a, y)

def salvar_tabela_parametros(metodos, nome_base):

    with open(f"tabela_parametros_{nome_base}.tex", "w") as f:
        f.write("\\begin{tabular}{lcccc}\n")
        f.write("\\hline\n")
        f.write("Método & K & $\\tau$ & $\\theta$ & $\\zeta$ \\\\\n")
        f.write("\\hline\n")

        for nome, (K, tau, theta, zeta) in metodos.items():
            zeta_str = f"{zeta:.3f}" if zeta != 0 else "-"
            f.write(f"{nome} & {K:.3f} & {tau:.3f} & {theta:.3f} & {zeta_str} \\\\\n")

        f.write("\\hline\n")
        f.write("\\end{tabular}\n")

def salvar_tabela_erros(resultados, nome_base):

    with open(f"tabela_erros_{nome_base}.tex", "w") as f:
        f.write("\\begin{tabular}{lcccc}\n")
        f.write("\\hline\n")
        f.write("Método & ISE & IAE & ITAE & MSE \\\\\n")
        f.write("\\hline\n")

        for nome, res in resultados.items():
            f.write(
                f"{nome} & "
                f"{res['ISE']:.3f} & "
                f"{res['IAE']:.3f} & "
                f"{res['ITAE']:.3f} & "
                f"{res['MSE']:.3f} \\\\\n"
            )

        f.write("\\hline\n")
        f.write("\\end{tabular}\n")

def tem_pre_degrau(y, n=5, tol=0.01):
    y_ini = y[:n]
    variacao = np.max(y_ini) - np.min(y_ini)
    amplitude = np.max(y) - np.min(y)
    return variacao < tol * amplitude

def tem_pre_degrau_derivada(t, y, n=5, tol=0.05):
    dy = np.gradient(y, t)
    deriv_ini = np.mean(np.abs(dy[:n]))
    deriv_max = np.max(np.abs(dy))
    return deriv_ini < tol * deriv_max

def tem_pre_degrau_completo(t, y):
    return tem_pre_degrau(y) and tem_pre_degrau_derivada(t, y)

def encontrar_inicio_real(t, y):
    """Detecta início ignorando resposta inversa (tipo F)"""
    dy_total = y[-1] - y[0]
    dy = np.gradient(y, t)

    if dy_total > 0:
        idx = np.where(dy > 0)[0]
    else:
        idx = np.where(dy < 0)[0]

    return idx[0] if len(idx) > 0 else 0

def _preparar(t, y):
    t = np.array(t, dtype=float)
    y = np.array(y, dtype=float)

    # --- suavização leve
    window = 5
    y_smooth = np.convolve(y, np.ones(window)/window, mode='same')

    # --- verifica se tem pré-degrau
    pre = tem_pre_degrau_completo(t, y_smooth)

    if pre:
        # caso "normal"
        inicio = encontrar_inicio_real(t, y_smooth)

        if inicio > 5:
            y0 = np.mean(y[:inicio])
        else:
            y0 = np.mean(y[:5])

    else:
        # NÃO tem pré-degrau (seu caso crítico)
        # evita erro de offset
        y0 = y[0]

    # --- valor final robusto
    n_tail = max(10, int(0.1 * len(y)))
    y_inf = np.mean(y[-n_tail:])

    return t, y, y0, y_inf

def _tempo_percentual(t, y, y0, y_inf, pct):
    """
    Retorna o tempo em que a resposta atinge pct (0–1)
    usando interpolação linear.
    """

    alvo = y0 + pct * (y_inf - y0)

    for i in range(1, len(y)):
        # funciona para subida ou descida
        if (y[i-1] <= alvo <= y[i]) or (y[i-1] >= alvo >= y[i]):
            return t[i-1] + (alvo - y[i-1]) * (t[i] - t[i-1]) / (y[i] - y[i-1])

    return None

def gerar_tabela_smith(zeta_min=0.1, zeta_max=5.0, passo=0.05):
    t = np.linspace(0, 20, 10000)
    tau = 1

    tabela = []

    for zeta in np.arange(zeta_min, zeta_max, passo):
        num = [1]
        den = [tau**2, 2*zeta*tau, 1]
        system = TransferFunction(num, den)
        t_out, y = step(system, T=t)

        t20 =  t[np.where(y >= 0.2)[0][0]]
        t60 =  t[np.where(y >= 0.6)[0][0]]

        tabela.append([
            t20/t60,
            t60/tau,
            zeta
        ])

    tabela = np.array(tabela)
    return tabela

def simular_fopdt(K, tau, theta, t):
    """Simula a resposta ao degrau unitário de um modelo FOPDT."""
    sistema = lti([K], [tau, 1])
    _, y    = step(sistema, T=t)
    idx     = np.searchsorted(t, theta)
    y_out   = np.zeros_like(t)
    n       = len(t) - idx
    y_out[idx:] = y[:n]
    return y_out

def simular_sopdt(K, zeta, tau, theta, t):
    """
    Simula a resposta ao degrau unitário de um modelo SOPTD.

    Parâmetros:
    K     : Ganho do sistema
    zeta  : Fator de amortecimento (ζ)
    tau   : Constante de tempo (τ)
    theta : Tempo morto (atraso)
    t     : Vetor de tempo para a simulação
    """
    # Define os coeficientes do denominador: tau^2*s^2 + 2*zeta*tau*s + 1
    num = [K]
    den = [tau**2, 2 * zeta * tau, 1]

    # Cria o sistema LTI
    sistema = lti(num, den)

    # Calcula a resposta ao degrau (sem o atraso primeiro)
    _, y = step(sistema, T=t)

    # Aplica o tempo morto (theta)
    # Encontramos o índice onde o tempo morto termina
    idx_atraso = np.searchsorted(t, theta)

    y_out = np.zeros_like(t)

    # Se o atraso não for maior que o tempo total, deslocamos a resposta
    if idx_atraso < len(t):
        n = len(t) - idx_atraso
        y_out[idx_atraso:] = y[:n]

    return y_out

def ziegler_nichols(t, y, A=1):
    """
    Método de Ziegler-Nichols (1942)

    Parâmetros
    ----------
    t          : array — vetor de tempo [s]
    y          : array — saída do sistema
    A          : float — amplitude do degrau aplicado na entrada

    Retorna
    -------
    K, tau, theta : floats — parâmetros do modelo FOPDT
    """

    t, y, y0, y_inf = _preparar(t, y)

    K = (y_inf - y0) / A

    # ── Passo 3: derivadas por diferenças finitas ────────────────────────
    dy  = np.gradient(y, t)    # 1ª derivada: dy/dt
    d2y = np.gradient(dy,  t)    # 2ª derivada: d²y/dt²

    # ── Passo 4: ponto de inflexão ───────────────────────────────────────
    margem = max(5, int(0.05 * len(t)))
    dy_janela  = dy[margem:-margem]
    idx_local  = np.argmax(dy_janela)
    idx_inf    = idx_local + margem

    t_inf  = t[idx_inf]
    y_inf_ponto = y[idx_inf]
    slope  = dy[idx_inf]           # inclinação da tangente no ponto de inflexão

    # Verificação: slope deve ser positivo (sistema responde ao degrau)
    if slope <= 0:
        raise ValueError(
            "Inclinação no ponto de inflexão é zero ou negativa. "
            "Verifique se o sistema respondeu ao degrau."
        )

    # ── Passo 5: reta tangente → theta e tau ────────────────────────────
    theta = t_inf - (y_inf_ponto - y0) / slope
    t2    = t_inf + (y_inf      - y_inf_ponto) / slope

    # theta não pode ser negativo
    theta = max(theta, 0.0)
    tau   = t2 - theta


    return K, tau, theta

def hagglund(t, y, A=1):
    """
    Método de Hägglund (1991).

    Parâmetros
    ----------
    t : array — vetor de tempo [s]
    y : array — saída do sistema
    A : float — amplitude do degrau (default=1)

    Retorna
    -------
    K, tau, theta : floats — parâmetros do modelo FOPDT
    """
    t, y, y0, y_inf = _preparar(t, y)

    K = (y_inf - y0) / A

    #Passo 3: Encontrar o tempo em que a curva atinge o 63.2%
    t63 = _tempo_percentual(t, y, y0, y_inf, 0.632)

    if t63 is None:
        raise ValueError("Não foi possível encontrar t63 na curva.")

    #Passo 4: Calcular theta atráves de ziegler_nichols
    K, tau, theta  = ziegler_nichols(t, y)

    #Passo 5: Calcular tau
    tau = t63 - theta


    return K, tau, theta

def smith_primeira_ordem(t, y, A=1):
    """
    Método de Smith 1° Ordem.

    Parâmetros
    ----------
    t : array — vetor de tempo [s]
    y : array — saída do sistema
    A : float — amplitude do degrau (default=1)

    Retorna
    -------
    K, tau, theta : floats — parâmetros do modelo FOPDT
    """
    t, y, y0, y_inf = _preparar(t, y)

    K = (y_inf - y0) / A

    #Passo 3: Calcular o tempo que a curva atinge 28.3%
    t1 = _tempo_percentual(t, y, y0, y_inf, 0.283)

    #Passo 4: Calcular o tempo que a curva atinge 63.2%
    t2 = _tempo_percentual(t, y, y0, y_inf, 0.632)

    #Passo 5: Calcular tau
    tau = 1.5 * (t2 - t1)

    #Passo 6: Calcular theta
    theta  = t2 - tau
    theta = max(0.0, theta)

    return K, tau, theta

def smith_segunda_ordem(t, y, tabela, A=1):
    t, y, y0, y_inf = _preparar(t, y)
    K = (y_inf - y0) / A

    # 1. Identificar o tempo morto (theta) de forma robusta
    # Aqui, pegamos o momento onde o sinal sai do ruído (ex: 2% da subida)
    idx_delay = np.where(y > y0 + 0.05 * (y_inf - y0))[0][0]
    theta_estimado = t[idx_delay]
    #print(theta_estimado)

    # 2. Pegar os tempos de 20% e 60% absolutos
    t20_abs = _tempo_percentual(t, y, y0, y_inf, 0.20)
    t60_abs = _tempo_percentual(t, y, y0, y_inf, 0.60)

    # 3. Calcular o Psi CORRIGIDO (subtraindo o atraso)
    # É aqui que a mágica acontece para o Zeta não bugar
    t20_dinamico = t20_abs - theta_estimado
    t60_dinamico = t60_abs - theta_estimado

    psi = t20_dinamico / t60_dinamico

    print(psi)

    # 4. Limitar o psi para os valores da tabela (evita extrapolação infinita)
    psi = np.clip(psi, tabela[-1, 0], tabela[0, 0])

    print(psi)

    # 5. Interpolação normal
    f_zeta = interp1d(tabela[:, 0], tabela[:, 2], kind='linear')
    f_t60_tau = interp1d(tabela[:, 0], tabela[:, 1], kind='linear')

    zeta = float(f_zeta(psi))
    t60_tau_relativo = float(f_t60_tau(psi))

    # 6. O tau é calculado sobre o tempo dinâmico
    tau = t60_dinamico / t60_tau_relativo

    return K, tau, theta_estimado, float(zeta)

def sundaresan_krishnaswamy(t, y, A=1):
    """
    Método de Sundaresan & Krishnaswamy (1978).

    Parâmetros
    ----------
    t : array — vetor de tempo [s]
    y : array — saída do sistema
    A : float — amplitude do degrau (default=1)

    Retorna
    -------
    K, tau, theta : floats — parâmetros do modelo FOPDT
    """
    t, y, y0, y_inf = _preparar(t, y)

    K  = (y_inf - y0) / A

    #Passo 3: Calcular o tempo que a curva atinge 35.3%
    t1 = _tempo_percentual(t, y, y0, y_inf, 0.353)

    #Passo 4: Calcular o tempo que a curva atinge 85.3%
    t2 = _tempo_percentual(t, y, y0, y_inf, 0.853)

    #Passo 5: Calcular tau
    tau   = 0.67  * (t2 - t1)

    #Passo 7: Calcular theta
    theta = 1.3 * t1 - 0.29 * t2
    theta = max(theta, 0.0)

    if tau <= 0:
        raise ValueError(f"tau calculado é negativo ({tau:.4f}).")

    return K, tau, theta

def mollenkamp(t, y, A=1):
    """
    Método de Mollenkamp (1984).

    Parâmetros
    ----------
    t : array — vetor de tempo [s]
    y : array — saída do sistema
    A : float — amplitude do degrau (default=1)

    Retorna
    -------
    K, tau, theta : floats — parâmetros do modelo FOPDT equivalente
    """
    t, y, y0, y_inf = _preparar(t, y)

    K  = (y_inf - y0) / A

    # Passo 3: Tempos percentuais de quando a curva atinge os pontos de 15%, 45% e 75%
    t1 = _tempo_percentual(t, y, y0, y_inf, 0.15)
    t2 = _tempo_percentual(t, y, y0, y_inf, 0.45)
    t3 = _tempo_percentual(t, y, y0, y_inf, 0.75)

    if None in (t1, t2, t3):
        raise ValueError("Não foi possível encontrar os tempos percentuais.")

    # 3. Cálculo da variável auxiliar x
    x = (t2 - t1) / (t3 - t1)

    # 4. Cálculo do fator de amortecimento (zeta)
    zeta = (0.0805 - 5.547 * (0.475 - x)**2) / (x - 0.356)

    # 5. Cálculo da frequência natural (omega_n)
    if zeta < 1:
        f2 = 0.708 * (2.811**zeta)
    else:
        f2 = 2.6 * zeta - 0.60

    omega_n = f2 / (t3 - t1)

    tau = 1 / omega_n

    # 6. Cálculo do atraso de transporte (theta)
    f3 = 0.922 * (1.66**zeta)
    theta = t2 - (f3 / omega_n)

    theta = max(0.0, theta)

    return K, tau, theta, zeta

def avaliar_modelo(t, y_real, y_modelo, nome="Modelo"):
    """
    Calcula os critérios de avaliação da qualidade do modelo identificado.

    Critérios
    ---------
    MSE  : Erro Médio Quadrático
    IAE  : Integral do Módulo do Erro
    ISE  : Integral dos Erros ao Quadrado
    ITAE : Integral do Módulo do Erro × Tempo

    Parâmetros
    ----------
    t       : array — vetor de tempo [s]
    y_real  : array — saída real do sistema
    y_modelo: array — saída simulada pelo modelo identificado
    nome    : str   — nome do método (para impressão)

    Retorna
    -------
    dict com MSE, IAE, ISE, ITAE
    """
    e    = y_real - y_modelo
    MSE  = np.mean(e**2)
    IAE  = _trapz(np.abs(e), t)
    ISE  = _trapz(e**2, t)
    ITAE = _trapz(np.abs(e) * t, t)

    print(f"\n── {nome} ──────────────────────")
    print(f"  MSE  = {MSE:.6f}")
    print(f"  IAE  = {IAE:.6f}")
    print(f"  ISE  = {ISE:.6f}")
    print(f"  ITAE = {ITAE:.6f}")

    return dict(MSE=MSE, IAE=IAE, ISE=ISE, ITAE=ITAE)

def _noise_remove(y, janela_suav=51, poly_suav=3):
    #Suavizar o sinal para reduzir ruído ─────────────────────
    # Savitzky-Golay preserva melhor a forma da curva que uma média móvel
    if len(y) >= janela_suav:
        y_s = savgol_filter(y, window_length=janela_suav, polyorder=poly_suav)
    else:
        y_s = y.copy()   # sinal muito curto: usa sem suavização

    return y_s

if __name__ == "__main__":

    print("\n")

    pasta = "figuras"
    os.makedirs(pasta, exist_ok=True)

    arquivos = [
        "conjunto1.txt",
        "conjunto2.txt",
        "conjunto3.txt",
        "conjunto4.txt",
        "conjunto5.txt",
        "conjunto6.txt",
    ]

    tabela = gerar_tabela_smith()


    for arquivo in arquivos:

        nome_base = os.path.splitext(os.path.basename(arquivo))[0]

        # ── Carregar dados ───────────────────────────────────────
        dados = np.loadtxt(arquivo, delimiter=',')

        y_bruto = dados[:, 0]
        t = dados[:, 1]

        t = np.linspace(t[0], t[-1], len(t))

        # ── Filtragem ────────────────────────────────────────────
        y_dados = _noise_remove(y_bruto)

        A = 1

        # =========================================================
        # 📊 FIGURA 1 — DADOS (SEPARADO)
        # =========================================================
        fig1, ax1 = plt.subplots(figsize=(10, 4))

        ax1.plot(t, y_bruto, color="gray", alpha=0.4, label="Bruto")
        ax1.plot(t, y_dados, color="black", lw=2, label="Filtrado")

        ax1.set_title("Dados Experimentais")
        ax1.set_xlabel("Tempo [s]")
        ax1.set_ylabel("Saída")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"figuras/{nome_base}_dados.png", dpi=300)
        #plt.show()

        # ── Métodos ──────────────────────────────────────────────
        metodos = {
            "Ziegler-Nichols": (*ziegler_nichols(t, y_dados, A), 0),
            "Hägglund": (*hagglund(t, y_dados, A), 0),
            "Smith_1ª Ordem": (*smith_primeira_ordem(t, y_dados, A), 0),
            "Smith_2ª Ordem": smith_segunda_ordem(t, y_dados,tabela, A),
            "Sundaresan": (*sundaresan_krishnaswamy(t, y_dados, A), 0),
            "Mollenkamp": mollenkamp(t, y_dados, A)
        }
        print(metodos)

        # ── Cores fixas ──────────────────────────────────────────
        cores = {
            "Ziegler-Nichols": "tomato",
            "Hägglund": "steelblue",
            "Smith_1ª Ordem": "seagreen",
            "Smith_2ª Ordem": "darkorchid",
            "Sundaresan": "darkorange",
            "Mollenkamp": "brown"
        }

        # ── Avaliação ────────────────────────────────────────────
        resultados = {}

        for nome, (K, tau, theta, zeta) in metodos.items():

            if nome in ["Smith_2ª Ordem", "Mollenkamp"]:
                y_mod = simular_sopdt(K, zeta, tau, theta, t)
            else:
                y_mod = simular_fopdt(K, tau, theta, t)

            res = avaliar_modelo(t, y_dados, y_mod, nome)

            # 🔥 garantir MSE
            if "erro" in res:
                res["MSE"] = np.mean(res["erro"]**2)
            else:
                res["MSE"] = np.mean((y_dados - y_mod)**2)

            resultados[nome] = res

        # =========================================================
        # 📊 FIGURA 2 — SUBPLOTS DOS MÉTODOS
        # =========================================================
        n_metodos = len(metodos)
        cols = 2
        rows = int(np.ceil(n_metodos / cols))

        fig2, axes = plt.subplots(rows, cols, figsize=(12, 8))
        axes = axes.flatten()

        for ax, (nome, (K, tau, theta, zeta)) in zip(axes, metodos.items()):

            if nome in ["Smith_2ª Ordem", "Mollenkamp"]:
                y_mod = simular_sopdt(K, zeta, tau, theta, t)
            else:
                y_mod = simular_fopdt(K, tau, theta, t)

            cor = cores[nome]

            ax.plot(t, y_dados, 'k--', lw=1.5, label="Real")
            ax.plot(t, y_mod, color=cor, lw=2, label=nome)

            ax.set_title(
                f"{nome}\nK={K:.2f}, τ={tau:.2f}, θ={theta:.2f}" +
                (f", ζ={zeta:.2f}" if zeta != 0 else "")
            )

            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        # remover eixos vazios
        for i in range(len(metodos), len(axes)):
            fig2.delaxes(axes[i])

        fig2.suptitle("Comparação dos Métodos", fontsize=14)

        plt.tight_layout()
        #plt.show()
        plt.savefig(f"figuras/{nome_base}_metodos.png", dpi=300)

        # =========================================================
        # 📊 FIGURA 3 — ERROS (ISE, IAE, ITAE, MSE)
        # =========================================================
        nomes = list(resultados.keys())
        cores_lista = [cores[n] for n in nomes]

        ISE = [resultados[n]["ISE"] for n in nomes]
        IAE = [resultados[n]["IAE"] for n in nomes]
        ITAE = [resultados[n]["ITAE"] for n in nomes]
        MSE = [resultados[n]["MSE"] for n in nomes]

        metricas = [
            ("ISE", ISE),
            ("IAE", IAE),
            ("ITAE", ITAE),
            ("MSE", MSE)
        ]

        fig3, axes = plt.subplots(1, 4, figsize=(16, 4))

        for ax, (titulo, valores) in zip(axes, metricas):

            bars = ax.bar(nomes, valores, color=cores_lista)

            ax.set_title(titulo)
            ax.set_xticks(range(len(nomes)))
            ax.set_xticklabels(nomes, rotation=30, ha="right")

            ax.grid(True, axis='y', alpha=0.3)

            # valores nas barras
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width()/2,
                    h,
                    f"{h:.5f}",
                    ha='center',
                    va='bottom',
                    fontsize=8
                )

        fig3.suptitle("Comparação dos Erros por Método", fontsize=14)

        plt.tight_layout()
        #plt.show()
        plt.savefig(f"figuras/{nome_base}_erros.png", dpi=300)

        salvar_tabela_parametros(metodos, nome_base)
        salvar_tabela_erros(resultados, nome_base)
