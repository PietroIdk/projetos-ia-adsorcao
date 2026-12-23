from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split

# =============================================================================
# 1. CONFIGURAÇÕES DO EXPERIMENTO 
# =============================================================================
ROOT = Path(__file__).resolve().parents[1]
CAMINHO_PLANILHA = ROOT / "dados" / "Dados de 300 MOFs para Rede Neural.xlsx"
ABA = "trabalho_MOFs"

FEATURES = [
    "void fraction",
    "pore volume (cm3/g)",
    "Density (g/cm3)",
    "GSA (m2/g)",
    "PLD",
    "LCD",
]
COLUNA_ALVO = "Adsorcao (5.8bar e 280K)"

N_ARVORES = 500
PROPORCAO_TESTE = 0.2
RANDOM_STATE = 42
N_FOLDS_CV = 5


def calcular_metricas(y_real, y_previsto):
    """Calcula R², MAE, RMSE e WAPE."""
    y_real = np.asarray(y_real, dtype="float64")
    y_previsto = np.asarray(y_previsto, dtype="float64")

    r2 = r2_score(y_real, y_previsto)
    mae = mean_absolute_error(y_real, y_previsto)
    rmse = np.sqrt(mean_squared_error(y_real, y_previsto))
    wape = np.abs(y_real - y_previsto).sum() / np.abs(y_real).sum() * 100

    return {"R2": r2, "MAE": mae, "RMSE": rmse, "WAPE (%)": wape}


def main():
    # =========================================================================
    # 2. LEITURA E PREPARAÇÃO DOS DADOS
    # =========================================================================
    df = pd.read_excel(CAMINHO_PLANILHA, sheet_name=ABA)
    df.columns = [str(col).strip() for col in df.columns]  # remove espaços extras
    X = df[FEATURES]
    y = df[COLUNA_ALVO]

    # Divisão em treino (80%) e teste (20%)
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=PROPORCAO_TESTE, random_state=RANDOM_STATE
    )

    # =========================================================================
    # 3. TREINAMENTO DO RANDOM FOREST
    # =========================================================================
    modelo = RandomForestRegressor(
        n_estimators=N_ARVORES,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    modelo.fit(X_treino, y_treino)

    # Previsões
    y_pred_treino = modelo.predict(X_treino)
    y_pred_teste = modelo.predict(X_teste)

    # =========================================================================
    # 4. AVALIAÇÃO (TREINO, TESTE E VALIDAÇÃO CRUZADA 5-FOLD)
    # =========================================================================
    metricas_treino = calcular_metricas(y_treino, y_pred_treino)
    metricas_teste = calcular_metricas(y_teste, y_pred_teste)

    cv = KFold(n_splits=N_FOLDS_CV, shuffle=True, random_state=RANDOM_STATE)
    modelo_cv = RandomForestRegressor(
        n_estimators=N_ARVORES,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    scores_cv = cross_validate(
        modelo_cv,
        X,
        y,
        cv=cv,
        scoring={
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
        },
        n_jobs=-1,
    )

    print(f"Total de amostras: {len(df)} (Treino: {len(X_treino)} | Teste: {len(X_teste)})\n")

    print("=== Métricas de Treino ===")
    for nome, valor in metricas_treino.items():
        print(f"  {nome}: {valor:.4f}")

    print("\n=== Métricas de Teste ===")
    for nome, valor in metricas_teste.items():
        print(f"  {nome}: {valor:.4f}")

    print(f"\n=== Validação Cruzada ({N_FOLDS_CV} folds) ===")
    print(f"  R2:   {scores_cv['test_r2'].mean():.4f} ± {scores_cv['test_r2'].std():.4f}")
    print(f"  MAE:  {(-scores_cv['test_mae']).mean():.4f} ± {(-scores_cv['test_mae']).std():.4f}")
    print(f"  RMSE: {(-scores_cv['test_rmse']).mean():.4f} ± {(-scores_cv['test_rmse']).std():.4f}")

    # =========================================================================
    # 5. IMPORTÂNCIA DAS VARIÁVEIS (FEATURE IMPORTANCE)
    # =========================================================================
    importancias = pd.DataFrame({
        "variavel": FEATURES,
        "importancia": modelo.feature_importances_,
    }).sort_values("importancia", ascending=False)

    print("\n=== Importância das Variáveis ===")
    for _, linha in importancias.iterrows():
        print(f"  {linha['variavel']:<22} {linha['importancia'] * 100:.2f}%")

    fig_imp, ax_imp = plt.subplots(figsize=(8, 5))
    importancias.plot.barh(ax=ax_imp)
    ax_imp.set(xlabel="Importância", title="Importância dos descritores")
    fig_imp.tight_layout()
    fig_imp.savefig(Path(__file__).resolve().parent / "importancia_descritores.png", dpi=160)
    plt.close(fig_imp)

    # =========================================================================
    # 6. GRÁFICO: VALORES REAIS VS. PREVISTOS
    # =========================================================================
    limite_sup = max(y.max(), y_pred_treino.max(), y_pred_teste.max()) * 1.05

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_treino, y_pred_treino, color="green", alpha=0.55, label=f"Treino (N={len(y_treino)})")
    ax.scatter(y_teste, y_pred_teste, color="red", alpha=0.70, label=f"Teste (N={len(y_teste)})")
    ax.plot([0, limite_sup], [0, limite_sup], linestyle="--", color="black", label="Ideal (y = x)")

    ax.set_xlim(0, limite_sup)
    ax.set_ylim(0, limite_sup)
    ax.set_xlabel("Adsorção real — método exato (GCMC)")
    ax.set_ylabel("Adsorção prevista — Random Forest")
    ax.set_title("Replicação MOFs — Metano (T = 280 K, P = 5.8 bar)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    caminho_grafico = Path(__file__).resolve().parent / "grafico_real_vs_previsto.png"
    fig.savefig(caminho_grafico, dpi=160)
    print(f"\nGráfico salvo em: {caminho_grafico}")
    plt.show()

if __name__ == "__main__":
    main()