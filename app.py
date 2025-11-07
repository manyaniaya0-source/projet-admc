# app.py
# Interface Streamlit pour Entropy-AHP pondérée TOPSIS
# Instructions: pip install streamlit pandas numpy openpyxl matplotlib
# puis: streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import io
import matplotlib.pyplot as plt

st.set_page_config(page_title="Entropy–AHP–TOPSIS", layout="wide")

# -------- helper functions --------
def normalize_pij(D):
    # pij = dij / sum_i dij  (colwise)
    sums = D.sum(axis=0)
    return D / sums

def entropy_weights(P):
    # P is pij (alternatives x criteria)
    m = P.shape[0]
    eps = 1e-12
    Z = P / (P.sum(axis=0) + eps)
    e = -(1.0/np.log(m)) * (Z * np.log(Z + eps)).sum(axis=0)
    b = 1 - e
    w = b / b.sum()
    return w, e, b

def combine_entropy_ahp(wej, whj):
    # simple product & normalize (as in article)
    prod = np.array(wej) * np.array(whj)
    return prod / prod.sum()

def topsis(U, benefit_flags):
    # U is weighted normalized matrix (m x n)
    benefit_flags = np.array(benefit_flags)
    m, n = U.shape
    up = np.zeros(n); um = np.zeros(n)
    for j in range(n):
        if benefit_flags[j] == 1:
            up[j] = U[:,j].max()
            um[j] = U[:,j].min()
        else:
            up[j] = U[:,j].min()
            um[j] = U[:,j].max()
    Splus = np.sqrt(((U - up)**2).sum(axis=1))
    Sminus = np.sqrt(((U - um)**2).sum(axis=1))
    phi = Sminus / (Splus + Sminus)
    return phi, Splus, Sminus, up, um

def df_to_excel_bytes(dfs: dict):
    # dfs: dict of name -> dataframe
    import pandas as pd
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, df in dfs.items():
            df.to_excel(writer, sheet_name=name)
    buffer.seek(0)
    return buffer.getvalue()

# -------- UI --------
st.title("Entropy–AHP–TOPSIS — Interface de numérisation des calculs")
st.markdown("Charge la matrice (alternatives × critères), choisis les options puis clique `Calculer`.")

# 1) Upload or use default
uploaded = st.file_uploader("Charger un fichier Excel (optionnel) — la première feuille doit contenir la matrice (index=ligne alt)", type=["xlsx","xls","csv"])
if uploaded:
    try:
        df = pd.read_excel(uploaded, sheet_name=0, index_col=0)
    except Exception:
        df = pd.read_csv(uploaded, index_col=0)
    st.success("Matrice chargée.")
else:
    st.info("Utilisation d'un exemple par défaut (A1..A5 × C1..C7).")
    df = pd.DataFrame([
        [0.95, 36, 0.19, 53, 0.73, 11, 0.93],
        [0.98, 39, 0.17, 52, 0.75, 13, 0.89],
        [0.93, 33, 0.21, 57, 0.69, 11, 0.92],
        [0.91, 37, 0.23, 56, 0.77, 12, 0.87],
        [0.92, 35, 0.16, 51, 0.76, 10, 0.86]
    ], index=["A1","A2","A3","A4","A5"], columns=["C1","C2","C3","C4","C5","C6","C7"])

# 2) Let user edit matrix
st.subheader("1 — Matrice de décision (modifie si besoin)")
edited = st.data_editor(df, num_rows="dynamic")  # Streamlit >=1.21 required
D = edited.astype(float).values
alts = edited.index.tolist()
criteria = edited.columns.tolist()

# 3) Benefit/Cost flags (default as we set earlier)
st.subheader("2 — Type de critères (Bénéfice = 1 / Coût = 0)")
cols = st.columns(len(criteria))
benefit_flags = []
for i,c in enumerate(criteria):
    with cols[i]:
        b = st.selectbox(f"{c}", options=[1,0], index=1 if c in ["C1","C3","C4","C5","C7"] else 0, key=f"b_{c}")
        benefit_flags.append(int(b))

# 4) AHP weights: allow article weights or manual
st.subheader("3 — Poids AHP (2whj) — éditable")
use_article = st.checkbox("Utiliser les poids AHP (article) par défaut", value=True)
if use_article:
    # default from article
    whj = np.array([0.4125,0.3759,0.2116,0.5293,0.4707,0.3917,0.6083])
    if len(criteria) != len(whj):
        whj = np.ones(len(criteria)) / len(criteria)
else:
    txt = st.text_input("Entrer les poids AHP séparés par des virgules (ex: 0.24,0.15, ...)", value=",".join(["{:.4f}".format(1/len(criteria))]*len(criteria)))
    try:
        whj = np.array([float(x.strip()) for x in txt.split(",")])
        if len(whj) != len(criteria):
            st.error("Le nombre de poids doit correspondre au nombre de critères.")
            whj = np.ones(len(criteria))/len(criteria)
    except:
        st.error("Erreur lecture poids — utilisation poids égaux.")
        whj = np.ones(len(criteria))/len(criteria)

# 5) Compute button
if st.button("Calculer"):
    P = normalize_pij(pd.DataFrame(D, index=alts, columns=criteria)).values
    st.subheader("Normalisation (pij)")
    st.dataframe(pd.DataFrame(P, index=alts, columns=criteria))

    # entropy
    wej, e_vals, b_vals = entropy_weights(P)
    st.subheader("Poids d'entropie calculés (wej)")
    st.dataframe(pd.DataFrame({"wej": wej, "entropy_ej": e_vals, "bj": b_vals}, index=criteria))

    # combine
    wcj_comb = combine_entropy_ahp(wej, whj)
    st.subheader("Poids combinés (entropy × AHP) normalisés (wcj)")
    st.dataframe(pd.DataFrame({"wej":wej, "whj":whj, "wcj":wcj_comb}, index=criteria))

    # weighted U
    U = P * wcj_comb
    st.subheader("Matrice pondérée U = pij * wcj")
    st.dataframe(pd.DataFrame(U, index=alts, columns=criteria))

    # TOPSIS
    phi, Splus, Sminus, up, um = topsis(U, benefit_flags)
    df_scores = pd.DataFrame({
        "S+": Splus, "S-": Sminus, "Score φ": phi
    }, index=alts).sort_values("Score φ", ascending=False)
    st.subheader("Résultats TOPSIS (classement)")
    st.dataframe(df_scores)

    # Plots (matplotlib as required)
    st.subheader("Graphique des scores φ")
    fig, ax = plt.subplots(figsize=(6,3))
    ax.bar(df_scores.index, df_scores["Score φ"])
    ax.set_ylim(0,1)
    ax.set_ylabel("Score φ")
    ax.set_title("Classement des alternatives")
    st.pyplot(fig)

    # Radar plot (optionnel simple)
    st.subheader("Radar (résumé par alternative)")
    # compute normalized performance per criterion (for radar, re-normalize U columns 0..1)
    normU = (U - U.min(axis=0)) / (U.max(axis=0) - U.min(axis=0) + 1e-12)
    # show radar for top 1 (example)
    top1 = df_scores.index[0]
    idx_top1 = alts.index(top1)
    values = normU[idx_top1,:].tolist()
    labels = criteria
    N = len(labels)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]
    fig2, ax2 = plt.subplots(figsize=(5,5), subplot_kw=dict(polar=True))
    ax2.plot(angles, values, marker='o')
    ax2.fill(angles, values, alpha=0.25)
    ax2.set_thetagrids(np.degrees(angles[:-1]), labels)
    st.pyplot(fig2)

    # Export Excel with sheets
    dfs = {
        "Decision_Matrix": pd.DataFrame(D, index=alts, columns=criteria),
        "Normalized_P": pd.DataFrame(P, index=alts, columns=criteria),
        "Entropy_Weights": pd.DataFrame({"entropy_ej": e_vals, "bj": b_vals, "wej": wej}, index=criteria),
        "AHP_whj": pd.DataFrame({"whj": whj}, index=criteria),
        "Combined_wcj": pd.DataFrame({"wcj": wcj_comb}, index=criteria),
        "Weighted_U": pd.DataFrame(U, index=alts, columns=criteria),
        "TOPSIS_Result": df_scores
    }
    xlsx_bytes = df_to_excel_bytes(dfs)
    st.download_button("Télécharger les résultats (Excel)", data=xlsx_bytes, file_name="entropy_ahp_topsis_results.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.markdown("---")
st.caption("Si tu veux, je peux personnaliser l'app (ajouter saisie de matrices AHP, visualisations supplémentaires, ou déployer l'app).")
