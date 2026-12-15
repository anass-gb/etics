"""Benchmark scientifique M0–M7 : lu exclusivement dans results/*.json (rien n'est saisi à la main)."""
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from etics.config import ROOT
from etics.ui import core

RES = ROOT / "results"
METRICS = [("f1", "F1"), ("precision", "Précision"), ("recall", "Rappel"), ("accuracy", "Accuracy")]


def load(name: str) -> dict | None:
    p = RES / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def page() -> None:
    core.header("Benchmark scientifique", "Modèles M1 à M7 · splits officiels · seuils choisis sur validation · IC 95 % bootstrap apparié")
    tasks = {"unfair_tos": ("Clauses abusives (LexGLUE unfair_tos)", load("unfair_tos")),
             "civil_comments": ("Toxicité langagière (Civil Comments)", load("civil_comments")),
             "cuad": ("Contrats — RAG et extraction (CUAD)", load("cuad")),
             "calibration": ("Calibration du score ETICS", load("calibration"))}
    available = {k: v for k, v in tasks.items() if v[1]}
    if not available:
        st.info("Aucun résultat d'évaluation disponible. Lancez les scripts `python -m eval.*` (voir README).")
        return
    missing = [v[0] for k, v in tasks.items() if not v[1]]
    if missing:
        st.caption("Évaluations non encore disponibles : " + ", ".join(missing) + ".")
    tabs = st.tabs([v[0] for v in available.values()])
    for tab, (key, (_, res)) in zip(tabs, available.items()):
        with tab:
            {"cuad": cuad, "calibration": calibration}.get(key, lambda r: classification(key, r))(res)


def binary_of(key: str, block: dict | None) -> dict | None:
    if not block:
        return None
    b = dict(block.get("binary") if key == "unfair_tos" else block)
    if "accuracy" not in b and "confusion" in b:
        (tn, fp), (fn, tp) = b["confusion"]
        b["accuracy"] = (tn + tp) / max(1, tn + fp + fn + tp)  # calculée à partir de la matrice de confusion enregistrée
    return b


def classification(key: str, res: dict) -> None:
    models = {n: m for n, m in res["models"].items() if not n.startswith("M0")}  # baseline Dummy retirée de l'affichage (reste dans results/)
    usable = {n: m for n, m in models.items() if "sample" in m and m.get("coverage", 1.0) >= 1.0}
    excluded = [n for n in models if n not in usable]
    pos = res.get("sample_unfair", res.get("sample_toxic"))
    st.markdown(f"<div class='e-muted'>Échantillon commun : <b>{res['n_sample']}</b> exemples du test officiel "
                f"({pos} positifs) · test complet : <b>{res['n_test']}</b> · évalué le {res['date']} · seed {res['seed']}"
                + (" · tâche multilabel (8 catégories) ; métriques binaires = « au moins une clause abusive »"
                   if key == "unfair_tos" else "") + "</div>", unsafe_allow_html=True)
    if excluded:
        st.warning("Exclus des comparaisons (couverture incomplète ou non exécutés) : " + ", ".join(
            f"{n} ({models[n].get('coverage', 0):.0%})" if "coverage" in models[n] else n for n in excluded))
    rows = []
    for n, m in usable.items():
        b = binary_of(key, m["sample"])
        boot = m["sample"].get("binary_f1_boot") or m["sample"].get("f1_boot")
        row = {"Modèle": n, "Famille": "LLM" if m["family"] == "llm" else "Classique"}
        for k, label in METRICS:
            if k in b:
                row[label] = b[k]
        row["F1 IC95 bas"], row["F1 IC95 haut"] = boot["ci95"]
        if key == "unfair_tos":
            row["Macro-F1 (8 cat.)"] = m["sample"]["macro_f1"]
            row["Micro-F1 (8 cat.)"] = m["sample"]["micro_f1"]
        d = boot.get("diff_vs_ref")
        row["Δ F1 vs M1"] = d["value"] if d else None
        row["Δ significatif"] = None if not d else ("oui" if d["ci95"][0] > 0 or d["ci95"][1] < 0 else "non")
        rows.append(row)
    table = pd.DataFrame(rows)
    num = table.select_dtypes("number").columns
    st.dataframe(table.style.format({c: "{:.3f}" for c in num}, na_rep="—"), hide_index=True, width="stretch")

    a, b = st.columns(2)
    present = [label for _, label in METRICS if label in table]
    long = table.assign(Code=table.Modèle.str.split(" ").str[0]).melt("Code", present, var_name="Métrique", value_name="Valeur")
    fig = px.bar(long, x="Code", y="Valeur", color="Métrique", barmode="group", range_y=[0, 1],
                 color_discrete_sequence=["#1f3a5f", "#5b6b7c", "#8a96a3", "#c4cad1"])
    a.plotly_chart(core.plotly_layout(fig.update_layout(title="Métriques (classe positive, échantillon commun)", xaxis_title=""), 360),
                   width="stretch")
    fig = go.Figure(go.Bar(x=table["F1"] if "F1" in table else [], y=table.Modèle, orientation="h",
                           marker_color=[core.PALETTE["slate"] if f == "LLM" else core.PALETTE["navy"] for f in table.Famille],
                           error_x=dict(type="data", symmetric=False, array=table["F1 IC95 haut"] - table["F1"],
                                        arrayminus=table["F1"] - table["F1 IC95 bas"])))
    fig.update_yaxes(autorange="reversed")
    b.plotly_chart(core.plotly_layout(fig.update_layout(title="F1 avec intervalle de confiance à 95 %", xaxis_range=[0, 1]), 360),
                   width="stretch")

    a, b = st.columns(2)
    with a:
        sel = st.selectbox("Matrice de confusion", list(usable), key=f"cm_{key}")
        cm = binary_of(key, usable[sel]["sample"])["confusion"]
        labels = ["Loyale", "Abusive"] if key == "unfair_tos" else ["Non toxique", "Toxique"]
        fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, text=cm, texttemplate="%{text}", showscale=False,
                                   colorscale=[[0, "#f5f6f8"], [1, "#1f3a5f"]]))
        fig.update_layout(xaxis_title="Prédit", yaxis_title="Réel")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(core.plotly_layout(fig, 320), width="stretch")
    with b:
        rocs = {n: binary_of(key, m.get("full_test"))["roc_curve"] for n, m in models.items()
                if m.get("full_test") and "roc_curve" in (binary_of(key, m.get("full_test")) or {})}
        if rocs:
            fig = go.Figure([go.Scatter(x=r["fpr"], y=r["tpr"], mode="lines",
                                        name=f"{n.split(' ')[0]} (AUC {binary_of(key, models[n]['full_test'])['roc_auc']:.3f})")
                             for n, r in rocs.items()])
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color="#c4cad1"))
            fig.update_layout(title="Courbes ROC (test complet, modèles à score)", xaxis_title="Taux de faux positifs",
                              yaxis_title="Taux de vrais positifs")
            st.plotly_chart(core.plotly_layout(fig, 360), width="stretch")
        else:
            st.caption("Courbes ROC : non disponibles dans ce fichier de résultats (modèles LLM sans score continu).")

    pts = []
    for n, m in usable.items():
        f1 = binary_of(key, m["sample"])["f1"]
        if m["family"] == "llm" and m.get("latency_s_per_call_mean"):
            pts.append((n, 1000 * m["latency_s_per_call_mean"] / m["batch"], f1, "LLM"))
        elif "latency_ms_per_item" in m:
            pts.append((n, m["latency_ms_per_item"], f1, "Classique"))
    if pts:
        p = pd.DataFrame(pts, columns=["Modèle", "Latence (ms/exemple)", "F1", "Famille"])
        fig = px.scatter(p, x="Latence (ms/exemple)", y="F1", color="Famille", text=p.Modèle.str.split(" ").str[0],
                         log_x=True, range_y=[0, 1], color_discrete_map={"LLM": core.PALETTE["slate"], "Classique": core.PALETTE["navy"]})
        fig.update_traces(textposition="top center", marker_size=11)
        st.plotly_chart(core.plotly_layout(fig.update_layout(title="Compromis latence / performance (échelle log)"), 340),
                        width="stretch")
        st.caption("Latence LLM = latence moyenne par appel ÷ taille du lot ; mesurée sur les appels réels (hors cache).")

    full = [{"Modèle": n, "Macro-F1": m["full_test"]["macro_f1"], "Micro-F1": m["full_test"]["micro_f1"],
             "F1 binaire": m["full_test"]["binary"]["f1"]} if key == "unfair_tos" else
            {"Modèle": n, "F1": m["full_test"]["f1"], "Précision": m["full_test"]["precision"],
             "Rappel": m["full_test"]["recall"], "ROC-AUC": m["full_test"].get("roc_auc"),
             "AP": m["full_test"].get("average_precision")}
            for n, m in models.items() if m.get("full_test")]
    if full:
        with st.expander(f"Modèles classiques sur le test complet ({res['n_test']} exemples)"):
            f = pd.DataFrame(full)
            st.dataframe(f.style.format({c: "{:.3f}" for c in f.select_dtypes("number").columns}, na_rep="—"),
                         hide_index=True, width="stretch")
    llm = [{"Modèle": n, "Appels réels": m["calls_live"], "Appels en cache": m["calls_cached"],
            "Lots en échec": m["failed_batches"], "Jetons entrée": m["prompt_tokens"], "Jetons sortie": m["completion_tokens"],
            "Sorties invalides": m["invalid_outputs"], "Labels hors schéma": m.get("out_of_schema", 0),
            "Couverture": f"{m.get('coverage', 0):.0%}"} for n, m in models.items() if m.get("family") == "llm" and "calls_live" in m]
    if llm:
        with st.expander("Consommation API et sorties invalides (hallucinations de format)"):
            st.dataframe(pd.DataFrame(llm), hide_index=True, width="stretch")
            st.caption("Les jetons ne sont comptés que pour les appels dont l'usage a été enregistré par le client.")


def cuad(res: dict) -> None:
    st.markdown(f"<div class='e-muted'>Split officiel test : {res['n_contracts_test']} contrats · évalué le {res['date']}</div>",
                unsafe_allow_html=True)
    ret = pd.DataFrame({n: r for n, r in res["retrieval"].items() if not n.startswith("M0")}).T
    ks = [c for c in ret.columns if c.startswith("recall@")]
    a, b = st.columns([1.1, 1])
    fig = go.Figure([go.Scatter(x=[int(k.split("@")[1]) for k in ks], y=ret.loc[n, ks].astype(float), mode="lines+markers", name=n)
                     for n in ret.index])
    a.plotly_chart(core.plotly_layout(fig.update_layout(title="Recherche de passages : Recall@k", xaxis_title="k",
                                                        yaxis_range=[0, 1]), 330), width="stretch")
    b.dataframe(ret.rename_axis("Récupérateur").reset_index().style.format({c: "{:.3f}" for c in ks + ["mrr@10"]}),
                hide_index=True, width="stretch")
    ex = {n: r for n, r in res.get("extraction", {}).items() if isinstance(r, dict) and "n_questions" in r}
    if ex:
        st.subheader("Extraction de clauses par LLM")
        rows = [{"Mode": n, "Questions": r["n_questions"], "Réponses trouvées": r["answer_found_rate"],
                 "F1 jetons": r["mean_token_f1_answerable"], "Abstentions correctes": r["correct_abstention_rate"],
                 "Citations hallucinées": r["hallucinated_quote_rate"], "Citations réalignées": r["aligned_quote_rate"],
                 "Latence (s/appel)": r["latency_s_per_call_mean"], "Jetons entrée": r["prompt_tokens"]} for n, r in ex.items()]
        t = pd.DataFrame(rows)
        st.dataframe(t.style.format({c: "{:.2f}" for c in t.select_dtypes("number").columns if c not in ("Questions", "Jetons entrée")},
                                    na_rep="—"), hide_index=True, width="stretch")


def calibration(res: dict) -> None:
    v, t = res["validation"], res["test_sample"]
    st.markdown(f"<div class='e-muted'>Moteur réel de l'application ({res['model']}) appliqué phrase par phrase à "
                f"unfair_tos. Ajustement sur <b>{v['n_scored']}</b> phrases du split validation ({v['n_positive']} abusives) ; "
                f"mesure sur l'échantillon commun du test (<b>{t['n_scored']}</b> phrases, {t['n_positive']} abusives), "
                f"seuil et calibrateur figés. Évalué le {res['date']}.</div>", unsafe_allow_html=True)
    c = st.columns(4)
    f_cfg, f_val = t["f1_configured"], t["f1_validation_threshold"]
    core.kpi(c[0], f"F1 test · seuil {t['configured_threshold']}", f"{f_cfg['value']:.3f}",
             f"IC95 [{f_cfg['ci95'][0]:.3f} ; {f_cfg['ci95'][1]:.3f}]")
    d = f_val["diff_vs_ref"]
    core.kpi(c[1], f"F1 test · seuil validation {v['best_threshold']}", f"{f_val['value']:.3f}",
             f"Δ {d['value']:+.3f} IC95 [{d['ci95'][0]:+.3f} ; {d['ci95'][1]:+.3f}]")
    core.kpi(c[2], "ECE brut → isotone", f"{t['ece_raw']:.3f} → {t['ece_isotonic']:.3f}", "erreur de calibration (test)")
    core.kpi(c[3], "Brier brut → isotone", f"{t['brier_raw']:.3f} → {t['brier_isotonic']:.3f}", "plus bas = mieux")
    a, b = st.columns(2)
    sw = pd.DataFrame(v["threshold_sweep"])
    fig = px.line(sw, x="threshold", y="f1", markers=True, labels={"threshold": "Seuil de gravité", "f1": "F1 (validation)"},
                  color_discrete_sequence=[core.PALETTE["navy"]])
    fig.add_vline(x=t["configured_threshold"], line_dash="dot", line_color="#8a96a3")
    a.plotly_chart(core.plotly_layout(fig.update_layout(title="Choix du seuil sur la validation", yaxis_range=[0, 1]), 320),
                   width="stretch")
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="#c4cad1"), name="Parfait"))
    for name, rel, color in [("Score brut", t["reliability_raw"], core.PALETTE["navy"]),
                             ("Isotone", t["reliability_isotonic"], core.PALETTE["slate"])]:
        fig.add_trace(go.Scatter(x=[r["mean_score"] for r in rel], y=[r["observed_rate"] for r in rel], mode="lines+markers",
                                 name=name, line=dict(color=color), text=[f"n={r['n']}" for r in rel]))
    b.plotly_chart(core.plotly_layout(fig.update_layout(title="Diagramme de fiabilité (test)", xaxis_title="Score moyen",
                                                        yaxis_title="Taux réel de clauses abusives"), 320), width="stretch")
    st.caption("Décision : le seuil optimal de la validation n'améliore pas significativement le F1 sur le test "
               "(l'IC de la différence contient 0) ; le seuil configuré est conservé. Le score brut est surconfiant : "
               "il reste présenté comme un indicateur ordinal de gravité, non comme une probabilité. Le calibrateur "
               "isotone n'est valable que pour des clauses de CGU en anglais (domaine d'ajustement).")
