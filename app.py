# ============================================================
# 🎛️ APP STREAMLIT — MAINTENANCE PRÉDICTIVE
# Interface moderne · Rapport détaillé · Export CSV
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io
from datetime import datetime

# ============================================================
# CONFIG PAGE
# ============================================================
st.set_page_config(
    page_title="PredictMaint — Maintenance Prédictive",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# CSS PERSONNALISÉ — Design moderne, responsive, attractif
# ============================================================
st.markdown("""
<style>
  /* ── Import Google Fonts ── */
  @import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;700&display=swap');

  /* ── Reset global ── */
  * { font-family: 'Barlow', sans-serif !important; }
  code, .mono { font-family: 'JetBrains Mono', monospace !important; }

  /* ── Background principal ── */
  .stApp {
    background: linear-gradient(135deg, #0a0d14 0%, #0d1117 50%, #0a1628 100%);
    min-height: 100vh;
  }

  .block-container {
    padding: 1.5rem 2.5rem 2rem !important;
    max-width: 1400px !important;
  }

  /* ── Header principal ── */
  .main-header {
    background: linear-gradient(135deg, #1a3a6b 0%, #0d2347 100%);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    border: 1px solid rgba(77,171,247,0.2);
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
  }

  .main-header h1 {
    color: #ffffff !important;
    font-size: 1.8rem !important;
    font-weight: 800 !important;
    margin: 0 !important;
    letter-spacing: -0.02em;
  }

  .main-header p {
    color: rgba(255,255,255,0.6) !important;
    font-size: 0.85rem !important;
    margin: 0.25rem 0 0 !important;
    font-family: 'JetBrains Mono', monospace !important;
  }

  .header-badges {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
  }

  .badge {
    background: rgba(79,240,183,0.15);
    border: 1px solid rgba(79,240,183,0.3);
    color: #4ff0b7;
    padding: 0.3rem 0.8rem;
    border-radius: 100px;
    font-size: 0.75rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace !important;
    white-space: nowrap;
  }

  .badge.blue {
    background: rgba(77,171,247,0.15);
    border-color: rgba(77,171,247,0.3);
    color: #4dabf7;
  }

  .badge.gold {
    background: rgba(232,184,75,0.15);
    border-color: rgba(232,184,75,0.3);
    color: #e8b84b;
  }

  /* ── Cards ── */
  .card {
    background: #111520;
    border: 1px solid #1c2535;
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.3s;
  }

  .card:hover { border-color: rgba(77,171,247,0.3); }

  .card-title {
    color: #4dabf7;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace !important;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }

  /* ── Risk gauge card ── */
  .risk-card {
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    margin-bottom: 1rem;
    border: 2px solid;
    transition: all 0.5s;
  }

  .risk-low    { background: rgba(0,229,160,0.08);  border-color: rgba(0,229,160,0.4);  }
  .risk-medium { background: rgba(255,184,48,0.08); border-color: rgba(255,184,48,0.4); }
  .risk-high   { background: rgba(255,124,42,0.08); border-color: rgba(255,124,42,0.4); }
  .risk-crit   { background: rgba(255,59,92,0.1);   border-color: rgba(255,59,92,0.5);  }

  .risk-pct-low    { color: #00e5a0; font-size: 3.5rem; font-weight: 800; line-height: 1; }
  .risk-pct-medium { color: #ffb830; font-size: 3.5rem; font-weight: 800; line-height: 1; }
  .risk-pct-high   { color: #ff7c2a; font-size: 3.5rem; font-weight: 800; line-height: 1; }
  .risk-pct-crit   { color: #ff3b5c; font-size: 3.5rem; font-weight: 800; line-height: 1; }

  .risk-label { font-size: 1.1rem; font-weight: 700; margin-top: 0.5rem; }
  .risk-sub   { font-size: 0.8rem; opacity: 0.7; margin-top: 0.25rem; font-family: 'JetBrains Mono', monospace !important; }

  /* ── Metric chips ── */
  .metrics-row {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 0.75rem;
    margin-bottom: 1rem;
  }

  .metric-chip {
    background: #131920;
    border: 1px solid #1c2535;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    text-align: center;
  }

  .metric-chip-label {
    font-size: 0.62rem;
    color: #5a6a8a;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-family: 'JetBrains Mono', monospace !important;
    margin-bottom: 0.3rem;
  }

  .metric-chip-value {
    font-size: 1.2rem;
    font-weight: 800;
    color: #4dabf7;
    font-family: 'JetBrains Mono', monospace !important;
  }

  /* ── Anticipation bar ── */
  .anticipation-card {
    background: #111520;
    border: 1px solid #1c2535;
    border-radius: 14px;
    padding: 1.25rem;
    margin-bottom: 1rem;
  }

  .progress-bar-bg {
    height: 8px;
    background: #1c2535;
    border-radius: 100px;
    overflow: hidden;
    margin: 0.5rem 0;
  }

  .progress-bar-fill {
    height: 100%;
    border-radius: 100px;
    transition: width 1s ease;
  }

  /* ── Recommandations ── */
  .reco-item {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    background: #131920;
    border: 1px solid #1c2535;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    font-size: 0.9rem;
    color: #dde4f0;
    line-height: 1.5;
  }

  /* ── Rapport ── */
  .report-section {
    background: linear-gradient(135deg, #0d1117, #111520);
    border: 1px solid #1c2535;
    border-radius: 16px;
    padding: 2rem;
    margin-top: 1.5rem;
  }

  .report-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1.5rem;
    padding-bottom: 1rem;
    border-bottom: 2px solid rgba(77,171,247,0.2);
    flex-wrap: wrap;
    gap: 1rem;
  }

  .report-title {
    font-size: 1.3rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.02em;
  }

  .report-date {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.75rem;
    color: #5a6a8a;
  }

  .report-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin-bottom: 1.5rem;
  }

  .report-kpi {
    background: #0a0d14;
    border: 1px solid #1c2535;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
  }

  .report-kpi-label {
    font-size: 0.65rem;
    color: #5a6a8a;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-family: 'JetBrains Mono', monospace !important;
    margin-bottom: 0.4rem;
  }

  .report-kpi-value {
    font-size: 1.5rem;
    font-weight: 800;
    font-family: 'JetBrains Mono', monospace !important;
  }

  .report-section-title {
    font-size: 0.85rem;
    font-weight: 700;
    color: #4dabf7;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin: 1.25rem 0 0.75rem;
    font-family: 'JetBrains Mono', monospace !important;
  }

  .report-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
  }

  .report-table th {
    background: rgba(77,171,247,0.1);
    color: #4dabf7;
    padding: 0.6rem 1rem;
    text-align: left;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-family: 'JetBrains Mono', monospace !important;
  }

  .report-table td {
    padding: 0.6rem 1rem;
    color: #dde4f0;
    border-bottom: 1px solid rgba(28,37,53,0.8);
  }

  .report-table tr:hover td { background: rgba(77,171,247,0.04); }

  /* ── Sliders Streamlit ── */
  .stSlider label {
    color: #8892a4 !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
  }

  .stSlider [data-baseweb="slider"] div[role="slider"] {
    background: #4dabf7 !important;
    border-color: #4dabf7 !important;
    box-shadow: 0 0 8px #4dabf7 !important;
  }

  /* ── Radio buttons ── */
  .stRadio label { color: #8892a4 !important; }
  .stRadio [data-baseweb="radio"] div:first-child {
    border-color: #4dabf7 !important;
  }

  /* ── Bouton principal ── */
  .stButton > button {
    background: linear-gradient(135deg, #00e5a0, #4dabf7) !important;
    color: #060810 !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 800 !important;
    font-size: 1rem !important;
    padding: 0.75rem !important;
    letter-spacing: 0.05em !important;
    transition: all 0.3s !important;
    box-shadow: 0 4px 20px rgba(0,229,160,0.3) !important;
  }

  .stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(0,229,160,0.5) !important;
  }

  /* ── Download button ── */
  .stDownloadButton > button {
    background: rgba(77,171,247,0.15) !important;
    color: #4dabf7 !important;
    border: 1px solid rgba(77,171,247,0.4) !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
  }

  /* ── Divider ── */
  hr { border-color: #1c2535 !important; }

  /* ── Textes généraux ── */
  h1,h2,h3 { color: #ffffff !important; }
  p, .stMarkdown { color: #8892a4 !important; }

  /* ── Section labels ── */
  .section-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #4dabf7;
    font-family: 'JetBrains Mono', monospace !important;
    margin-bottom: 0.5rem;
    display: block;
  }

  /* ── Responsive ── */
  @media (max-width: 768px) {
    .block-container { padding: 1rem !important; }
    .main-header { flex-direction: column; }
    .report-grid { grid-template-columns: 1fr; }
    .metrics-row { grid-template-columns: 1fr; }
  }
</style>
""", unsafe_allow_html=True)

# ============================================================
# CHARGEMENT DU MODÈLE
# ============================================================
@st.cache_resource
def load_model():
    return joblib.load('model.pkl')

best_rf = load_model()

# ============================================================
# HEADER PRINCIPAL
# ============================================================
st.markdown("""
<div class="main-header">
  <div>
    <h1>⚙️ PredictMaint</h1>
    <p>Système de Maintenance Prédictive Industrielle · AI4I 2020</p>
  </div>
  <div class="header-badges">
    <span class="badge">✅ Modèle actif</span>
    <span class="badge blue">Random Forest</span>
    <span class="badge gold">AUC-ROC : 0.984</span>
    <span class="badge">10 000 obs.</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# LAYOUT PRINCIPAL : 2 colonnes
# ============================================================
col_left, col_right = st.columns([1, 1.6], gap="large")

# ══════════════════════════════════════════════════════════════
# COLONNE GAUCHE — Paramètres capteurs
# ══════════════════════════════════════════════════════════════
with col_left:
    st.markdown('<span class="section-label">📡 Paramètres capteurs</span>', unsafe_allow_html=True)

    # Sliders
    at = st.slider("🌡️ Température air (K)",
                   min_value=295.0, max_value=305.0, value=300.0, step=0.1)
    pt = st.slider("🔥 Température process (K)",
                   min_value=305.0, max_value=315.0, value=310.0, step=0.1)
    r  = st.slider("⚙️ Vitesse rotation (RPM)",
                   min_value=1000, max_value=3000, value=1500, step=10)
    t  = st.slider("💪 Couple moteur (Nm)",
                   min_value=3.0, max_value=80.0, value=40.0, step=0.5)
    w  = st.slider("🔧 Usure de l'outil (min)",
                   min_value=0, max_value=253, value=100, step=1)

    type_val = st.radio("🏭 Type de machine",
                        options=['L — Low', 'M — Medium', 'H — High'],
                        index=1, horizontal=True)
    type_val = type_val[0]

    # ── Features dérivées (calculées en temps réel) ──────────
    dt  = pt - at
    pw  = t * (r * 2 * np.pi / 60)
    wti = w * t
    tpr = t / (r + 1)
    type_l = 1 if type_val == 'L' else 0
    type_m = 1 if type_val == 'M' else 0

    # Chips features
    st.markdown("""
    <div style="margin-top:1rem;">
      <span class="section-label">🔬 Features calculées</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metrics-row">
      <div class="metric-chip">
        <div class="metric-chip-label">ΔT interne</div>
        <div class="metric-chip-value">{dt:.1f} K</div>
      </div>
      <div class="metric-chip">
        <div class="metric-chip-label">Puissance</div>
        <div class="metric-chip-value">{pw:.0f} W</div>
      </div>
      <div class="metric-chip">
        <div class="metric-chip-label">Wear×Torque</div>
        <div class="metric-chip-value">{wti:.0f}</div>
      </div>
      <div class="metric-chip">
        <div class="metric-chip-label">T / RPM</div>
        <div class="metric-chip-value">{tpr:.4f}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮 LANCER LA PRÉDICTION", use_container_width=True)

# ══════════════════════════════════════════════════════════════
# COLONNE DROITE — Résultats
# ══════════════════════════════════════════════════════════════
with col_right:
    st.markdown('<span class="section-label">📊 Résultats de l\'analyse</span>', unsafe_allow_html=True)

    if not predict_btn:
        st.markdown("""
        <div class="card" style="text-align:center; padding:3rem;">
          <div style="font-size:3rem; margin-bottom:1rem;">⚙️</div>
          <div style="color:#5a6a8a; font-family:'JetBrains Mono',monospace; font-size:0.85rem;">
            Configurez les paramètres et lancez la prédiction
          </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        # ── DataFrame pour le modèle ─────────────────────────
        machine = pd.DataFrame([[at, pt, r, t, w,
                                  dt, pw, wti, tpr,
                                  type_l, type_m]],
            columns=[
                'Air temperature [K]', 'Process temperature [K]',
                'Rotational speed [rpm]', 'Torque [Nm]',
                'Tool wear [min]', 'delta_temp', 'power_W',
                'wear_torque_index', 'torque_per_rpm',
                'Type_L', 'Type_M'
            ])

        # ── Prédiction ───────────────────────────────────────
        proba = best_rf.predict_proba(machine)[0][1] * 100

        # ── Niveaux de risque ────────────────────────────────
        if proba < 20:
            risk_class = "low";    risk_label = "✅ RISQUE FAIBLE"
            risk_color = "#00e5a0"; risk_sub = "Machine en bonne santé"
            reco = [
                ("✔️", "Continuer la production normalement"),
                ("✔️", "Prochaine inspection selon planning standard"),
                ("✔️", "Aucune action immédiate requise"),
            ]
        elif proba < 50:
            risk_class = "medium"; risk_label = "⚠️ RISQUE MODÉRÉ"
            risk_color = "#ffb830"; risk_sub = "Surveillance recommandée"
            reco = [
                ("🔍", "Surveiller l'usure de l'outil de près"),
                ("📅", "Planifier une inspection dans les 48h"),
                ("📊", "Augmenter la fréquence de relevé des capteurs"),
                ("📝", "Documenter l'évolution des paramètres"),
            ]
        elif proba < 75:
            risk_class = "high";   risk_label = "🔶 RISQUE ÉLEVÉ"
            risk_color = "#ff7c2a"; risk_sub = "Intervention planifiée sous 24h"
            reco = [
                ("⚠️", "Réduire la charge de travail de la machine"),
                ("🔧", "Inspection technique dans les 24h"),
                ("🔄", "Préparer le remplacement de l'outil"),
                ("👷", "Alerter le responsable maintenance"),
            ]
        else:
            risk_class = "crit";   risk_label = "🚨 RISQUE CRITIQUE"
            risk_color = "#ff3b5c"; risk_sub = "Arrêt machine recommandé"
            reco = [
                ("🛑", "ARRÊT MACHINE recommandé immédiatement"),
                ("🔧", "Intervention maintenance d'urgence"),
                ("🔄", "Remplacer l'outil MAINTENANT"),
                ("📋", "Vérifier tous les composants critiques"),
                ("👷", "Contacter le responsable de site"),
            ]

        # ── Jauge de risque ──────────────────────────────────
        st.markdown(f"""
        <div class="risk-card risk-{risk_class}">
          <div class="risk-pct-{risk_class}">{proba:.1f}%</div>
          <div class="risk-label" style="color:{risk_color};">{risk_label}</div>
          <div class="risk-sub">{risk_sub}</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Anticipation ─────────────────────────────────────
        seuil_alerte = 70
        minutes_restantes = None
        for usure_f in range(int(w), 254):
            wti_f = usure_f * t
            mf = pd.DataFrame([[at, pt, r, t, usure_f,
                                  dt, pw, wti_f, tpr,
                                  type_l, type_m]],
                              columns=machine.columns)
            if best_rf.predict_proba(mf)[0][1] * 100 >= seuil_alerte:
                minutes_restantes = usure_f - w
                break

        wear_pct = int(w / 253 * 100)
        grad_color = f"linear-gradient(90deg, {risk_color}, #4dabf7)"

        if proba >= 70:
            anticipation_html = f'<div style="color:#ff3b5c;font-weight:700;font-size:0.9rem;">🚨 Seuil critique DÉJÀ atteint — Intervention immédiate !</div>'
        elif minutes_restantes:
            anticipation_html = f'<div style="color:{risk_color};font-size:0.9rem;">⏱️ Seuil critique dans <strong>~{minutes_restantes} min</strong> d\'usure supplémentaires &nbsp;·&nbsp; Seuil estimé : <strong>{w + minutes_restantes} min</strong></div>'
        else:
            anticipation_html = '<div style="color:#00e5a0;font-size:0.9rem;">✅ Outil loin du seuil critique sur toute sa durée de vie restante.</div>'

        st.markdown(f"""
        <div class="anticipation-card">
          <div class="card-title">⏱ ANTICIPATION — DURÉE DE VIE</div>
          {anticipation_html}
          <div style="margin-top:0.75rem;">
            <div style="display:flex;justify-content:space-between;font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#5a6a8a;margin-bottom:4px;">
              <span>0 min</span>
              <span style="color:{risk_color};">Actuel : {w} min ({wear_pct}%)</span>
              <span>253 min</span>
            </div>
            <div class="progress-bar-bg">
              <div class="progress-bar-fill" style="width:{wear_pct}%;background:{grad_color};"></div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Recommandations ──────────────────────────────────
        st.markdown(f'<div class="card-title" style="margin-top:0.5rem;">🛠 RECOMMANDATIONS MAINTENANCE</div>', unsafe_allow_html=True)
        reco_html = ""
        for icon, text in reco:
            reco_html += f'<div class="reco-item"><span style="font-size:1rem;flex-shrink:0;">{icon}</span><span>{text}</span></div>'
        st.markdown(reco_html, unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════
        # RAPPORT DÉTAILLÉ — sous la prédiction
        # ══════════════════════════════════════════════════════
        now = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        decision = "PANNE PROBABLE" if proba >= 50 else "PAS DE PANNE"

        st.markdown(f"""
        <div class="report-section">

          <!-- En-tête rapport -->
          <div class="report-header">
            <div>
              <div class="report-title">📋 Rapport d'Analyse Complet</div>
              <div class="report-date">Généré le {now} · Modèle : Random Forest optimisé</div>
            </div>
            <div class="badge {'gold' if proba >= 50 else ''}" style="font-size:0.9rem;padding:0.4rem 1rem;">
              {decision}
            </div>
          </div>

          <!-- KPIs résumés -->
          <div class="report-grid">
            <div class="report-kpi">
              <div class="report-kpi-label">Probabilité panne</div>
              <div class="report-kpi-value" style="color:{risk_color};">{proba:.1f}%</div>
            </div>
            <div class="report-kpi">
              <div class="report-kpi-label">Niveau de risque</div>
              <div class="report-kpi-value" style="color:{risk_color};font-size:1rem;">{risk_label}</div>
            </div>
            <div class="report-kpi">
              <div class="report-kpi-label">Usure restante</div>
              <div class="report-kpi-value" style="color:#4dabf7;">{253 - w} min</div>
            </div>
          </div>

          <!-- Tableau données capteurs -->
          <div class="report-section-title">📡 Données Capteurs Analysées</div>
          <table class="report-table">
            <thead>
              <tr>
                <th>Paramètre</th><th>Valeur</th>
                <th>Paramètre</th><th>Valeur</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>🌡️ Température air</td><td><strong>{at} K</strong></td>
                <td>🔥 Température process</td><td><strong>{pt} K</strong></td>
              </tr>
              <tr>
                <td>⚙️ Vitesse rotation</td><td><strong>{r} RPM</strong></td>
                <td>💪 Couple moteur</td><td><strong>{t} Nm</strong></td>
              </tr>
              <tr>
                <td>🔧 Usure outil</td><td><strong>{w} / 253 min</strong></td>
                <td>🏭 Type machine</td><td><strong>{type_val}</strong></td>
              </tr>
            </tbody>
          </table>

          <!-- Tableau features dérivées -->
          <div class="report-section-title">🔬 Features Calculées (Feature Engineering)</div>
          <table class="report-table">
            <thead>
              <tr><th>Feature</th><th>Valeur</th><th>Interprétation</th></tr>
            </thead>
            <tbody>
              <tr>
                <td>ΔT interne</td>
                <td><strong>{dt:.1f} K</strong></td>
                <td>{'⚠️ Échauffement élevé' if dt > 11 else '✅ Normal'}</td>
              </tr>
              <tr>
                <td>Puissance mécanique</td>
                <td><strong>{pw:.0f} W</strong></td>
                <td>{'⚠️ Surcharge potentielle' if pw > 8000 else '✅ Normal'}</td>
              </tr>
              <tr>
                <td>Wear × Torque</td>
                <td><strong>{wti:.0f}</strong></td>
                <td>{'🚨 Index critique' if wti > 10000 else '⚠️ Modéré' if wti > 5000 else '✅ Faible'}</td>
              </tr>
              <tr>
                <td>Torque / RPM</td>
                <td><strong>{tpr:.4f}</strong></td>
                <td>{'⚠️ Résistance anormale' if tpr > 0.04 else '✅ Normal'}</td>
              </tr>
            </tbody>
          </table>

          <!-- Analyse contextuelle -->
          <div class="report-section-title">💡 Analyse Contextuelle</div>
          <div style="color:#8892a4;font-size:0.88rem;line-height:1.7;background:#0a0d14;border-radius:10px;padding:1rem;border-left:3px solid {risk_color};">
            La machine de type <strong style="color:#dde4f0;">{type_val}</strong>
            présente une usure de <strong style="color:#dde4f0;">{w} min</strong>
            ({wear_pct}% de sa durée de vie).
            Avec un couple de <strong style="color:#dde4f0;">{t} Nm</strong> et une vitesse de
            <strong style="color:#dde4f0;">{r} RPM</strong>, la puissance développée est de
            <strong style="color:#dde4f0;">{pw:.0f} W</strong>.
            L'index d'usure-couple (<strong style="color:{risk_color};">{wti:.0f}</strong>)
            {'est dans une zone <strong style="color:#ff3b5c;">critique</strong> — intervention urgente recommandée.' if wti > 10000
             else 'indique un risque <strong style="color:#ffb830;">modéré</strong> — surveillance accrue recommandée.' if wti > 5000
             else 'reste dans une zone <strong style="color:#00e5a0;">normale</strong>.'}
            {f'Une alerte est prévue dans <strong style="color:{risk_color};">~{minutes_restantes} minutes</strong> d\'usure supplémentaires.' if minutes_restantes else ''}
          </div>

        </div>
        """, unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════
        # EXPORT CSV — Téléchargement du rapport
        # ══════════════════════════════════════════════════════
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<span class="section-label">💾 Export du rapport</span>', unsafe_allow_html=True)

        # Construction du CSV de rapport
        rapport_data = {
            'Date analyse':          [now],
            'Probabilité panne (%)': [round(proba, 2)],
            'Niveau risque':         [risk_label],
            'Décision':              [decision],
            'Temp. air (K)':         [at],
            'Temp. process (K)':     [pt],
            'Vitesse (RPM)':         [r],
            'Couple (Nm)':           [t],
            'Usure outil (min)':     [w],
            'Type machine':          [type_val],
            'ΔT interne (K)':        [round(dt, 2)],
            'Puissance (W)':         [round(pw, 2)],
            'Wear×Torque':           [round(wti, 2)],
            'T/RPM':                 [round(tpr, 4)],
            'Usure restante (min)':  [253 - w],
            'Min avant alerte':      [minutes_restantes if minutes_restantes else 'N/A'],
        }
        df_rapport = pd.DataFrame(rapport_data)

        csv_buffer = io.StringIO()
        df_rapport.to_csv(csv_buffer, index=False, sep=';', encoding='utf-8-sig')
        csv_bytes = csv_buffer.getvalue().encode('utf-8-sig')

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                label="📥 Télécharger le rapport CSV",
                data=csv_bytes,
                file_name=f"rapport_maintenance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_dl2:
            # Rapport texte complet
            rapport_txt = f"""
RAPPORT D'ANALYSE — MAINTENANCE PRÉDICTIVE
===========================================
Généré le : {now}
Modèle    : Random Forest optimisé (AUC-ROC : 0.984)

RÉSULTAT
--------
Probabilité de panne : {proba:.1f}%
Niveau de risque     : {risk_label}
Décision             : {decision}
Usure restante       : {253 - w} min
{'Alerte dans        : ~' + str(minutes_restantes) + ' min' if minutes_restantes else ''}

DONNÉES CAPTEURS
----------------
Température air      : {at} K
Température process  : {pt} K
Vitesse rotation     : {r} RPM
Couple moteur        : {t} Nm
Usure outil          : {w} / 253 min ({wear_pct}%)
Type machine         : {type_val}

FEATURES CALCULÉES
------------------
ΔT interne           : {dt:.1f} K
Puissance mécanique  : {pw:.0f} W
Wear × Torque        : {wti:.0f}
Torque / RPM         : {tpr:.4f}

RECOMMANDATIONS
---------------
""" + "\n".join([f"• {icon} {txt}" for icon, txt in reco])

            st.download_button(
                label="📄 Télécharger rapport TXT",
                data=rapport_txt.encode('utf-8'),
                file_name=f"rapport_maintenance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )