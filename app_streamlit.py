import streamlit as st
import requests
import pandas as pd
import time
import plotly.graph_objects as go
import plotly.express as px

# Configuration de la page
st.set_page_config(
    page_title="Intelligence Client - Prédiction Churn",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS personnalisé avancé
st.markdown(
    """
<style>
    /* Styles généraux */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .main-header {
        font-size: 3rem;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .sub-header {
        font-size: 1.5rem;
        color: #f8f9fa;
        text-align: center;
        margin-bottom: 3rem;
        font-weight: 300;
    }
    
    /* Cartes et conteneurs */
    .card {
        background: white;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        margin: 10px 0;
        border: none;
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
        color: white;
    }
    
    .success-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
    }
    
    .warning-card {
        background: linear-gradient(135deg, #ff6b6b 0%, #ffa8a8 100%);
        color: white;
    }
    
    /* Boutons */
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 12px 24px;
        border-radius: 25px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    /* Onglets */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.1);
        border-radius: 10px 10px 0 0;
        padding: 12px 24px;
        border: none;
        color: white;
    }
    
    .stTabs [aria-selected="true"] {
        background: white !important;
        color: #667eea !important;
    }
    
    /* Métriques */
    .metric-card {
        background: rgba(255,255,255,0.95);
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }
</style>
""",
    unsafe_allow_html=True,
)

# URLs des APIs
PREDICT_API_URL = "http://127.0.0.1:8000/predict"
RETRAIN_API_URL = "http://127.0.0.1:8000/retrain"

# En-tête principal avec dégradé
st.markdown(
    """
<div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 40px; border-radius: 0 0 20px 20px; margin-bottom: 30px;">
    <h1 class="main-header">🚀 Intelligence Client</h1>
    <p class="sub-header">Système Avancé de Prédiction et Prévention du Churn</p>
</div>
""",
    unsafe_allow_html=True,
)

# Création des onglets
tab1, tab2, tab3 = st.tabs(["🎯 Prédiction", "🔄 Réentraînement", "📊 Dashboard"])

with tab1:
    col_header, col_stats = st.columns([2, 1])

    with col_header:
        st.markdown("### 📋 Formulaire de Prédiction Client")
        st.markdown(
            "Remplissez les informations du client pour analyser le risque de churn"
        )

    with col_stats:
        # Métriques rapides
        col_metric1, col_metric2 = st.columns(2)
        with col_metric1:
            st.metric("Clients Actifs", "1,247", "+12%")
        with col_metric2:
            st.metric("Taux Churn Moyen", "14.2%", "-2.1%")

    # Layout en colonnes pour le formulaire
    col1, col2 = st.columns(2)

    with col1:
        with st.container():
            st.markdown("#### 🌍 Informations Géographiques")
            area = st.selectbox(
                "Zone Géographique",
                ["area_code_415", "area_code_408", "area_code_510"],
                help="Zone géographique du client",
            )
            state = st.text_input("État", "KS", help="Code de l'état (2 lettres)")

            st.markdown("#### 📞 Plans et Services")
            international_plan = st.radio(
                "Plan International",
                ["no", "yes"],
                horizontal=True,
                help="Le client a-t-il un plan international ?",
            )
            voice_mail_plan = st.radio(
                "Plan Messagerie Vocale",
                ["no", "yes"],
                horizontal=True,
                help="Le client a-t-il la messagerie vocale ?",
            )
            number_vmail_messages = st.number_input(
                "📱 Messages Vocaux",
                min_value=0,
                max_value=100,
                value=0,
                help="Nombre de messages vocaux reçus",
            )

    with col2:
        with st.container():
            st.markdown("#### 📊 Utilisation - Par Période")

            st.markdown("**🌅 Jour**")
            col_day1, col_day2 = st.columns(2)
            with col_day1:
                total_day_minutes = st.slider(
                    "Minutes (jour)", 0.0, 350.0, 100.0, key="day_min"
                )
            with col_day2:
                total_day_calls = st.slider(
                    "Appels (jour)", 0, 200, 50, key="day_calls"
                )

            st.markdown("**🌇 Soir**")
            col_eve1, col_eve2 = st.columns(2)
            with col_eve1:
                total_eve_minutes = st.slider(
                    "Minutes (soir)", 0.0, 350.0, 100.0, key="eve_min"
                )
            with col_eve2:
                total_eve_calls = st.slider(
                    "Appels (soir)", 0, 200, 50, key="eve_calls"
                )

            st.markdown("**🌃 Nuit**")
            col_night1, col_night2 = st.columns(2)
            with col_night1:
                total_night_minutes = st.slider(
                    "Minutes (nuit)", 0.0, 350.0, 100.0, key="night_min"
                )
            with col_night2:
                total_night_calls = st.slider(
                    "Appels (nuit)", 0, 200, 50, key="night_calls"
                )

    # Deuxième ligne de colonnes
    col3, col4 = st.columns(2)

    with col3:
        with st.container():
            st.markdown("#### 🌐 Appels Internationaux")
            total_intl_minutes = st.slider(
                "Minutes Internationales",
                0.0,
                20.0,
                10.0,
                help="Minutes d'appel international",
            )
            total_intl_calls = st.slider(
                "Appels Internationaux", 0, 20, 3, help="Nombre d'appels internationaux"
            )

    with col4:
        with st.container():
            st.markdown("#### 🎯 Service Client")
            customer_service_calls = st.slider(
                "Appels Service Client",
                0,
                10,
                1,
                help="Nombre d'appels au service client (indicateur important)",
            )

            # Indicateur visuel
            if customer_service_calls > 3:
                st.warning("⚠️ Nombre élevé d'appels service client - Risque accru")
            elif customer_service_calls == 0:
                st.success("✅ Aucun appel service client - Bon indicateur")

    # Bouton de prédiction centré
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        predict_btn = st.button(
            "🚀 ANALYSER LE RISQUE DE CHURN",
            type="primary",
            use_container_width=True,
            key="predict_btn",
        )

    if predict_btn:
        # Préparation des données
        payload = {
            "area": area,
            "state": state,
            "international_plan": international_plan,
            "voice_mail_plan": voice_mail_plan,
            "number_vmail_messages": number_vmail_messages,
            "total_day_minutes": total_day_minutes,
            "total_day_calls": total_day_calls,
            "total_eve_minutes": total_eve_minutes,
            "total_eve_calls": total_eve_calls,
            "total_night_minutes": total_night_minutes,
            "total_night_calls": total_night_calls,
            "total_intl_minutes": total_intl_minutes,
            "total_intl_calls": total_intl_calls,
            "customer_service_calls": customer_service_calls,
        }

        try:
            # Appel à l'API avec animation
            with st.spinner("🔍 Analyse en cours..."):
                response = requests.post(PREDICT_API_URL, json=payload)

            if response.status_code == 200:
                result = response.json()
                prediction = result["prediction"]
                probability = result["probability"]

                # Affichage des résultats avec style
                st.markdown("---")

                # Header des résultats
                col_result1, col_result2 = st.columns([2, 1])

                with col_result1:
                    st.markdown("### 📊 Résultat de l'Analyse")

                with col_result2:
                    prob_percent = probability * 100
                    st.metric("Probabilité de Churn", f"{prob_percent:.1f}%")

                # Graphique de jauge
                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number+delta",
                        value=prob_percent,
                        domain={"x": [0, 1], "y": [0, 1]},
                        title={"text": "Niveau de Risque"},
                        delta={"reference": 50},
                        gauge={
                            "axis": {"range": [None, 100]},
                            "bar": {"color": "darkblue"},
                            "steps": [
                                {"range": [0, 30], "color": "lightgreen"},
                                {"range": [30, 70], "color": "yellow"},
                                {"range": [70, 100], "color": "red"},
                            ],
                            "threshold": {
                                "line": {"color": "red", "width": 4},
                                "thickness": 0.75,
                                "value": 90,
                            },
                        },
                    )
                )

                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)

                # Message de résultat
                if prediction == 1:
                    st.error(
                        """
                    ## 🚨 ALERTE CHURN DÉTECTÉE
                    
                    **Recommandations :**
                    - Contacter immédiatement le client
                    - Offrir un plan de fidélisation
                    - Analyser les causes du mécontentement
                    """
                    )
                else:
                    st.success(
                        """
                    ## ✅ CLIENT FIDÈLE
                    
                    **Statut :** Faible risque de départ
                    **Actions recommandées :**
                    - Maintenir la qualité de service
                    - Proposer des offres de fidélisation
                    - Surveiller l'évolution du comportement
                    """
                    )

                # Détails techniques dans un expander
                with st.expander("🔍 Détails Techniques de l'Analyse"):
                    st.json(result)

            else:
                st.error(f"❌ Erreur lors de l'analyse : {response.text}")

        except Exception as e:
            st.error(f"❌ Impossible de contacter le système d'analyse : {e}")

with tab2:
    st.markdown("## 🔄 Centre de Réentraînement du Modèle")

    col_info, col_viz = st.columns([2, 1])

    with col_info:
        st.markdown(
            """
        <div class='card'>
            <h4>🔄 Optimisation du Modèle</h4>
            <p>Réentraînez votre modèle avec de nouveaux hyperparamètres pour améliorer les performances de prédiction.</p>
            <p><strong>Dataset utilisé :</strong> churn-bigml-80.csv</p>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col_viz:
        # Graphique de performance simulé
        fig_perf = go.Figure()
        fig_perf.add_trace(
            go.Scatter(
                x=[100, 200, 300, 400, 500],
                y=[0.82, 0.85, 0.87, 0.86, 0.88],
                mode="lines+markers",
                name="Accuracy",
                line=dict(color="#667eea", width=3),
            )
        )
        fig_perf.update_layout(
            title="Performance vs Nombre d'Estimateurs",
            height=200,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_perf, use_container_width=True)

    # Paramètres de réentraînement
    st.markdown("### ⚙️ Paramètres Avancés")

    col_param1, col_param2 = st.columns(2)

    with col_param1:
        test_size = st.slider(
            "📊 Taille du Jeu de Test",
            min_value=0.1,
            max_value=0.5,
            value=0.2,
            help="Proportion des données réservée pour le test",
        )

        # Indicateur visuel
        train_size = (1 - test_size) * 100
        st.progress(
            test_size, text=f"Test: {test_size*100}% | Entraînement: {train_size}%"
        )

    with col_param2:
        n_estimators = st.slider(
            "🌳 Nombre d'Estimateurs",
            min_value=50,
            max_value=500,
            value=100,
            step=50,
            help="Nombre d'arbres dans la forêt aléatoire",
        )

        # Indicateur de complexité
        complexity = min(n_estimators / 500, 1.0)
        st.progress(complexity, text=f"Complexité du modèle: {complexity*100:.0f}%")

    # Résumé des paramètres
    st.info(
        f"""
    **📋 Paramètres Sélectionnés :**
    - **Taille du jeu de test :** {test_size * 100}%
    - **Données d'entraînement :** {train_size}%
    - **Nombre d'estimateurs :** {n_estimators}
    - **Complexité du modèle :** {complexity*100:.0f}%
    """
    )

    # Bouton de réentraînement
    if st.button(
        "🚀 LANCER LE RÉENTRAÎNEMENT", type="secondary", use_container_width=True
    ):
        retrain_payload = {"test_size": test_size, "n_estimators": n_estimators}

        try:
            # Animation de progression
            progress_text = "Réentraînement en cours..."
            my_bar = st.progress(0, text=progress_text)

            for percent_complete in range(100):
                time.sleep(0.03)
                my_bar.progress(percent_complete + 1, text=progress_text)

            # Appel à l'API
            response = requests.post(RETRAIN_API_URL, json=retrain_payload)

            if response.status_code == 200:
                result = response.json()

                st.success(
                    """
                ## ✅ RÉENTRAÎNEMENT RÉUSSI !
                
                **Le modèle a été mis à jour avec succès avec les nouveaux paramètres.**
                """
                )

                # Confetti visuel
                st.balloons()

                # Détails
                with st.expander("📊 Détails du Réentraînement"):
                    st.json(result)

            else:
                st.error(f"❌ Erreur lors du réentraînement : {response.text}")

        except Exception as e:
            st.error(f"❌ Impossible de lancer le réentraînement : {e}")

with tab3:
    st.markdown("## 📊 Tableau de Bord Analytics")

    # Métriques principales
    col_metric1, col_metric2, col_metric3, col_metric4 = st.columns(4)

    with col_metric1:
        st.metric("Clients Analysés", "1,247", "12%")
    with col_metric2:
        st.metric("Taux Churn", "14.2%", "-2.1%")
    with col_metric3:
        st.metric("Précision Modèle", "87.3%", "+1.2%")
    with col_metric4:
        st.metric("Alertes Actives", "23", "+5")

    # Graphiques
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        # Répartition des prédictions
        labels = ["Fidèle", "Risque Churn"]
        values = [85, 15]

        fig_pie = px.pie(
            values=values,
            names=labels,
            title="Répartition des Prédictions",
            color=labels,
            color_discrete_map={"Fidèle": "lightgreen", "Risque Churn": "red"},
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_chart2:
        # Performance temporelle simulée
        months = ["Jan", "Fév", "Mar", "Avr", "Mai", "Jun"]
        accuracy = [82, 84, 85, 86, 87, 88]

        fig_line = px.line(
            x=months, y=accuracy, title="Évolution de la Précision", markers=True
        )
        fig_line.update_traces(line=dict(color="#667eea", width=3))
        st.plotly_chart(fig_line, use_container_width=True)

# Sidebar améliorée
with st.sidebar:
    st.markdown(
        """
    <div style="text-align: center; padding: 20px;">
        <h2>🚀 Intelligence Client</h2>
        <p style="color: #666;">Système de Prédiction Churn</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown("### 📈 Statut du Système")

    # Test de connexion API
    if st.button("🔍 Tester Connexion API", key="test_api_sidebar"):
        try:
            response = requests.get("http://127.0.0.1:8000/", timeout=5)
            if response.status_code == 200:
                st.success("✅ API Connectée")
            else:
                st.error("❌ API Non Accessible")
        except:
            st.error("🔌 API Hors Ligne")

    st.markdown("---")

    st.markdown("### 🎯 Guide Rapide")

    with st.expander("Prédiction"):
        st.markdown(
            """
        1. Remplir le formulaire client
        2. Cliquer sur Analyser
        3. Consulter les résultats
        """
        )

    with st.expander("Réentraînement"):
        st.markdown(
            """
        1. Ajuster les paramètres
        2. Lancer l'entraînement
        3. Vérifier les performances
        """
        )

    st.markdown("---")

    st.markdown("### 📞 Support")
    st.markdown(
        """
    **Équipe Mohamed ali jabri**  
    📧 datascience@entreprise.com  
    📱 +216 94 399 061
    """
    )

# Pied de page professionnel
st.markdown("---")
st.markdown(
    """
<div style="text-align: center; color: #666; padding: 20px;">
    <p><strong>Intelligence Client</strong> - Système Avancé de Prédiction Churn</p>
    <p>Powered by FastAPI • Streamlit • Machine Learning</p>
    <p>© 2024 Dali CA 1920. Tous droits réservés.</p>
</div>
""",
    unsafe_allow_html=True,
)
