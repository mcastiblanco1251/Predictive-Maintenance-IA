import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')
from PIL import Image

# Configuración de la página
st.set_page_config(
    page_title="Sistema de Mantenimiento Predictivo",
    page_icon="⚙️",
    layout="wide"
)
image1 = Image.open('logo.png')
row1_1, row1_2= st.columns((1, 3))
# with row1_1:
#         imagelp2 = Image.open('predictor2.png')
#         new_image5=imagelp2.resize((120, 40))
#         st.image(new_image5)
#         st.markdown('Dev App by [Smart](https://ia.saineco.com//)')
#         #st.image(new_image2)

with row1_2:
        imagelp = Image.open('predictor.png')
        imagelp2 = Image.open('predictor2.png')
        new_image3=imagelp.resize((240, 80))
        new_image4=imagelp2.resize((240, 80))
        # Título principal
        st.title("⚙️ Sistema de Mantenimiento Predictivo Industrial")
        st.markdown("### Gestión Inteligente de Mantenimiento con IA")

with row1_1:
        st.image(image1)
        st.markdown('Dev App by [SAINECO](https://ia.saineco.com//)')


# Función para generar datos 
@st.cache_data
def generar_datos_ejemplo(n_registros=1000):
    np.random.seed(42)
    fechas = pd.date_range(start='2024-01-01', periods=n_registros, freq='H')
    
    # Generar datos con patrones normales y algunas anomalías
    vibracion = np.random.normal(2.5, 0.5, n_registros)
    temperatura = np.random.normal(65, 5, n_registros)
    consumo_energia = np.random.normal(150, 20, n_registros)
    presion = np.random.normal(100, 10, n_registros)
    
    # Introducir anomalías intencionales
    indices_anomalias = np.random.choice(n_registros, size=50, replace=False)
    vibracion[indices_anomalias] += np.random.uniform(2, 5, 50)
    temperatura[indices_anomalias] += np.random.uniform(15, 30, 50)
    consumo_energia[indices_anomalias] += np.random.uniform(50, 100, 50)
    presion[indices_anomalias] += np.random.uniform(30, 60, 50)
    
    df = pd.DataFrame({
        'fecha': fechas,
        'vibracion_mm_s': vibracion,
        'temperatura_c': temperatura,
        'consumo_energia_kw': consumo_energia,
        'presion_psi': presion,
        'equipo_id': np.random.choice(['Bomba-01', 'Compresor-02', 'Motor-03', 'Ventilador-04'], n_registros)
    })
    
    return df

# Función para detectar anomalías
def detectar_anomalias(df):
    features = ['vibracion_mm_s', 'temperatura_c', 'consumo_energia_kw', 'presion_psi']
    X = df[features].values
    
    # Entrenar modelo Isolation Forest
    modelo = IsolationForest(contamination=0.05, random_state=42)
    df['anomalia'] = modelo.fit_predict(X)
    df['anomalia'] = df['anomalia'].map({1: 'Normal', -1: 'Anomalía'})
    
    # Calcular score de anomalía (más negativo = más anómalo)
    df['score_anomalia'] = modelo.score_samples(X)
    
    return df

# Función para clasificar nivel de alarma
def clasificar_alarma(row):
    score = row['score_anomalia']
    
    # Umbrales de clasificación
    if score < -0.5:
        return 'ROJA', '0-4 horas', 'Parada inmediata requerida'
    elif score < -0.3:
        return 'AMARILLA', '4-8 horas', 'Intervención programada urgente'
    elif score < -0.15:
        return 'VERDE', '>24 horas', 'Mantenimiento preventivo'
    else:
        return 'NORMAL', 'N/A', 'Operación normal'

# Función para predecir fallo
def predecir_fallo(df):
    # Crear etiquetas de fallo basadas en anomalías severas
    df['fallo'] = ((df['vibracion_mm_s'] > 4) | 
                   (df['temperatura_c'] > 85) | 
                   (df['consumo_energia_kw'] > 200) |
                   (df['presion_psi'] > 140)).astype(int)
    
    features = ['vibracion_mm_s', 'temperatura_c', 'consumo_energia_kw', 'presion_psi']
    X = df[features].values
    y = df['fallo'].values
    
    # Entrenar modelo predictivo
    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X, y)
    
    # Probabilidad de fallo
    df['probabilidad_fallo'] = modelo.predict_proba(X)[:, 1]
    
    return df, modelo

# Sidebar - Carga de datos
st.sidebar.header("📁 Configuración de Datos")
opcion_datos = st.sidebar.radio(
    "Seleccione fuente de datos:",
    ["Usar datos en línea", "Cargar archivo CSV"]
)

if opcion_datos == "Cargar archivo CSV":
    archivo = st.sidebar.file_uploader("Cargar CSV", type=['csv'])
    if archivo:
        df = pd.read_csv(archivo)
        df['fecha'] = pd.to_datetime(df['fecha'])
    else:
        st.info("👆 Por favor, cargue un archivo CSV con columnas: fecha, vibracion_mm_s, temperatura_c, consumo_energia_kw, presion_psi, equipo_id")
        df = generar_datos_ejemplo()
else:
    df = generar_datos_ejemplo()

# Sidebar - Filtros
st.sidebar.header("🔍 Filtros")
equipos_seleccionados = st.sidebar.multiselect(
    "Seleccionar equipos:",
    options=df['equipo_id'].unique(),
    default=df['equipo_id'].unique()
)

# Filtrar datos
df_filtrado = df[df['equipo_id'].isin(equipos_seleccionados)].copy()

# Detectar anomalías y predecir fallos
df_filtrado = detectar_anomalias(df_filtrado)
df_filtrado, modelo_prediccion = predecir_fallo(df_filtrado)

# Clasificar alarmas
df_filtrado[['nivel_alarma', 'tiempo_intervencion', 'accion']] = df_filtrado.apply(
    clasificar_alarma, axis=1, result_type='expand'
)

# Métricas principales
col1, col2, col3, col4 = st.columns(4)

with col1:
    total_anomalias = len(df_filtrado[df_filtrado['anomalia'] == 'Anomalía'])
    st.metric("🔴 Anomalías Detectadas", total_anomalias)

with col2:
    alarmas_rojas = len(df_filtrado[df_filtrado['nivel_alarma'] == 'ROJA'])
    st.metric("🚨 Alarmas Rojas", alarmas_rojas)

with col3:
    alarmas_amarillas = len(df_filtrado[df_filtrado['nivel_alarma'] == 'AMARILLA'])
    st.metric("⚠️ Alarmas Amarillas", alarmas_amarillas)

with col4:
    prob_fallo_promedio = df_filtrado['probabilidad_fallo'].mean() * 100
    st.metric("📊 Prob. Fallo Promedio", f"{prob_fallo_promedio:.1f}%")

st.markdown("---")

# Tabs para organizar la información
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dashboard", 
    "🚨 Alertas Críticas", 
    "📈 Análisis de Tendencias",
    "🔧 Recomendaciones"
])

with tab1:
    st.header("Dashboard de Monitoreo en Tiempo Real")
    
    # Gráfico de series de tiempo para todas las variables
    col_a, col_b = st.columns(2)
    
    with col_a:
        fig_vibracion = px.line(df_filtrado, x='fecha', y='vibracion_mm_s', 
                                color='equipo_id', title='Vibración (mm/s)')
        fig_vibracion.add_hline(y=4, line_dash="dash", line_color="red", 
                                annotation_text="Umbral crítico")
        st.plotly_chart(fig_vibracion, use_container_width=True)
        
        fig_consumo = px.line(df_filtrado, x='fecha', y='consumo_energia_kw', 
                              color='equipo_id', title='Consumo Energía (kW)')
        fig_consumo.add_hline(y=200, line_dash="dash", line_color="red")
        st.plotly_chart(fig_consumo, use_container_width=True)
    
    with col_b:
        fig_temp = px.line(df_filtrado, x='fecha', y='temperatura_c', 
                          color='equipo_id', title='Temperatura (°C)')
        fig_temp.add_hline(y=85, line_dash="dash", line_color="red", 
                          annotation_text="Umbral crítico")
        st.plotly_chart(fig_temp, use_container_width=True)
        
        fig_presion = px.line(df_filtrado, x='fecha', y='presion_psi', 
                             color='equipo_id', title='Presión (PSI)')
        fig_presion.add_hline(y=140, line_dash="dash", line_color="red")
        st.plotly_chart(fig_presion, use_container_width=True)

with tab2:
    st.header("🚨 Alertas Críticas Activas")
    
    # Filtrar solo anomalías
    df_alertas = df_filtrado[df_filtrado['nivel_alarma'].isin(['ROJA', 'AMARILLA', 'VERDE'])].copy()
    df_alertas = df_alertas.sort_values('score_anomalia')
    
    if len(df_alertas) > 0:
        # Mostrar alertas por nivel
        for nivel in ['ROJA', 'AMARILLA', 'VERDE']:
            df_nivel = df_alertas[df_alertas['nivel_alarma'] == nivel]
            
            if len(df_nivel) > 0:
                color_map = {'ROJA': '🔴', 'AMARILLA': '🟡', 'VERDE': '🟢'}
                st.subheader(f"{color_map[nivel]} Alarmas {nivel}s: {len(df_nivel)}")
                
                # Mostrar tabla con las alertas más críticas (top 10)
                columnas_mostrar = ['fecha', 'equipo_id', 'vibracion_mm_s', 
                                   'temperatura_c', 'consumo_energia_kw', 'presion_psi',
                                   'tiempo_intervencion', 'accion', 'probabilidad_fallo']
                
                df_mostrar = df_nivel.head(10)[columnas_mostrar].copy()
                df_mostrar['probabilidad_fallo'] = (df_mostrar['probabilidad_fallo'] * 100).round(1)
                df_mostrar.columns = ['Fecha', 'Equipo', 'Vibración', 'Temp.', 
                                     'Energía', 'Presión', 'Tiempo', 'Acción', 'Prob.Fallo(%)']
                
                # Estilizar según nivel
                if nivel == 'ROJA':
                    st.error("⚠️ ATENCIÓN: Requiere intervención inmediata")
                elif nivel == 'AMARILLA':
                    st.warning("⚡ Programar mantenimiento urgente")
                else:
                    st.info("✓ Planificar mantenimiento preventivo")
                
                st.dataframe(df_mostrar, use_container_width=True, hide_index=True)
                st.markdown("---")
    else:
        st.success("✅ No hay alertas críticas en este momento. Todos los equipos operan normalmente.")

with tab3:
    st.header("📈 Análisis de Tendencias y Predicción")
    
    col_x, col_y = st.columns(2)
    
    with col_x:
        # Distribución de anomalías por equipo
        anomalias_equipo = df_filtrado[df_filtrado['anomalia'] == 'Anomalía'].groupby('equipo_id').size()
        fig_anomalias = px.bar(x=anomalias_equipo.index, y=anomalias_equipo.values,
                               title='Anomalías por Equipo',
                               labels={'x': 'Equipo', 'y': 'Cantidad'})
        fig_anomalias.update_traces(marker_color='crimson')
        st.plotly_chart(fig_anomalias, use_container_width=True)
        
        # Probabilidad de fallo por equipo
        prob_fallo_equipo = df_filtrado.groupby('equipo_id')['probabilidad_fallo'].mean() * 100
        fig_prob = px.bar(x=prob_fallo_equipo.index, y=prob_fallo_equipo.values,
                         title='Probabilidad de Fallo por Equipo (%)',
                         labels={'x': 'Equipo', 'y': 'Probabilidad (%)'})
        fig_prob.update_traces(marker_color='orange')
        st.plotly_chart(fig_prob, use_container_width=True)
    
    with col_y:
        # Scatter plot - Correlación entre variables
        fig_scatter = px.scatter(df_filtrado, x='vibracion_mm_s', y='temperatura_c',
                                color='nivel_alarma',
                                color_discrete_map={'ROJA': 'red', 'AMARILLA': 'orange', 
                                                   'VERDE': 'green', 'NORMAL': 'blue'},
                                title='Correlación: Vibración vs Temperatura',
                                labels={'vibracion_mm_s': 'Vibración (mm/s)', 
                                       'temperatura_c': 'Temperatura (°C)'})
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Distribución de niveles de alarma
        conteo_alarmas = df_filtrado['nivel_alarma'].value_counts()
        fig_pie = px.pie(values=conteo_alarmas.values, names=conteo_alarmas.index,
                        title='Distribución de Niveles de Alarma',
                        color=conteo_alarmas.index,
                        color_discrete_map={'ROJA': 'red', 'AMARILLA': 'orange', 
                                          'VERDE': 'green', 'NORMAL': 'lightblue'})
        st.plotly_chart(fig_pie, use_container_width=True)

with tab4:
    st.header("🔧 Recomendaciones de Mantenimiento")
    
    # Generar recomendaciones por equipo
    for equipo in equipos_seleccionados:
        df_equipo = df_filtrado[df_filtrado['equipo_id'] == equipo]
        
        # Estadísticas del equipo
        anomalias_equipo = len(df_equipo[df_equipo['anomalia'] == 'Anomalía'])
        prob_fallo = df_equipo['probabilidad_fallo'].mean() * 100
        alarma_max = df_equipo['nivel_alarma'].mode()[0] if len(df_equipo) > 0 else 'NORMAL'
        
        with st.expander(f"🔧 {equipo} - Probabilidad de fallo: {prob_fallo:.1f}%"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Anomalías", anomalias_equipo)
            with col2:
                st.metric("Nivel Alarma", alarma_max)
            with col3:
                st.metric("Registros", len(df_equipo))
            
            st.markdown("### 📋 Acciones Recomendadas:")
            
            if alarma_max == 'ROJA':
                st.error("""
                **ACCIÓN INMEDIATA (0-4 horas):**
                - ⛔ Detener equipo inmediatamente
                - 🔍 Inspección visual completa
                - 📊 Análisis de vibraciones detallado
                - 🌡️ Verificar sistema de enfriamiento
                - ⚡ Revisar consumo eléctrico
                - 🔧 Preparar repuestos críticos
                """)
            elif alarma_max == 'AMARILLA':
                st.warning("""
                **PROGRAMAR URGENTE (4-8 horas):**
                - 📅 Agendar ventana de mantenimiento
                - 🔧 Inspección de componentes mecánicos
                - 🛢️ Verificar lubricación
                - 📈 Monitoreo continuo de parámetros
                - 📦 Alistar herramientas y repuestos
                """)
            elif alarma_max == 'VERDE':
                st.info("""
                **MANTENIMIENTO PREVENTIVO (>24 horas):**
                - 📝 Incluir en plan de mantenimiento mensual
                - 🔍 Inspección rutinaria
                - 🛢️ Lubricación preventiva
                - 🧹 Limpieza general
                - 📊 Continuar monitoreo normal
                """)
            else:
                st.success("""
                **OPERACIÓN NORMAL:**
                - ✅ Equipo funcionando correctamente
                - 📊 Mantener monitoreo rutinario
                - 📅 Seguir programa de mantenimiento regular
                """)
            
            # Valores actuales vs. umbrales
            st.markdown("### 📊 Estado Actual vs. Umbrales:")
            valores_actual = df_equipo[['vibracion_mm_s', 'temperatura_c', 
                                       'consumo_energia_kw', 'presion_psi']].iloc[-1]
            
            umbrales = {
                'vibracion_mm_s': 4.0,
                'temperatura_c': 85.0,
                'consumo_energia_kw': 200.0,
                'presion_psi': 140.0
            }
            
            for param, valor in valores_actual.items():
                umbral = umbrales[param]
                porcentaje = (valor / umbral) * 100
                
                if porcentaje >= 100:
                    st.error(f"🔴 {param}: {valor:.2f} (Umbral: {umbral}) - {porcentaje:.1f}%")
                elif porcentaje >= 80:
                    st.warning(f"🟡 {param}: {valor:.2f} (Umbral: {umbral}) - {porcentaje:.1f}%")
                else:
                    st.success(f"🟢 {param}: {valor:.2f} (Umbral: {umbral}) - {porcentaje:.1f}%")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>💡 Sistema de Mantenimiento Predictivo v1.0 | Actualizado en tiempo real</p>
    <p style='font-size: 0.8em; color: gray;'>
    Utiliza IA para detección de anomalías y predicción de fallos
    </p>
</div>
""", unsafe_allow_html=True)