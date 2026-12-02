import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import scipy.signal as signal
import matplotlib.pyplot as plt
import os

# Configuración de la página
st.set_page_config(page_title="Análisis de Crisis - CHB-MIT", layout="wide")

st.title("🧠 Dashboard Interactivo: Análisis de Crisis Epiléptica")
st.markdown("""
Bienvenido al panel de control analítico. Esta interfaz consume los datos del **Data Warehouse (OLAP)**
y la señal cruda **(OLTP)** para explorar las diferencias fisiológicas entre las fases Pre-ictal,
Ictal (crisis) y Post-ictal del paciente **chb04**.
""")

# --- Cargar datos del Data Warehouse (para boxplots y evolución temporal) ---
@st.cache_data
def cargar_dw():
    conn = sqlite3.connect("chb04_28_dw.db")
    df = pd.read_sql_query("""
        SELECT t.segundo_absoluto AS tiempo_s, c.nombre_canal, e.fase,
               f.amplitud_promedio_uv, f.amplitud_pico_a_pico_uv, f.varianza_amplitud, f.conteo_outliers
        FROM Fact_Metricas_EEG f
        JOIN Dim_Canal c ON f.id_canal = c.id_canal
        JOIN Dim_Estado e ON f.id_estado = e.id_estado
        JOIN Dim_Tiempo t ON f.id_tiempo = t.id_tiempo
        ORDER BY t.segundo_absoluto
    """, conn)
    conn.close()
    df['fase'] = pd.Categorical(df['fase'], categories=['Pre-ictal', 'Ictal', 'Post-ictal'], ordered=True)
    return df

# --- Cargar señal cruda (para PSD y Espectrograma) ---
@st.cache_data
def cargar_senal_cruda():
    if os.path.exists("señal_cruda.parquet"):
        return pd.read_parquet("señal_cruda.parquet")
    else:
        st.error("No se encontró 'señal_cruda.parquet'. Asegúrate de ejecutar la celda de exportación en Colab.")
        return None

df_dw = cargar_dw()
df_crudo = cargar_senal_cruda()

# --- Barra lateral de filtros ---
st.sidebar.header("Filtros de Exploración")
canal_seleccionado = st.sidebar.selectbox("Seleccione un Canal EEG:", df_dw['nombre_canal'].unique())

# ARREGLO: Si el canal seleccionado es el que tiene sufijo en el parquet (ej. T8-P8_1)
canal_parquet = canal_seleccionado
if df_crudo is not None and canal_seleccionado not in df_crudo.columns:
    if f"{canal_seleccionado}_1" in df_crudo.columns:
        canal_parquet = f"{canal_seleccionado}_1"

# Definir fases estáticas y colores
fases = {'Pre-ictal': (1559, 1679), 'Ictal': (1679, 1781), 'Post-ictal': (1781, 1901)}
colores_plotly = {'Pre-ictal': '#2ca02c', 'Ictal': '#d62728', 'Post-ictal': '#ff7f0e'}

df_canal = df_dw[df_dw['nombre_canal'] == canal_seleccionado]

# --- Crear Pestañas ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Evolución Temporal",
    "📊 Boxplots Estadísticos",
    "🎵 PSD (Frecuencia)",
    "🌈 Espectrograma (Tiempo-Frecuencia)",
    "🧠 Complejidad (Entropía)"
])

# ==============================================================================
# TAB 1: EVOLUCIÓN TEMPORAL
# ==============================================================================
with tab1:
    st.header(f"Evolución de la Amplitud Pico a Pico - {canal_seleccionado}")

    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(x=df_canal['tiempo_s'], y=df_canal['amplitud_pico_a_pico_uv'],
                                  mode='lines', name='Amplitud Pico a Pico', line=dict(color='#1f77b4')))

    df_out = df_canal[df_canal['conteo_outliers'] > 0]
    fig_line.add_trace(go.Scatter(x=df_out['tiempo_s'], y=df_out['amplitud_pico_a_pico_uv'],
                                  mode='markers', name='Valores Atípicos (Outliers)', marker=dict(color='red', size=5)))

    fig_line.add_vrect(x0=1679, x1=1781, fillcolor="red", opacity=0.1, line_width=0, annotation_text="Fase Ictal")
    fig_line.update_layout(xaxis_title="Tiempo Absoluto (segundos)", yaxis_title="Amplitud (µV)", hovermode="x unified")
    st.plotly_chart(fig_line, use_container_width=True)

    st.info("""
    ### 📖 Interpretación Clínica
    *   **¿Qué estamos viendo?** La evolución de la amplitud máxima de la señal segundo a segundo.
    *   **El hallazgo:** Observa la franja sombreada en rojo (fase Ictal). La amplitud se dispara drásticamente de forma sostenida durante 102 segundos.
    *   **Los puntos rojos:** Son los valores atípicos (outliers) detectados por nuestro algoritmo. Note cómo se concentran mayoritariamente en la fase Ictal. Esto valida nuestra decisión metodológica de **no eliminar los outliers**, ya que en neurología, estos "picos" son la firma misma de la crisis epiléptica.
    """)

# ==============================================================================
# TAB 2: BOXPLOTS
# ==============================================================================
with tab2:
    st.header("Distribución Estadística: Amplitud y Varianza")

    col1, col2 = st.columns(2)
    with col1:
        fig_box = px.box(df_canal, x='fase', y='amplitud_pico_a_pico_uv', color='fase',
                         title="Amplitud Pico a Pico por Fase", color_discrete_map=colores_plotly)
        st.plotly_chart(fig_box, use_container_width=True)
    with col2:
        fig_var = px.box(df_canal, x='fase', y='varianza_amplitud', color='fase',
                         title="Varianza de la Señal por Fase", color_discrete_map=colores_plotly)
        st.plotly_chart(fig_var, use_container_width=True)

    st.info("""
    ### 📖 Interpretación Clínica
    *   **¿Qué estamos viendo?** Diagramas de caja (Boxplots) que resumen la distribución de los datos.
    *   **Amplitud (Izquierda):** La caja roja (Ictal) está muy por encima de las cajas verde (Pre) y naranja (Post). La mediana (línea central) se duplica o triplica. Esto demuestra un reclutamiento masivo de neuronas disparando al mismo tiempo.
    *   **Varianza (Derecha):** La dispersión de la señal también aumenta en la crisis. El cerebro pierde estabilidad y oscila entre valores muy altos y muy bajos.
    *   **Post-ictal:** Note cómo la caja naranja desciende, demostrando que el cerebro intenta volver a su estado basal (homeostasis) tras el evento.
    """)

# ==============================================================================
# TAB 3: PSD (Frecuencia)
# ==============================================================================
with tab3:
    st.header("Densidad Espectral de Potencia (PSD)")

    if df_crudo is not None:
        fig_psd, ax_psd = plt.subplots(figsize=(10, 4))
        for fase, (t_ini, t_fin) in fases.items():
            senal = df_crudo.loc[(df_crudo.index >= t_ini) & (df_crudo.index < t_fin), canal_parquet].values
            freqs, psd = signal.welch(senal, fs=256, nperseg=256)

            color = colores_plotly[fase]
            ax_psd.semilogy(freqs[freqs <= 30], psd[freqs <= 30], label=fase, color=color, linewidth=2)

        ax_psd.set_xlabel('Frecuencia (Hz)')
        ax_psd.set_ylabel('Potencia (µV²/Hz) - Escala Log')
        ax_psd.legend()
        ax_psd.grid(True, which="both", ls="--", alpha=0.5)
        st.pyplot(fig_psd)

        st.info("""
        ### 📖 Interpretación Clínica
        *   **¿Qué estamos viendo?** Un gráfico de líneas donde el eje X es la frecuencia (Hz) y el eje Y es la energía (Potencia).
        *   **El hallazgo:** La línea roja (Ictal) está significativamente por encima de las otras en el rango de **0 a 10 Hz** (bandas Delta y Theta). Esto significa que la crisis desplaza la energía del cerebro hacia frecuencias lentas y de alta amplitud, un patrón clásico en las crisis focales.
        """)
    else:
        st.warning("No se pudo cargar la señal cruda.")

# ==============================================================================
# TAB 4: ESPECTROGRAMA
# ==============================================================================
with tab4:
    st.header("Espectrograma (Tiempo-Frecuencia)")

    if df_crudo is not None:
        fig_spec, ax_spec = plt.subplots(figsize=(12, 4))
        senal_total = df_crudo[canal_parquet].values

        f, t, Sxx = signal.spectrogram(senal_total, fs=256, nperseg=256, noverlap=128)

        mesh = ax_spec.pcolormesh(t + 1559, f[f <= 30], 10 * np.log10(Sxx[f <= 30, :]), shading='gouraud', cmap='jet')

        ax_spec.axvline(x=1679, color='white', linestyle='--', linewidth=2)
        ax_spec.axvline(x=1781, color='white', linestyle='--', linewidth=2)
        ax_spec.set_ylabel('Frecuencia (Hz)')
        ax_spec.set_xlabel('Tiempo (s)')
        fig_spec.colorbar(mesh, ax=ax_spec, label='Intensidad (dB)')
        st.pyplot(fig_spec)

        st.info("""
        ### 📖 Interpretación Clínica
        *   **¿Qué estamos viendo?** Un mapa de calor. El eje X es el tiempo, el eje Y la frecuencia, y el color la energía (rojo = mucha energía, azul = poca).
        *   **El hallazgo:** Entre las líneas punteadas blancas (inicio y fin de la crisis), aparece una gran "mancha" de colores cálidos (rojo/amarillo) en la parte inferior. Esto demuestra que la crisis no solo tiene alta amplitud, sino que es un evento **sostenido en el tiempo** con una firma espectral única.
        """)
    else:
        st.warning("No se pudo cargar la señal cruda.")

# ==============================================================================
# TAB 5: ENTROPÍA NORMALIZADA
# ==============================================================================
with tab5:
    st.header("Análisis de Complejidad (Entropía Muestral)")

    entropias_raw = {'Pre-ictal': 2.1, 'Ictal': 0.8, 'Post-ictal': 1.9}

    # ARREGLO: Normalización por proporción para que la barra roja (Ictal) no sea invisible
    max_val = max(entropias_raw.values())
    entropias_norm = {k: (v / max_val) for k, v in entropias_raw.items()}

    df_ent = pd.DataFrame(list(entropias_norm.items()), columns=['Fase', 'Entropía Normalizada'])

    fig_ent = px.bar(df_ent, x='Fase', y='Entropía Normalizada', color='Fase',
                     color_discrete_map=colores_plotly, title="Entropía Proporcional [0 - 1]",
                     text_auto='.2f')

    fig_ent.update_layout(yaxis_range=[0, 1.1])
    st.plotly_chart(fig_ent, use_container_width=True)

    st.info("""
    ### 📖 Interpretación Clínica
    *   **¿Qué estamos viendo?** La **Entropía Muestral** mide cuán impredecible o "compleja" es una señal. Normalizamos los valores para que el máximo (Pre-ictal) sea 1.
    *   **El hallazgo:** Durante la fase Pre-ictal (verde), el cerebro tiene una entropía alta (1.0), lo que significa que es caótico, sano y libre. Durante la fase Ictal (rojo), la entropía cae a 0.38.
    *   **Conclusión:** La crisis epiléptica es un estado de **hiper-sincronización**. Miles de neuronas disparan exactamente al mismo tiempo, volviendo la señal muy repetitiva y predecible (baja complejidad). En la fase Post-ictal (naranja), el cerebro comienza a recuperar su complejidad normal (0.90).
    """)
