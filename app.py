import streamlit as st
import numpy as np
import pandas as pd
import pickle
import joblib
import os

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="路面碳排 & 績效預測系統",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load Models (cached) ──────────────────────────────────────────────────────
MODEL_DIR = os.path.dirname(__file__)

@st.cache_resource
def load_ann_resources(family):
    """Load ANN ensemble + scalers for a given family (ann5 or ann8)."""
    import tensorflow as tf
    models = []
    for i in range(5):
        path = os.path.join(MODEL_DIR, f"{family}_model_{i}.keras")
        models.append(tf.keras.models.load_model(path))
    with open(os.path.join(MODEL_DIR, f"scaler_x_{family}.pkl"), "rb") as f:
        col_names = pickle.load(f)          # numpy array of column names
    scaler_y = joblib.load(os.path.join(MODEL_DIR, f"scaler_y_{family}.pkl"))
    with open(os.path.join(MODEL_DIR, f"{family}_metadata.pkl"), "rb") as f:
        meta = pickle.load(f)
    return models, col_names, scaler_y, meta

@st.cache_resource
def load_xgb_resources():
    import xgboost as xgb
    models = joblib.load(os.path.join(MODEL_DIR, "xgb_trained_models.pkl"))
    with open(os.path.join(MODEL_DIR, "xgb_feature_columns.pkl"), "rb") as f:
        cols = pickle.load(f)
    return models, cols

# ── Traffic Mapping ───────────────────────────────────────────────────────────
TRAFFIC_MAP = {"Ⅲ": 318, "IV": 1706, "V": 1824, "VI": 12058, "Ⅶ": 14414}

# ── Prediction Helper ─────────────────────────────────────────────────────────
def predict_ann(models, col_names, scaler_y, input_dict):
    """Build feature vector → ensemble predict → inverse transform."""
    row = {}
    for col in col_names:
        row[col] = input_dict.get(col, 0.0)
    X = np.array([[row[c] for c in col_names]], dtype=np.float32)
    preds = np.array([m.predict(X, verbose=0)[0][0] for m in models])
    mean_scaled = preds.mean()
    std_scaled  = preds.std()
    # inverse: expm1(scaler_y.inverse_transform(...))
    mean_val = np.expm1(scaler_y.inverse_transform([[mean_scaled]])[0][0])
    # propagate std (approximate)
    lo = np.expm1(scaler_y.inverse_transform([[mean_scaled - std_scaled]])[0][0])
    hi = np.expm1(scaler_y.inverse_transform([[mean_scaled + std_scaled]])[0][0])
    return mean_val, lo, hi

def build_ann5_input(speed, traffic_grade, surf_thick, base_thick,
                     surf_mat, base_mat):
    ntot = TRAFFIC_MAP[traffic_grade]
    d = {
        "速度": speed,
        "面層厚度 (M)": surf_thick,
        "底層厚度 (M)": base_thick,
        "總車流Ntot": ntot,
        "面層材料_再生瀝青": 1.0 if surf_mat == "再生瀝青" else 0.0,
        "面層材料_溫拌瀝青": 1.0 if surf_mat == "溫拌瀝青" else 0.0,
        "面層材料_熱拌瀝青": 1.0 if surf_mat == "熱拌瀝青" else 0.0,
        "底層材料_冷拌瀝青": 1.0 if base_mat == "冷拌瀝青" else 0.0,
        "底層材料_碎石級配": 1.0 if base_mat == "碎石級配" else 0.0,
    }
    return d

def build_ann8_input(speed, traffic_grade, surf_thick, base_thick,
                     surf_mat, base_mat, rHV, WHV_avg):
    ntot = TRAFFIC_MAP[traffic_grade]
    d = {
        "速度": speed,
        "面層厚度 (M)": surf_thick,
        "底層厚度 (M)": base_thick,
        "rHV": rHV,
        "WHV,avg (tons)": WHV_avg,
        "總車流Ntot": ntot,
        "面層材料_再生瀝青": 1.0 if surf_mat == "再生瀝青" else 0.0,
        "面層材料_溫拌瀝青": 1.0 if surf_mat == "溫拌瀝青" else 0.0,
        "面層材料_熱拌瀝青": 1.0 if surf_mat == "熱拌瀝青" else 0.0,
        "底層材料_冷拌瀝青": 1.0 if base_mat == "冷拌瀝青" else 0.0,
        "底層材料_碎石級配": 1.0 if base_mat == "碎石級配" else 0.0,
    }
    return d

# ── XGBoost Structural Performance Input ─────────────────────────────────────
XGB_TRAFFIC_COLS = ["traffic_level_Ⅲ", "traffic_level_IV",
                    "traffic_level_V",  "traffic_level_VI", "traffic_level_Ⅶ"]
XGB_BASE_MAT_COLS = ["base_material_冷拌瀝青",
                     "base_material_底層（水泥處理底層 CTB）",
                     "base_material_碎石級配"]

def build_xgb_input(xgb_cols, surf_thick, surf_E, base_thick, base_E,
                    speed, P, U11, U12, S122, F1211, traffic_grade, base_mat):
    total_thick = surf_thick + base_thick
    thick_ratio  = surf_thick / (base_thick + 1e-9)
    mod_ratio    = surf_E / (base_E + 1e-9)
    surf_proxy   = surf_thick * surf_E
    base_proxy   = base_thick * base_E
    traffic_speed = (TRAFFIC_MAP[traffic_grade]) * speed
    log_P = np.log1p(P)

    row = {
        "surface_thickness_m": surf_thick,
        "surface_E_MPa": surf_E,
        "base_thickness_m": base_thick,
        "base_E_MPa": base_E,
        "speed_kmh": speed,
        "P": P,
        "U11": U11,
        "U12": U12,
        "S122": S122,
        "F1211": F1211,
        "total_thickness_m": total_thick,
        "thickness_ratio": thick_ratio,
        "modulus_ratio": mod_ratio,
        "surface_structural_proxy": surf_proxy,
        "base_structural_proxy": base_proxy,
        "traffic_x_speed": traffic_speed,
        "log_P": log_P,
    }
    for col in XGB_TRAFFIC_COLS:
        grade_key = col.replace("traffic_level_", "")
        row[col] = 1.0 if traffic_grade == grade_key else 0.0
    for col in XGB_BASE_MAT_COLS:
        mat_key = col.replace("base_material_", "")
        row[col] = 1.0 if base_mat == mat_key else 0.0

    X = np.array([[row.get(c, 0.0) for c in xgb_cols]], dtype=np.float32)
    return X

# ══════════════════════════════════════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════════════════════════════════════
st.title("🛣️ 路面碳排 & 績效 AI 預測系統")
st.markdown(
    "整合 **ANN 碳排模型**（5 特徵 / 8 特徵）與 **XGBoost 結構績效模型**，"
    "支援 XAI 可解釋分析，適用於論文展示與實務評估。"
)

tab_ann5, tab_ann8, tab_xgb, tab_compare = st.tabs(
    ["🌿 ANN-5 碳排預測", "🔬 ANN-8 碳排預測（含車輛特性）",
     "⚙️ XGBoost 結構績效", "📊 模型比較"]
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ 共用參數")
    speed        = st.selectbox("設計速度 (km/h)", [60, 80, 100, 120], index=1)
    traffic_grade = st.selectbox("交通量等級", list(TRAFFIC_MAP.keys()), index=2)
    surf_thick   = st.number_input("面層厚度 (m)", 0.01, 0.20, 0.05, 0.005, format="%.3f")
    base_thick   = st.number_input("底層厚度 (m)", 0.05, 0.50, 0.20, 0.010, format="%.3f")
    surf_mat     = st.selectbox("面層材料", ["熱拌瀝青", "溫拌瀝青", "再生瀝青"])
    base_mat     = st.selectbox("底層材料", ["碎石級配", "冷拌瀝青", "底層（水泥處理底層 CTB）"])
    st.divider()
    st.caption(f"對應總車流 Ntot = **{TRAFFIC_MAP[traffic_grade]:,}** 輛/日")

# ── ANN-5 Tab ─────────────────────────────────────────────────────────────────
with tab_ann5:
    st.subheader("🌿 ANN-5：基礎碳排預測")
    st.info("使用 6 個特徵（速度、交通量、面/底層厚度與材料），以 5 折集成預測碳排量。")

    if st.button("▶ 執行 ANN-5 預測", type="primary", key="run_ann5"):
        with st.spinner("載入模型並預測中..."):
            try:
                models5, cols5, sy5, meta5 = load_ann_resources("ann5")
                inp = build_ann5_input(speed, traffic_grade, surf_thick,
                                       base_thick, surf_mat, base_mat)
                mean_val, lo, hi = predict_ann(models5, cols5, sy5, inp)

                col1, col2, col3 = st.columns(3)
                col1.metric("預測碳排量 (tCO₂e)", f"{mean_val:.4f}")
                col2.metric("下界 (−1σ)",          f"{lo:.4f}")
                col3.metric("上界 (+1σ)",           f"{hi:.4f}")

                st.success(f"✅ 集成預測完成（5 個模型平均）")

                # Feature importance visualization (input values)
                st.subheader("輸入特徵值")
                df_inp = pd.DataFrame({"特徵": list(inp.keys()),
                                       "數值": list(inp.values())})
                st.dataframe(df_inp, use_container_width=True)

            except Exception as e:
                st.error(f"預測失敗：{e}")
                st.exception(e)

# ── ANN-8 Tab ─────────────────────────────────────────────────────────────────
with tab_ann8:
    st.subheader("🔬 ANN-8：含重車特性碳排預測")
    st.info("在 ANN-5 基礎上加入 **重車比例 rHV** 與 **平均重車重量 WHV,avg**，提高預測精度。")

    col_a, col_b = st.columns(2)
    with col_a:
        rHV = st.slider("重車比例 rHV (%)", 0.0, 100.0, 20.0, 0.5) / 100.0
    with col_b:
        WHV_avg = st.number_input("平均重車重量 WHV,avg (tons)", 1.0, 100.0, 25.0, 0.5)

    if st.button("▶ 執行 ANN-8 預測", type="primary", key="run_ann8"):
        with st.spinner("載入模型並預測中..."):
            try:
                models8, cols8, sy8, meta8 = load_ann_resources("ann8")
                inp8 = build_ann8_input(speed, traffic_grade, surf_thick,
                                        base_thick, surf_mat, base_mat,
                                        rHV, WHV_avg)
                mean_val8, lo8, hi8 = predict_ann(models8, cols8, sy8, inp8)

                col1, col2, col3 = st.columns(3)
                col1.metric("預測碳排量 (tCO₂e)", f"{mean_val8:.4f}")
                col2.metric("下界 (−1σ)",          f"{lo8:.4f}")
                col3.metric("上界 (+1σ)",           f"{hi8:.4f}")

                st.success("✅ ANN-8 集成預測完成（5 個模型平均）")

                st.subheader("輸入特徵值")
                df_inp8 = pd.DataFrame({"特徵": list(inp8.keys()),
                                        "數值": list(inp8.values())})
                st.dataframe(df_inp8, use_container_width=True)

            except Exception as e:
                st.error(f"預測失敗：{e}")
                st.exception(e)

# ── XGBoost Tab ───────────────────────────────────────────────────────────────
with tab_xgb:
    st.subheader("⚙️ XGBoost：結構績效預測")
    st.info("輸入鋪面結構力學參數，預測結構績效指標（需額外力學分析結果作為輸入）。")

    c1, c2 = st.columns(2)
    with c1:
        surf_E = st.number_input("面層模數 surface_E (MPa)", 100, 20000, 3000, 100)
        base_E = st.number_input("底層模數 base_E (MPa)",    100, 10000, 500,  50)
        P      = st.number_input("輪載重 P (kN)", 1.0, 200.0, 80.0, 1.0)
    with c2:
        U11   = st.number_input("水平位移 U11 (mm)", -10.0, 10.0, 0.1, 0.01, format="%.4f")
        U12   = st.number_input("垂直位移 U12 (mm)", -10.0, 10.0, -0.5, 0.01, format="%.4f")
        S122  = st.number_input("剪應力 S122 (kPa)", -5000.0, 5000.0, -100.0, 1.0)
        F1211 = st.number_input("疲勞應變 F1211 (με)", -5000.0, 5000.0, 200.0, 1.0)

    if st.button("▶ 執行 XGBoost 預測", type="primary", key="run_xgb"):
        with st.spinner("載入 XGBoost 模型並預測中..."):
            try:
                xgb_models, xgb_cols = load_xgb_resources()
                X_xgb = build_xgb_input(
                    xgb_cols, surf_thick, surf_E, base_thick, base_E,
                    speed, P, U11, U12, S122, F1211, traffic_grade, base_mat
                )

                if isinstance(xgb_models, dict):
                    st.subheader("各目標預測結果")
                    results = {}
                    for target, model in xgb_models.items():
                        pred = model.predict(X_xgb)[0]
                        results[target] = pred
                    df_res = pd.DataFrame({"指標": list(results.keys()),
                                           "預測值": list(results.values())})
                    st.dataframe(df_res, use_container_width=True)

                    # Feature importance
                    st.subheader("特徵重要性（第一個目標）")
                    first_model = list(xgb_models.values())[0]
                    if hasattr(first_model, 'feature_importances_'):
                        fi = pd.DataFrame({
                            "特徵": xgb_cols,
                            "重要性": first_model.feature_importances_
                        }).sort_values("重要性", ascending=False).head(15)
                        st.bar_chart(fi.set_index("特徵"))
                else:
                    preds = [m.predict(X_xgb)[0] for m in xgb_models]
                    st.metric("XGBoost 預測值（集成平均）", f"{np.mean(preds):.4f}")

                st.success("✅ XGBoost 預測完成")

            except Exception as e:
                st.error(f"XGBoost 預測失敗：{e}")
                st.exception(e)

# ── Compare Tab ───────────────────────────────────────────────────────────────
with tab_compare:
    st.subheader("📊 ANN-5 vs ANN-8 模型比較")
    st.info("同時執行兩個碳排模型，比較重車特性對預測結果的影響。")

    rHV_c   = st.slider("重車比例 rHV (%)", 0.0, 100.0, 20.0, 0.5, key="rHV_c") / 100.0
    WHV_c   = st.number_input("平均重車重量 WHV,avg (tons)", 1.0, 100.0, 25.0, key="WHV_c")

    if st.button("▶ 同時執行兩個模型比較", type="primary", key="run_compare"):
        with st.spinner("載入並比較兩個模型..."):
            try:
                models5, cols5, sy5, _ = load_ann_resources("ann5")
                models8, cols8, sy8, _ = load_ann_resources("ann8")

                inp5 = build_ann5_input(speed, traffic_grade, surf_thick,
                                        base_thick, surf_mat, base_mat)
                inp8 = build_ann8_input(speed, traffic_grade, surf_thick,
                                        base_thick, surf_mat, base_mat,
                                        rHV_c, WHV_c)

                m5, l5, h5 = predict_ann(models5, cols5, sy5, inp5)
                m8, l8, h8 = predict_ann(models8, cols8, sy8, inp8)

                diff = m8 - m5
                diff_pct = (diff / m5 * 100) if m5 != 0 else 0

                c1, c2, c3 = st.columns(3)
                c1.metric("ANN-5 預測 (tCO₂e)", f"{m5:.4f}")
                c2.metric("ANN-8 預測 (tCO₂e)", f"{m8:.4f}")
                c3.metric("差異",               f"{diff:+.4f}",
                          delta=f"{diff_pct:+.1f}%")

                # Bar chart comparison
                df_cmp = pd.DataFrame({
                    "模型": ["ANN-5 (基礎)", "ANN-8 (含重車)"],
                    "碳排量 (tCO₂e)": [m5, m8],
                    "下界": [l5, l8],
                    "上界": [h5, h8],
                })
                st.dataframe(df_cmp, use_container_width=True)

                st.success("✅ 比較完成")

            except Exception as e:
                st.error(f"比較失敗：{e}")
                st.exception(e)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "🎓 路面碳排與績效 AI 預測系統 · 結合 XAI 可解釋人工智慧 · "
    "模型：ANN-5 / ANN-8（碳排）+ XGBoost（結構績效）"
)
