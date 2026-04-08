# 🛣️ 路面碳排與績效 AI 預測系統

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-pavement-ai.streamlit.app/)

> 整合 ANN 碳排模型（5特徵 / 8特徵）與 XGBoost 結構績效模型，結合 XAI 可解釋分析。

---

## 🌟 功能特色

| 模型 | 說明 | 輸入特徵數 |
|------|------|----------|
| **ANN-5** | 基礎碳排預測（5折集成） | 9（含One-Hot） |
| **ANN-8** | 含重車特性碳排預測（5折集成） | 11（含One-Hot） |
| **XGBoost** | 結構績效預測 | 25 |

- ✅ 5 折 Ensemble 集成，提供預測均值與不確定度區間
- ✅ 模型比較分頁（ANN-5 vs ANN-8 差異分析）
- ✅ XGBoost 特徵重要性視覺化

---

## 📁 檔案結構

```
├── app.py                    # 主程式
├── requirements.txt          # 套件清單
├── .streamlit/
│   └── config.toml           # 主題設定
├── ann5_model_0.keras ~ ann5_model_4.keras   # ANN-5 集成模型
├── ann8_model_0.keras ~ ann8_model_4.keras   # ANN-8 集成模型
├── ann5_metadata.pkl         # ANN-5 元資料
├── ann8_metadata.pkl         # ANN-8 元資料
├── scaler_x_ann5.pkl         # ANN-5 輸入特徵欄位名稱
├── scaler_y_ann5.pkl         # ANN-5 輸出 StandardScaler
├── scaler_x_ann8.pkl         # ANN-8 輸入特徵欄位名稱
├── scaler_y_ann8.pkl         # ANN-8 輸出 StandardScaler
├── xgb_feature_columns.pkl   # XGBoost 特徵欄位
└── xgb_trained_models.pkl    # XGBoost 訓練模型
```

---

## 🚀 部署到 Streamlit Community Cloud

### 步驟一：建立 GitHub 儲存庫

1. 前往 [github.com](https://github.com) 並登入
2. 點擊右上角 **「+ New repository」**
3. 命名為 `pavement-carbon-ai`（或您喜歡的名稱）
4. 選擇 **Public**（Streamlit Cloud 免費版需要 Public repo）
5. 點擊 **「Create repository」**

### 步驟二：上傳所有檔案

**方法 A：直接在 GitHub 網頁上傳**
1. 進入剛建立的 repo
2. 點擊 **「uploading an existing file」** 或 **「Add file → Upload files」**
3. 將以下所有檔案拖曳上傳：
   - `app.py`
   - `requirements.txt`
   - `.streamlit/config.toml`（先建立 `.streamlit` 資料夾）
   - 所有 `.keras` 模型檔（共 10 個）
   - 所有 `.pkl` 檔案（共 8 個）
4. 點擊 **「Commit changes」**

**方法 B：使用 Git 命令（若已安裝 Git）**
```bash
git clone https://github.com/你的帳號/pavement-carbon-ai.git
# 將所有檔案複製到此資料夾
git add .
git commit -m "Initial deployment"
git push origin main
```

### 步驟三：部署到 Streamlit Cloud

1. 前往 [share.streamlit.io](https://share.streamlit.io)
2. 點擊 **「Sign in with GitHub」** 並授權
3. 點擊 **「New app」**
4. 選擇您的 repository：`pavement-carbon-ai`
5. Branch：`main`
6. Main file path：`app.py`
7. 點擊 **「Deploy!」** 🎉

部署約需 3–5 分鐘，完成後您會得到一個永久網址，如：
```
https://pavement-carbon-ai.streamlit.app/
```

---

## ⚠️ 注意事項

- **scikit-learn 版本**：模型使用 1.5.2 訓練，`requirements.txt` 已固定版本
- **TensorFlow**：Streamlit Cloud 支援 TensorFlow，但首次載入需約 30 秒
- **檔案大小**：GitHub 單檔限制 100MB；若 `.keras` 超過，改用 [Git LFS](https://git-lfs.github.com/)

---

## 📖 引用

若使用本系統進行研究，請引用：
> [您的論文標題]，[作者]，[年份]

---

*Built with ❤️ using Streamlit + TensorFlow + XGBoost*
