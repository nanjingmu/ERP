# Stock Market Prediction Integrating Sentiment from LLMs
_A Comparative Study of Deep Learning Models_

> This repository documents the MSc Data Science extended research project **“Stock Market Prediction Integrating Sentiment from LLMs: A Comparative Study of Deep Learning Models”** (University of Manchester, 2025). It integrates **LLM-derived sentiment** with historical stock data to test whether news can improve predictive accuracy under different model architectures. 

---

## 1) Project Overview
- **End-to-end pipeline**: raw price/news → cleaning → LSA summarisation → GPT sentiment scoring → exponential decay imputation → integration with prices → training & evaluation.  
- **Two input regimes** for each model:  
  - **Non-Sentiment**: Price + Volume  
  - **Sentiment-Augmented**: Price + Volume + Sentiment  
- **Unified protocol**: 50-day lookback → predict next 3 trading days; chronological split (85% train / 15% test); early stopping; consistent scaling.   
- **Models tested**: Random Forest baseline + CNN / RNN / GRU / LSTM / **Transformer** / TimesNet. 

**Key findings**: Transformer consistently outperforms others; GRU and vanilla RNN benefit the most from sentiment; CNN/LSTM/TimesNet can degrade when sentiment is added. Sentiment contributes most for **volatile, news-driven firms** (e.g., AMD, GOOG), providing partial evidence against the semi-strong EMH. 

---

## 2) Data Requirements

### 2.1 Price data (CSV per stock)
Columns required:
- `Date` (UTC recommended), `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume`  
Used to construct 50-day input sequences and 3-day prediction labels.

### 2.2 News data (CSV per stock)
Columns required:
- `Date` (publication time, later aligned to trading days), `Url`, `Text`, `Mark` (1 if news exists that day, else 0)  
Texts are summarised with **LSA**, then scored by GPT on a 1–5 scale.

### 2.3 Study scope
Five US-listed firms: **KO, WMT, AMD, TSM, GOOG**  
Total sample: **11,277 firm-days** (see dissertation Table 3.1). 

---

## 3) Processing & Sentiment Integration

### 3.1 Pre-processing
- Remove malformed/duplicate rows; convert timestamps to **UTC**; align news with trading days.  
- Construct supervised windows: 50-day inputs → next 3-day normalised closes.  
- Normalisation: `P_tilde = (P_t / P_t0) - 1`  
- Volume and sentiment z-scored per firm. 

### 3.2 Summarisation
- News texts condensed using **Latent Semantic Analysis (LSA)** to retain key sentences and reduce cost.

### 3.3 GPT Sentiment
- GPT assigns discrete score 1–5 (1=negative, 3=neutral, 5=positive).  
- Transformed to continuous feature: rescaled to [-1,+1], then min–max to [0,1].  
- Multiple articles per day → averaged.

### 3.4 Missing days & integration
- Days without news: sentiment carried forward with exponential decay:  
  `S_t = S_(t-1) * exp(-λ)`  
- Final dataset includes: OHLCV + `Sentiment_gpt` + `News_flag` + `Scaled_sentiment`.

---

## 4) Models & Training Protocol
- **Models**: Random Forest / CNN / RNN / GRU / LSTM / Transformer / TimesNet.  
- **Inputs**: 50-day windows of (Close, Volume[, Sentiment]) → output vector of next 3 days.  
- **Split**: chronological 85% train / 15% test; validation slice from train; no shuffle.  
- **Loss**: MSE; early stopping; identical scaling across Non-Sentiment vs Sentiment-Augmented runs. 

---

## 5) Steps to Reproduce
1. Prepare raw CSVs (prices & news).  
2. Run sequentially:  
   - `preprocess.py` → `summarize.py` → `score_by_gpt.py` → `price_news_integrate.py`  
   (produces aligned datasets).  
3. Train each model via its `run.py` (outputs predictions + weights).  
4. Aggregate & compare with `integrate_result.py` → `eval_output.py` (generates evaluation tables).

---

## 6) Results (50→3; horizon-averaged; across KO/WMT/AMD/TSM/GOOG)

### 6.1 Overall performance
| Model         | Features            | MAE     | MSE       | R²     |
|---------------|---------------------|---------|-----------|--------|
| Random Forest | Non-Sentiment       | 0.0350  | 0.00280   | 0.7003 |
| Random Forest | Sentiment-Augmented | 0.0352  | 0.00285   | 0.7017 |
| CNN           | Non-Sentiment       | 0.0420  | 0.00346   | 0.663  |
| CNN           | Sentiment-Augmented | 0.0443  | 0.00370   | 0.646  |
| GRU           | Non-Sentiment       | 0.0370  | 0.00333   | 0.433  |
| GRU           | Sentiment-Augmented | 0.0306  | 0.00217   | 0.733  |
| LSTM          | Non-Sentiment       | 0.0239  | 0.00133   | 0.858  |
| LSTM          | Sentiment-Augmented | 0.0251  | 0.00147   | 0.847  |
| RNN           | Non-Sentiment       | 0.0489  | 0.00484   | 0.239  |
| RNN           | Sentiment-Augmented | 0.0451  | 0.00387   | 0.488  |
| TimesNet      | Non-Sentiment       | 0.0188  | 0.000738  | 0.759  |
| TimesNet      | Sentiment-Augmented | 0.0206  | 0.000886  | 0.718  |
| **Transformer** | **Non-Sentiment**       | **0.0067** | **0.000072** | **0.894** |
| **Transformer** | **Sentiment-Augmented** | **0.0072** | **0.000087** | **0.942** |  

### 6.2 Sentiment uplift (Δ = Sentiment − Non-Sentiment)
| Model         | ΔMAE    | ΔMSE     | ΔR²    |
|---------------|---------|----------|--------|
| Random Forest | +0.0002 | +0.00005 | +0.001 |
| CNN           | +0.0023 | +0.00024 | −0.017 |
| GRU           | −0.0064 | −0.00116 | +0.300 |
| LSTM          | +0.0012 | +0.00014 | −0.011 |
| RNN           | −0.0038 | −0.00097 | +0.249 |
| TimesNet      | +0.0018 | +0.00015 | −0.041 |
| Transformer   | +0.0005 | +0.00002 | +0.048 |  

### 6.3 Transformer by stock (R²)
| Stock | Non-Sentiment | Sentiment | ΔR²  |
|------|----------------|-----------|------|
| AMD  | 0.86           | 0.91      | +0.05 |
| GOOG | 0.82           | 0.85      | +0.03 |
| KO   | 0.72           | 0.73      | +0.01 |
| TSM  | 0.86           | 0.88      | +0.02 |
| WMT  | 0.70           | 0.71      | +0.01 |  

**Insights**
- Transformer achieves best overall performance.  
- GRU and RNN gain the most from sentiment.  
- CNN/LSTM/TimesNet may degrade with sentiment.  
- Sentiment impact is firm-specific, strongest in AMD and GOOG. 

---

## 7) Tips for Robust Reproduction
- Fix random seeds (NumPy/PyTorch); use deterministic flags.  
- Keep chronological splits (no shuffling).  
- Record summarisation method (LSA) and GPT prompt version.  
- Use early stopping; tune decay constant λ for sentiment imputation. 

---

## 8) Limitations & Future Work
- Only 5 firms; extend to S&P 500 / international markets.  
- Single news source (Nasdaq); add Bloomberg/Reuters/social media.  
- Short-horizon forecasts only; future work should test economic metrics (Sharpe ratio, drawdown) and backtesting.  

---

## 9) Citation
> Mu, N. (2025). *Stock Market Prediction Integrating Sentiment from LLMs: A Comparative Study of Deep Learning Models.* MSc Data Science extended research project, University of Manchester.  

```bibtex
@report{mu2025stockllm,
  title   = {Stock Market Prediction Integrating Sentiment from LLMs: A Comparative Study of Deep Learning Models},
  author  = {Mu, Nanjing},
  year    = {2025},
  school  = {University of Manchester},
  note    = {Extended research project}
}
