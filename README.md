# NVDA Trading Intelligence

NVIDIA-only market research dashboard built with Streamlit.

## Features
- NVIDIA / NVDA news headlines with keyword sentiment and impact labels
- NVDA price history and technical indicators
- Options chain scanner with liquidity filters
- Estimated Black–Scholes Greeks
- Optional OpenAI-powered news briefing
- Five-minute dashboard refresh

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository named `nvda-trading-intelligence`.
2. Upload `app.py` and `requirements.txt` to the repository root.
3. Go to https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select your repository and branch.
5. Set **Main file path** to `app.py`.
6. Click **Deploy**.

### Optional OpenAI API key
The app's AI briefing uses `OPENAI_API_KEY` if configured. In Streamlit Cloud:
- Open your app's **Settings** → **Secrets**.
- Add:

```toml
OPENAI_API_KEY = "your-api-key"
OPENAI_MODEL = "gpt-4.1-mini"
```

Do not commit API keys to GitHub. OpenAI API usage is billed separately from a ChatGPT subscription.

## Run locally on Windows

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Important notes
- Market/news/options data comes from third-party public/free sources and may be delayed, incomplete, or rate-limited.
- Options Greeks are estimates, not broker quotes.
- No trade execution is enabled. This is a research and educational dashboard, not investment advice.
