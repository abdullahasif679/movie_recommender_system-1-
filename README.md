# Movie Recommendation System

A content-based movie recommender built with Streamlit, pandas, and scikit-learn.

## Files required to run the website

- `app.py` — Streamlit application
- `movies_dict.pkl` — processed movie titles, IDs, and text tags
- `requirements.txt` — Python dependencies

The original 185 MB `similarity.pkl` file is deliberately not included. The app rebuilds the same CountVectorizer representation from the saved tags and calculates similarity only for the movie selected by the visitor. This keeps the deployed app much smaller.

## Run locally

Use Python 3.12 or 3.13.

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

Install the packages:

```bash
python -m pip install -r requirements.txt
```

Add your TMDB API key as an environment variable for the current PowerShell window:

```powershell
$env:TMDB_API_KEY="PASTE_YOUR_NEW_TMDB_KEY_HERE"
```

Start the website:

```bash
streamlit run app.py
```

## Deploy free with Streamlit Community Cloud

1. Create a GitHub repository. You may use a public repository, or a private repository after authorizing Streamlit Community Cloud to access it.
2. Upload these four files to the repository's root:
   - `app.py`
   - `movies_dict.pkl`
   - `requirements.txt`
   - `.gitignore`
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app** → **Yup, I have an app**.
5. Select your repository, the `main` branch, and `app.py` as the app file.
6. Open **Advanced settings** and choose Python 3.12.
7. In the **Secrets** field, enter the following TOML, replacing the placeholder with your newly generated TMDB API key:

   ```toml
   TMDB_API_KEY = "PASTE_YOUR_NEW_TMDB_KEY_HERE"
   ```

8. Click **Deploy**. Streamlit will give your app a public `streamlit.app` URL.

Do not upload a real `secrets.toml`, `.env`, or API key to GitHub.

## Important security note

The original `app.py` had a TMDB API key written directly in the source code. Treat that key as exposed: revoke or regenerate it in your TMDB account, then use the replacement only in Streamlit's Secrets settings or a local environment variable.

## Not required by the deployed app

The original notebook, raw CSV datasets, local `.venv` folder, IDE settings, and original `similarity.pkl` are not needed to run the deployed website. Keep them separately for your coursework/model documentation.
