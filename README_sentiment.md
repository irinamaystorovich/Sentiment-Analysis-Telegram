
# Sentiment Analysis of Russian-language Social Media About the War

## Overview
This project builds an **end-to-end sentiment analysis pipeline** for Russian-language posts related to the **war**, and then performs **statistical tests** to compare sentiment between **pro-war** and **anti-war** groups. It uses the Russian NLP package **dostoevsky** (FastTextSocialNetworkModel) for sentiment inference and **SciPy** for inferential statistics.

## What it does
- **Loads & consolidates posts** (JSON exports from Telegram channels) into a single DataFrame.  
- **Preprocesses text**: lowercasing, punctuation cleanup, tokenization, **Russian stopword** removal, and a simple emoji filter.  
- **Infers sentiment** for each message (**negative / neutral / positive**) with **dostoevsky**’s FastText model.  
- **Exports labeled data** (e.g., `pro_war.csv`) to disk/Drive.  
- **Compares groups** (pro-war vs anti-war) using:  
  - t-test, ANOVA (parametric)  
  - Mann-Whitney U, Kruskal-Wallis (non-parametric)  
  and reports p-values and basic descriptive statistics.

## Pipeline
1. **Data ingest**: read multiple Telegram JSON files into `df_*`, append into a master `df`.  
2. **Message extraction**: flatten nested `messages` and collect `text` fields into `df_message`.  
3. **Preprocessing**:  
   - lowercasing  
   - punctuation + newline cleanup  
   - tokenization & Russian stopword removal (NLTK)  
   - basic emoji filtering (drop non-BMP chars)  
4. **Inference**: use `FastTextSocialNetworkModel` to get per-message sentiment scores; assemble to `df_sent`.  
5. **Persistence**: write `.csv` with `message`, `negative`, `neutral`, `positive`.  
6. **Statistics**: load `pro_war.csv` and `anti_war.csv`; compare **negative** scores across groups with parametric & non-parametric tests; print p-values and significance decisions.


## Requirements
- Python 3.10+
- `dostoevsky`, `nltk`, `pandas`, `scipy`, `plotly` (optional)
- NLTK Russian stopwords (`nltk.download('stopwords')`)

Example `requirements.txt`:
```
dostoevsky
pandas
nltk
scipy
plotly
```

## Quick start (Colab/Local)
```bash
pip install -r requirements.txt
python -m dostoevsky download fasttext-social-network-model
python src/preprocess.py --in data/raw --out data/processed/messages.csv
python src/infer_sentiment.py --in data/processed/messages.csv --out data/processed/pro_war.csv
python src/stats.py --pro data/processed/pro_war.csv --anti data/processed/anti_war.csv
```

