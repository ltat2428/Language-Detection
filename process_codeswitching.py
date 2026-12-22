# %%
import pandas as pd
from collections import Counter
from pathlib import Path
import ast

ROOT_DIR = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'dataset').is_dir())
RAW_DIR = ROOT_DIR / 'dataset' / 'prepared' / 'code_switching'

df_de = pd.read_csv(RAW_DIR / 'Manu_corpus.csv')
df_es = pd.read_csv(RAW_DIR / 'lid_spaeng.csv')

print("--- Columns of Denglish (English - German) ---")
print(df_de.columns.tolist())
print(df_de.head(5))
print("categ labels:", df_de['categ'].astype(str).value_counts().to_dict()) 

print("\n--- Columns of LinCE (English - Spanish) ---")
print(df_es.columns.tolist())
print(df_es.head(5))
cnt = Counter()                                                             
for a in df_es['answer']:
    cnt.update(ast.literal_eval(str(a)))
print("answer labels:", dict(cnt))

# %%
import ast
import json
import random
import re
import unicodedata
import pandas as pd

from pathlib import Path
from unidecode import unidecode
from wordfreq import zipf_frequency

random.seed(42)

def is_mixed(tags):
  mix = {t[0] for t in tags}
  return 'A' in mix and 'B' in mix

ROOT_DIR = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'dataset').is_dir())
RAW_DIR = ROOT_DIR / 'dataset' / 'prepared' / 'code_switching'
OUT_PATH = ROOT_DIR / 'dataset' / 'processed' / 'codeswitching.csv'
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# SHARED FUNCTIONS (NOISE FILTERING + LENGTH CLASSIFICATION)

NOISE_TOKENS = {'<punct>', 'RT', '$newline$', '<EOS>'}
EDGE_PUNCT = re.compile(r'^[^\w]+|[^\w]+$')
CLITICS = ("n't", "'s", "'re", "'ve", "'ll", "'d", "'m")
EMOTICON = re.compile(r'(?<!\d):-?[3vVDP]+(?!\w)')

def has_vowel(tok):
  base = unicodedata.normalize('NFD', tok).lower()
  return any(c in 'aeiouy' for c in base)


def is_noise(tok):
  """True if the token is noise: mention, hashtag, link, noise token, gibberish."""
  if tok in NOISE_TOKENS:
    return True
  t = tok.strip()
  if t.startswith(('@', '#', 'http', 'www')):
    return True
  core = EDGE_PUNCT.sub('', t)
  if not core or not any(c.isalnum() for c in core):  # punctuation only
    return True
  if re.search(r'(.)\1{4,}', core):                    # one character repeated >= 5 times
    return True
  if core.isalpha() and len(core) >= 5 and not has_vowel(core):  # e.g. ghdhsghshhsgs
    return True
  if re.fullmatch(r'[A-Za-z]{5,}\d{2,}', core):        # e.g. Affiliate66
    return True
  return False


def clean_tokens(tokens, tags):
  """Filter noise on the FULL sentence, keeping tags aligned with tokens."""
  out_t, out_g = [], []
  for tok, tag in zip(tokens, tags):
    if tag is None or is_noise(tok):
      continue
    core = EDGE_PUNCT.sub('', EMOTICON.sub('', tok.strip()))
    # merge LinCE clitics ("do" + "n't") into the previous token
    if out_t and core.lower() in CLITICS:
      out_t[-1] += core
      continue
    # split if the token contains internal whitespace, so token count = word count
    for w in core.split():
      w = EDGE_PUNCT.sub('', w)
      if w and not is_noise(w):
        out_t.append(w)
        out_g.append(tag)
  return out_t, out_g


def bucket(n_words):
  """Classify by word count AFTER cleaning."""
  if n_words >= 7:
    return 'full'
  if 4 <= n_words <= 6:
    return 'short'
  if 2 <= n_words <= 3:
    return 'very_short'
  return None


def build_samples(tokens, tags, require_mixed=True):
  """From 1 sentence -> up to 3 samples, with a label for each word."""
  tokens, tags = clean_tokens(tokens, tags)
  n = len(tokens)
  out = []

  def sample(s, e, name):
    return (' '.join(tokens[s:e]), ' '.join(t[1] for t in tags[s:e]), name)

  full_type = bucket(n)
  if full_type and (not require_mixed or is_mixed(tags)):
    out.append(sample(0, n, full_type))

  for lo, hi, name in [(2, 3, 'very_short'), (4, 6, 'short')]:
    cands = []
    for length in range(lo, hi + 1):
      if length >= n:
        continue
      for s in range(n - length + 1):
        if is_mixed(tags[s:s + length]):
          cands.append(sample(s, s + length, name))
    if cands:
      out.append(random.choice(cands))
  return out


records = []


def add(samples, pair):
  for text, token_labels, ltype in samples:
    records.append({'text': text, 'label': pair,
                    'token_labels': token_labels, 'length_type': ltype})



# DENGLISH (ENGLISH - GERMAN)

df_de_raw = pd.read_csv(RAW_DIR / 'Manu_corpus.csv')
df_de_clean = df_de_raw[
    (~df_de_raw['categ'].isin(['<EOS>', '<EOP>']))
    & (df_de_raw['token'].notna())
    & (df_de_raw['token'].astype(str) != '$newline$')
].copy()
df_de_clean['token'] = df_de_clean['token'].astype(str)
df_de_clean['categ'] = df_de_clean['categ'].astype(str)

DE_MAP = {'1': ('A', 'en'), '2': ('B', 'de')}
for _, g in df_de_clean.groupby(['source', 'sen_id', 'sen_num'], sort=False):
  tokens = g['token'].tolist()
  tags = [DE_MAP.get(c, ('O', 'other')) for c in g['categ']]
  add(build_samples(tokens, tags), 'de-en')


# LINCE (ENGLISH - SPANISH)

df_es_raw = pd.read_csv(RAW_DIR / 'lid_spaeng.csv')
ES_MAP = {'lang1': ('A', 'en'), 'lang2': ('B', 'es'),
          'other': ('O', 'other'), 'unk': None}
for _, row in df_es_raw.iterrows():
  try:
    tokens = ast.literal_eval(str(row['tokens']))
    labels = ast.literal_eval(str(row['answer']))
  except Exception:
    continue
  if len(tokens) != len(labels):
    continue
  tags = [ES_MAP.get(l, ('O', 'other')) for l in labels]
  add(build_samples(tokens, tags), 'es-en')


# VIETMIX (VIETNAMESE - ENGLISH)

EN_MIN_ZIPF = 2.0   # English vocabulary frequency threshold, adjust if needed
INTERJ = {
    'hehe', 'hihi', 'haha', 'hahaha', 'huhu', 'hix', 'kaka', 'kkk',   
    'hmm', 'awww', 'awwww', 'huh', 'ah', 'oh',                         
    'hai', 'hue',                                                      
}

AMBIGUOUS = {'an', 'to', 'do', 'can', 'me', 'ban', 'con', 'tin', 'mn', 'ko', 'wean'}

def is_real_english(w):
  """Real English word: no Vietnamese diacritics, in the standard vocabulary, not an interjection."""
  if w != unidecode(w):                        # has Vietnamese diacritics (or unusual characters)
    return False
  # EDITED LINE: added "w in AMBIGUOUS"
  if w in INTERJ or w in AMBIGUOUS or not w.replace("'", '').isalpha():
    return False
  return zipf_frequency(w, 'en') >= EN_MIN_ZIPF


with open(RAW_DIR / 'vietmix_test_set.jsonl', 'r', encoding='utf-8') as f:
  for line in f:
    if not line.strip():
      continue
    item = json.loads(line)
    vi_text = re.sub(r'\s+', ' ', str(item.get('vi', '')).strip())
    en_text = str(item.get('en', '')).replace('’', "'")

    # split into complete words, then filter: drop words with diacritics, intersect with English vocabulary
    en_words = set()
    for raw in en_text.split():
      w = EDGE_PUNCT.sub('', raw.lower())
      if len(w) >= 2 and is_real_english(w):
        en_words.add(w)

    tokens = vi_text.split()
    tags = []
    for t in tokens:
      core = EDGE_PUNCT.sub('', EMOTICON.sub('', t).lower())
      core = unicodedata.normalize('NFC', core)
      if core in en_words:
        tags.append(('B', 'en'))
      elif core in INTERJ or core == 'wean' or not core.isalpha():
        tags.append(('O', 'other'))
      elif core != unidecode(core):
        tags.append(('A', 'vi'))
      else:
        tags.append(('O', 'vi'))

    add(build_samples(tokens, tags), 'vi-en')


# MERGE + VALIDATION

df_final = pd.DataFrame(records, columns=['text', 'label', 'token_labels', 'length_type'])
df_final = df_final.dropna(subset=['text'])
df_final = df_final[df_final['text'].str.strip() != '']
df_final = df_final.drop_duplicates(
    subset=['text', 'length_type']
).reset_index(drop=True)

df_final['n_words'] = df_final['text'].str.split().str.len()

MAX_WORDS = 100
before = len(df_final)
df_final = df_final[df_final['n_words'] <= MAX_WORDS].reset_index(drop=True)
print(f'Removed {before - len(df_final)} samples longer than {MAX_WORDS} words')

RANGES = {'very_short': (2, 3), 'short': (4, 6), 'full': (7, MAX_WORDS)}
for ltype, (lo, hi) in RANGES.items():
  m = df_final['length_type'] == ltype
  bad = df_final[m & ~df_final['n_words'].between(lo, hi)]
  if len(bad):
    print(f'⚠️ {ltype}: {len(bad)} samples outside the length range')
    print(bad[['text', 'n_words']].head(10).to_string())
  assert bad.empty, f'Wrong length range: {ltype}'

print('--- SUMMARY OF CODESWITCHING.CSV (3 LANGUAGE PAIRS) ---')
print(df_final['length_type'].value_counts())
print('\n--- Word count statistics by group ---')
print(df_final.groupby('length_type')['n_words'].describe()[['count', 'min', 'max']])
for ltype in ['very_short', 'short', 'full']:
  print(f'\n--- Last 5 {ltype} samples in file ---')
  print(df_final[df_final['length_type'] == ltype].tail(5)[['text', 'length_type']])
 
df_final.drop(columns='n_words').to_csv(
    OUT_PATH, index=False, encoding='utf-8-sig'
)
print(f'\n File exported: {OUT_PATH}')


