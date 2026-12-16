"""
Pilot: zero-shot section classification on 50 test sentences.
Goal: confirm data loading, model inference, label parsing, and macro-F1 all work end to end.

Colab setup (run once):
    !pip install -q transformers accelerate datasets scikit-learn
"""
import random, re, json, torch
from collections import Counter
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import f1_score

SEED = 0
N_PILOT = 50
MODEL = "Qwen/Qwen2.5-3B-Instruct"
random.seed(SEED)

# 1) Data ---------------------------------------------------------------
ds = load_dataset("armanc/pubmed-rct20k")
print(ds)                       # check split names and column names first
test = ds["test"]
label_col = "label"             # adjust if print(ds) shows another name
text_col = "text"

def to_str(x, split):
    feat = split.features[label_col]
    return feat.int2str(x) if hasattr(feat, "int2str") else str(x)

labels_all = [to_str(x, test) for x in test[label_col]]
LABELS = sorted(set(l.upper() for l in labels_all))
print("labels:", LABELS)
print("test distribution:", Counter(labels_all))

idx = random.sample(range(len(test)), N_PILOT)
samples = [(test[i][text_col], to_str(test[i][label_col], test).upper()) for i in idx]

# 2) Model --------------------------------------------------------------
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="auto")

INSTRUCTION = (
    "Classify the following sentence from a biomedical abstract into exactly one section label: "
    + ", ".join(LABELS)
    + ".\nAnswer with the label only."
)

def predict(sentence):
    msgs = [{"role": "user", "content": f"{INSTRUCTION}\n\nSentence: {sentence}\nLabel:"}]
    enc = tok.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    out = model.generate(**enc, max_new_tokens=8, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

def parse(raw):
    up = raw.upper()
    for lab in LABELS:
        if re.search(rf"\b{lab}\b", up):
            return lab
    return "INVALID"

# 3) Run + score --------------------------------------------------------
rows = []
for text, gold in samples:
    raw = predict(text)
    rows.append({"text": text, "gold": gold, "raw": raw, "pred": parse(raw)})

golds = [r["gold"] for r in rows]
preds = [r["pred"] for r in rows]
print("macro-F1:", f1_score(golds, preds, labels=LABELS, average="macro", zero_division=0))
print("invalid outputs:", preds.count("INVALID"))
for r in rows[:5]:
    print(r)

with open("pilot_zeroshot.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
