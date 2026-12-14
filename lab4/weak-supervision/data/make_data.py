"""Generate shoe reviews for lab 2. Run from the lab folder: python data/make_data.py.

All reviews are synthetic. llm_labels.csv is a SIMULATED LLM annotator with a known
systematic weakness; no real model was called.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(7)

PHRASES = {
    "маломерит": [
        "маломерят", "маломерит на размер", "жмут в пальцах", "жмут в подъёме", "тесные", "тесноваты в носке",
        "пальцы упираются в носок", "еле налезли", "берите на размер больше", "надо было брать на размер больше",
        "давят по бокам", "малы, хотя брала свой размер", "сидят впритык, толстый носок не надеть",
        "натёрли мизинцы, явно меньше обычного", "по стельке короче, чем заявлено",
    ],
    "большемерит": [
        "большемерят", "велики", "великоваты", "нога болтается", "пятка вылетает при ходьбе", "слетают с ноги",
        "берите на размер меньше", "взяла на размер меньше и не пожалела", "впереди остаётся место на палец",
        "огромные, как лыжи", "пришлось подкладывать стельку", "по стельке длиннее, чем в таблице",
        "в своём размере как ласты",
    ],
    "нет": [
        "отличные кроссовки", "размер подошёл идеально", "сели как влитые", "удобные, ношу каждый день",
        "быстрая доставка", "цвет как на фото", "великолепные", "качество хорошее", "подошва скользкая",
        "сильный запах резины", "через месяц порвались", "размер подошёл, но тяжёлые", "ребёнок вырос, теперь малы",
        "шнурки короткие", "на фото ярче", "лёгкие и мягкие", "в размер, но жёсткий задник",
    ],
}
# Phrases that appear only in the test set: they check that the model generalises beyond the rules.
UNSEEN = {
    "маломерит": ["узковаты и коротковаты", "в носке тесно", "ступня еле помещается"],
    "большемерит": ["болтаются на ноге", "великоват размерчик", "между пяткой и задником щель"],
    "нет": ["носятся хорошо", "по размеру всё отлично", "мягкие, но быстро пачкаются"],
}
OPENINGS = ["", "Брала свой 38-й,", "Взял как обычно 42,", "Заказала по таблице,", "Покупала дочке,", "Второй раз беру,"]
CLOSINGS = ["", "Рекомендую.", "Буду возвращать.", "Спасибо продавцу!", "В целом довольна.", "Пришлось менять."]
EXTRAS = ["", "доставили быстро", "цвет приятный", "упаковка мятая", "подошва мягкая"]


def review(label, unseen=0.0):
    pool = UNSEEN if rng.random() < unseen else PHRASES
    body = [str(rng.choice(pool[label]))]
    if rng.random() < 0.5 and (extra := str(rng.choice(EXTRAS))):
        body.append(extra)
    sentence = ", ".join(body)
    opening = str(rng.choice(OPENINGS))
    sentence = f"{opening} {sentence}." if opening else sentence[0].upper() + sentence[1:] + "."
    closing = str(rng.choice(CLOSINGS))
    text = f"{sentence} {closing}".strip()
    if rng.random() < 0.15:  # people often type in lower case without punctuation
        text = text.lower().replace(",", "").replace(".", "").replace("!", "")
    return text


def sample(n, unseen=0.0):
    labels = rng.choice(["маломерит", "большемерит", "нет"], size=n, p=[0.18, 0.07, 0.75])
    return pd.DataFrame({"text": [review(l, unseen) for l in labels], "label": labels})


train, dev, test = sample(8000), sample(150), sample(600, unseen=0.3)
for name, frame in [("train", train), ("dev", dev), ("test", test)]:
    frame.insert(0, "review_id", [f"{name[:2]}{i:05d}" for i in range(1, len(frame) + 1)])
train.drop(columns="label").to_csv(OUT / "unlabeled.csv", index=False)
dev.to_csv(OUT / "dev.csv", index=False)
test.to_csv(OUT / "test.csv", index=False)
# Kept only for the teacher: lets the reference check how good weak labels are on the unlabeled part.
train[["review_id", "label"]].to_csv(OUT / ".unlabeled_truth.csv", index=False)

# Simulated LLM: right in most cases, but often reads "take one size smaller" advice as no complaint.
both = pd.concat([train, test], ignore_index=True)
advice_smaller = both["text"].str.contains("размер меньше", case=False)
llm = both["label"].copy()
flip = (both["label"] == "большемерит") & advice_smaller & (rng.random(len(both)) < 0.9)
llm[flip] = "нет"
noise = rng.random(len(both)) < 0.03
llm[noise] = rng.choice(["маломерит", "большемерит", "нет"], size=noise.sum())
broken = rng.random(len(both)) < 0.01
llm = llm.astype(object)
llm[broken] = None  # answer did not match the JSON schema
pd.DataFrame({"review_id": both["review_id"], "llm_label": llm, "source": "simulated_llm"}).to_csv(OUT / "llm_labels.csv", index=False)
print(train.label.value_counts().to_dict(), dev.label.value_counts().to_dict(), test.label.value_counts().to_dict())
