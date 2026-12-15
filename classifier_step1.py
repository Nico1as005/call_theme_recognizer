import csv, json, re, shutil, time, urllib.request
from collections import Counter
from pathlib import Path

INPUT_DIR = "calls"
STEP2_DIR = "step2_input"
BASE_URL = "http://localhost:11434/v1"
MODEL_1 = "qwen3:4b-instruct-2507-q4_K_M"
MAX_TOKENS_1 = 600
MAX_CHARS_1 = 10000
USE_KEYWORDS = True
OUT_PREFIX = "results_split_2model_reg_marker_mod_step1"

KEYWORDS = {
    "4 событие": r"мероприят|концерт|\bматч|соревнован|фестивал|присяг|выпускн|аквапарк|экскурси|турнир|спектакл|выставк",
    "6 ночёвка": r"переночев|на ночь|ночевк|ночёвк|проездом|по пути|транзит",
    "8 родные":  r"родител|родственник|родные|\bмам[аеуы]\b|\bпап[аеуы]\b|сестр|братом|бабушк|дедушк|в гости|гости приех",
    "9 лечение": r"лечени|обследовани|операци|к врачу|больниц|клиник|поликлиник",
}
KEYWORDS_RE = re.compile("|".join(KEYWORDS.values()))
SKIP_LINE = re.compile(r"цель (заезда|поездки|приезда)|отдых.{0,15}работа", re.I)

EXTRACT_PROMPT = """Ты читаешь расшифровку телефонного звонка по заявке на аренду жилья.
Нужно понять, назвал ли ГОСТЬ причину, по которой он едет (зачем ему жильё).

Причина поездки - это, например: отпуск, командировка, лечение, свадьба у родственников, переезд, концерт, встреча с друзьями, ремонт дома, сдача экзамена, остановка на ночь по пути.

Причиной НЕ являются (причина при этом НЕ названа):
- разговор об оплате, предоплате, брони, работе сервиса, ошибках на сайте, о том, зачем звонит оператор;
- вопросы об объекте: адрес, цена, удобства, время заезда и выезда, метро, парковка, количество гостей, даты;
- просто название города или адреса, поездка с семьёй или с детьми;
- вопросы о том, как разместить или сдавать СВОЙ объект (человек выступает хозяином, а не гостем);
- всё, что говорит оператор: он сам называет город, даты и объект из заявки.

Не домысливай. Если гость прямо не сказал, зачем едет, причина не названа.

Ответ - только JSON, поля в этом порядке:
{"quote": "дословная цитата ГОСТЯ о причине поездки или пустая строка", "purpose": "причина поездки одной короткой фразой или пустая строка", "purpose_stated": true или false}"""


def keyword_hit(text):
    clean = "\n".join(l for l in text.splitlines() if not SKIP_LINE.search(l)).lower()
    m = KEYWORDS_RE.search(clean)
    return m.group(0) if m else ""


def ask(system, user, max_tokens, temperature=0):
    body = {"model": MODEL_1, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    req = urllib.request.Request(BASE_URL + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        text = json.load(r)["choices"][0]["message"].get("content") or ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def ask_json(system, user):
    err = ""
    for temp in (0, 0.3, 0.6):
        answer = ""
        try:
            answer = ask(system, user, MAX_TOKENS_1, temp)
            return json.loads(re.search(r"\{.*\}", answer, re.S).group(0)), ""
        except Exception as e:
            q = re.search(r'"quote"\s*:\s*"(.*?)"\s*,\s*"purpose"', answer, re.S)
            p = re.search(r'"purpose"\s*:\s*"(.*?)"\s*,\s*"purpose_stated"', answer, re.S)
            s = re.search(r'"purpose_stated"\s*:\s*(true|false)', answer, re.I)
            if q and p and s:
                return {"quote": q.group(1), "purpose": p.group(1), "purpose_stated": s.group(1).lower() == "true"}, ""
            err = f"{type(e).__name__}: {e} | ответ модели: {answer[:300]!r}"
    return None, err


def quote_in_text(quote, text):
    words = re.findall(r"\w+", quote.lower())
    if not words:
        return False
    pool = set(re.findall(r"\w+", text.lower()))
    return sum(w in pool for w in words) / len(words) >= 0.6


def cut(text, max_chars):
    if len(text) <= max_chars:
        return text
    return text[:max_chars * 6 // 10] + "\n[...]\n" + text[-max_chars * 4 // 10:]


def step1(text):
    d, err = ask_json(EXTRACT_PROMPT, "Расшифровка:\n\n" + cut(text, MAX_CHARS_1))
    base = {"purpose": "", "quote": ""}
    if d is None:
        return {**base, "ok": True, "found": True, "error": err,
                "note": "шаг 1 не дал разбираемого ответа, звонок отправлен на шаг 2"}
    quote, purpose = str(d.get("quote", "")).strip(), str(d.get("purpose", "")).strip()
    stated = d.get("purpose_stated") in (True, "true", "True")
    if not (stated and purpose):
        return {**base, "ok": True, "found": False, "note": "причина поездки гостем не названа"}
    base.update(purpose=purpose, quote=quote)
    if not quote_in_text(quote, text):
        return {**base, "ok": True, "found": False, "note": "цитата не найдена в тексте звонка"}
    return {**base, "ok": True, "found": True, "note": ""}


def load(path):
    recs = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["file"]] = r
    return recs


def main():
    files = sorted(Path(INPUT_DIR).rglob("*.txt"))
    print(f"Найдено файлов: {len(files)}")
    path = Path(OUT_PREFIX + "_step1.jsonl")
    done = load(path)
    todo = [f for f in files if not done.get(f.name, {}).get("ok")]
    print(f"К обработке: {len(todo)}")

    t0 = time.time()
    try:
        with path.open("a", encoding="utf-8") as out:
            for i, f in enumerate(todo, 1):
                rec = step1(f.read_text(encoding="utf-8", errors="replace"))
                rec["file"] = f.name
                done[f.name] = rec
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                left = (time.time() - t0) / i * (len(todo) - i)
                print(f"[{i}/{len(todo)}] {f.name}: {'причина найдена' if rec['found'] else '-'}  (осталось ~{left / 60:.0f} мин)")
                if rec.get("error"):
                    print("    ОШИБКА ОТВЕТА:", rec["error"])
    except KeyboardInterrupt:
        print("\nПрервано. Прогресс сохранён, при следующем запуске скрипт продолжит с этого места.")
        return

    kw = {}
    for f in files:
        r = done[f.name]
        if USE_KEYWORDS and not r["found"]:
            hit = keyword_hit(f.read_text(encoding="utf-8", errors="replace"))
            if hit:
                kw[f.name] = hit
    step2 = Path(STEP2_DIR)
    step2.mkdir(exist_ok=True)
    copied = 0
    for f in files:
        if done[f.name]["found"] or f.name in kw:
            shutil.copy2(f, step2 / f.name)
            copied += 1
        elif (step2 / f.name).exists():
            (step2 / f.name).unlink()

    with open(OUT_PREFIX + "_step1.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, ["file", "category_id", "category", "reason", "evidence", "purpose"])
        w.writeheader()
        for f in files:
            r = done[f.name]
            sel = r["found"] or f.name in kw
            w.writerow({"file": f.name, "category_id": 12 if sel else 13,
                        "category": "отобран для шага 2 (категория там)" if sel else "Неопределено",
                        "reason": f"отобран по слову: {kw[f.name]}" if f.name in kw else r["note"],
                        "evidence": r["quote"], "purpose": r["purpose"]})

    n_err = sum(bool(done[f.name].get("error")) for f in files)
    found = sum(done[f.name]["found"] for f in files)
    print(f"\nМодель нашла причину в {found} из {len(files)} звонков, по словам-маркерам добавлено ещё {len(kw)}")
    print(f"Скопировано в папку {STEP2_DIR} для шага 2: {copied}")
    if kw:
        print("Слова, по которым добавлены звонки:", dict(Counter(kw.values()).most_common(8)))
    if n_err:
        print(f"Звонков без разбираемого ответа шага 1: {n_err}")
    print(f"Таблица: {OUT_PREFIX}_step1.csv")


main()