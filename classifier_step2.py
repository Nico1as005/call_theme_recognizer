import csv, json, re, time, urllib.request
from collections import Counter
from pathlib import Path

INPUT_DIR_2 = "step2_input"
STEP1_JSONL = "results_split_2model_reg_marker_mod_step1.jsonl"
BASE_URL = "http://localhost:11434/v1"
MODEL_2 = "qwen3.5:4b"
THINK_BUDGET_2 = 1500
NUM_CTX_2 = 8192
MAX_CHARS_2 = 6000
STRIP_TIMESTAMPS_2 = True
TEMPERATURE_2 = 0.6
RETRY_FAILED_2 = False
OUT_PREFIX = "results_split_2model_reg_marker_mod"
REGEX_6 = re.compile(r"переночев|на ночь|ночевк|ночёвк|проездом|по пути|транзит")

CATEGORIES = {
    1: ("Отдохнуть недалеко от дома", "Сменить обстановку на выходные, выбраться за город на пару дней"),
    2: ("Провести основной отпуск года", "Провести отпуск у моря, поехать на юг с семьёй"),
    3: ("Посмотреть город или проехать туристический маршрут", "Провести выходные в Казани, посетить несколько городов за одну поездку"),
    4: ("Приехать ради конкретного занятия или события", "Покататься на лыжах, попасть на концерт или соревнования, совершить паломничество"),
    5: ("Приехать по работе", "Командировка, регулярные рабочие поездки, смена или проект"),
    6: ("Переночевать по пути", "Остановиться на ночь по дороге к месту назначения или перед ранним отправлением"),
    7: ("Временно обустроиться", "Переждать ремонт, пожить после переезда или по приезде на заработки, пока ищешь постоянное жильё"),
    8: ("Навестить близких или приехать на семейное событие", "Пожить рядом с родными, приехать на свадьбу или юбилей"),
    9: ("Приехать на лечение или сопровождать близкого", "Пожить рядом с клиникой на время обследования, лечения или восстановления"),
    10: ("Решить личное дело в другом городе", "Оформить документы, сдать экзамен, забрать доставленный автомобиль"),
    11: ("Снять жильё, чтобы собраться компанией", "Снять дом для встречи друзей или празднования дня рождения"),
    12: ("Другое", "причина понятна, но не подходит ни под одну категорию 1-11"),
    13: ("Неопределено", "причина поездки не названа"),
}

HEAD = ("Ты анализируешь расшифровку телефонного звонка по заявке на аренду жилья. В разговоре двое: оператор сервиса "
        "(он представляется, называет сервис, говорит про заявку) и гость.\n\n"
        "Определи, зачем гость едет (причина поездки), и выбери ОДНУ категорию:\n\n")

GENERAL = ("Причину должен назвать сам гость своими словами. Не выводи причину из города, курорта, дат, числа гостей, "
           "близости больницы или другого места. Не являются причиной поездки: слова оператора; разговор об оплате, "
           "предоплате, брони, работе сервиса; вопросы об объекте (адрес, цена, удобства, время заезда, метро, парковка, "
           "даты); название города; просто желание снять жильё; вопросы о том, как разместить или сдавать СВОЙ объект; "
           "случайные упоминания (опаздываю в театр, утром уезжаю в другой город).")

ANKETA = (" Если оператор зачитывает анкету («цель заезда: отдых, работа, лечение...»), а гость отвечает одним словом "
          "«отдых», это не причина поездки: ставь 13.")

MORE = " Слова «переночевать», «на ночь», «проездом», «по пути» уже являются причиной (6)."

RULES = """- 1: только отдых или смена обстановки недалеко от дома. Поездка в другой город сама по себе - не 1.
- 4: гость называет мероприятие или занятие, ради которого едет (концерт, матч, арена, присяга, соревнования), пусть одним словом. Праздник или вечеринка, которую гость устраивает сам (день рождения, детский праздник, шашлыки с друзьями), - не 4, а 11. Поход в конкретное место (аквапарк, стадион, баня) - тоже 4, а не 3.
- 5: только поездка по работе самого гостя (командировка, проект, смена). Упоминание, что человек работает или занят на работе, и работа сервиса - не 5.
- 6: гость останавливается, чтобы отдохнуть или переночевать, либо находится в городе проездом или по пути в другое место, даже если не говорит, куда едет. Бронь на одни сутки сама по себе - не 6.
- 7: переезд, ремонт в своём жилье, приезд на заработки, поиск постоянного жилья. Сам факт поездки или нахождения в пути, смена номера или объекта, близость к метро - не 7.
- 8: у гостя в этом городе родные, близкие или гости, рядом с которыми он хочет жить, либо семейное событие, на котором он хочет присутствовать. Упоминание дня рождения по другому поводу (бонусы, оформление) - не 8. Хозяин объекта не родственник, если это прямо не сказано. Поездка всей семьёй - не 8.
- 9: гость прямо говорит о лечении, обследовании или враче (его или близкого). Жильё рядом с больницей, онкоцентром или госпиталем без слов о лечении, а также жена-инвалид с коляской - не 9.
- 10: только конкретное личное дело гостя в другом городе (документы, экзамен, забрать автомобиль). Обсуждение поездки с мужем, женой или знакомыми, ожидание ответа владельца, вопросы по сервису - не 10.
- 11: компания, друзья, коллеги, группа, а также праздник или вечеринка, которую гость устраивает сам. Семья - не компания.
- 12: причина понятна, но не подходит ни под одну из 1-11 (например, учёба или обучение). Если гость причину не назвал, это 13, а не 12.
- 13: гость причину не назвал или назвал не про поездку. Если же гость назвал причину, пусть кратко или косвенно, выбери подходящую категорию."""

CLASSIFY_PROMPT = (HEAD
    + "\n".join(f"{k}. {n} - {e}" for k, (n, e) in CATEGORIES.items())
    + "\n\n" + GENERAL + ANKETA + MORE
    + "\n\nУточнения по категориям:\n" + RULES
    + "\n\nРассуждай кратко: не больше нескольких предложений, затем сразу давай ответ.\n\n"
    + 'Ответ - только JSON:\n{"reason": "одно предложение: почему такая категория", '
      '"category": "точное название категории", "category_id": число}')

FORCE_TEXT = "Времени на размышления больше нет. Нужно дать ответ по тому, что уже понятно."
NAME_TO_ID = {n.lower(): k for k, (n, _) in CATEGORIES.items()}
MODE_SELF, MODE_FORCED = "сам закончил размышления", "ответ после обрезки размышлений"


def post(path, body):
    url = re.sub(r"/v1/?$", "", BASE_URL.rstrip("/")) + path
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def tidy(text):
    if not STRIP_TIMESTAMPS_2:
        return text
    text = re.sub(r"\s*\[[\d.]+-[\d.]+\]", "", text)
    return "\n".join(ln for ln in text.splitlines() if re.search(r"\w", ln.split(":", 1)[-1])) or text


def cut(text, max_chars):
    if len(text) <= max_chars:
        return text
    return text[:max_chars * 6 // 10] + "\n[...]\n" + text[-max_chars * 4 // 10:]


def parse(answer):
    try:
        d = json.loads(re.search(r"\{.*\}", answer, re.S).group(0))
        cid = NAME_TO_ID.get(str(d.get("category", "")).strip().lower().rstrip(".")) or int(d.get("category_id"))
        return (cid, str(d.get("reason", "")).strip()) if cid in CATEGORIES else (None, "")
    except Exception:
        return None, ""


def classify_model(text):
    user = "Расшифровка:\n\n" + cut(tidy(text), MAX_CHARS_2)
    msgs = [{"role": "system", "content": CLASSIFY_PROMPT}, {"role": "user", "content": user}]
    thinking = answer = ""
    try:
        d = post("/api/chat", {"model": MODEL_2, "stream": False, "think": True, "messages": msgs,
                               "options": {"temperature": TEMPERATURE_2, "num_predict": THINK_BUDGET_2 + 300,
                                           "num_ctx": NUM_CTX_2}})
        msg = d.get("message") or {}
        thinking, answer = msg.get("thinking") or "", msg.get("content") or ""
        cid, reason = parse(answer)
        if cid:
            return {"ok": True, "category_id": cid, "reason": reason, "mode": MODE_SELF, "thinking_chars": len(thinking)}
        thinking = thinking[:THINK_BUDGET_2 * 3]
        thinking = thinking[:max(thinking.rfind(". "), thinking.rfind("\n"))] or thinking
        raw = (f"<|im_start|>system\n{CLASSIFY_PROMPT}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
               f"<|im_start|>assistant\n<think>\n{thinking}\n\n{FORCE_TEXT}\n</think>\n\n")
        d = post("/api/generate", {"model": MODEL_2, "stream": False, "raw": True, "prompt": raw,
                                   "options": {"temperature": 0, "num_predict": 300, "num_ctx": NUM_CTX_2}})
        answer = d.get("response") or ""
        cid, reason = parse(answer)
        if cid:
            return {"ok": True, "category_id": cid, "reason": reason, "mode": MODE_FORCED, "thinking_chars": len(thinking)}
        err = f"категория не распознана | ответ: {answer[:200]!r}"
    except Exception as e:
        err = f"{type(e).__name__}: {e} | ответ: {answer[:200]!r}"
    return {"ok": False, "category_id": 13, "error": err, "mode": "", "thinking_chars": len(thinking),
            "reason": "ошибка: нет разбираемого ответа"}


def classify(text):
    rec = classify_model(text)
    rec["regex"] = ""
    if rec["category_id"] == 13 and (m := REGEX_6.search(text.lower())):
        rec["category_id"] = 6
        rec["regex"] = m.group(0)
        rec["reason"] = f"по регулярке: найдено слово «{m.group(0)}» (модель ответила 13)"
    return rec


def load(path):
    recs = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["file"]] = r
    return recs


def main():
    files = sorted(Path(INPUT_DIR_2).rglob("*.txt"))
    print(f"Найдено файлов в {INPUT_DIR_2}: {len(files)}")
    path = Path(OUT_PREFIX + "_step2.jsonl")
    done = load(path)
    todo = [f for f in files if f.name not in done or (RETRY_FAILED_2 and not done[f.name].get("ok"))]
    print(f"К обработке: {len(todo)}")

    t0 = time.time()
    try:
        with path.open("a", encoding="utf-8") as out:
            for i, f in enumerate(todo, 1):
                t1 = time.time()
                rec = classify(f.read_text(encoding="utf-8", errors="replace"))
                rec["file"] = f.name
                done[f.name] = rec
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                left = (time.time() - t0) / i * (len(todo) - i)
                mark = "" if rec["ok"] else "  <-- НЕТ ОТВЕТА МОДЕЛИ (записано как 13)"
                rx = f"  [регулярка: {rec['regex']}]" if rec.get("regex") else ""
                print(f"[{i}/{len(todo)}] {f.name}: {rec['category_id']} {CATEGORIES[rec['category_id']][0]}"
                      f"  [{(time.time() - t1) / 60:.1f} мин, осталось ~{left / 60:.0f} мин, {rec['mode'] or '-'}]{mark}{rx}")
                if rec.get("error"):
                    print("    ОШИБКА:", rec["error"])
    except KeyboardInterrupt:
        print("\nПрервано. Прогресс сохранён, при следующем запуске скрипт продолжит с этого места.")
        return

    mine = [f.name for f in files]
    with open(OUT_PREFIX + "_step2.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, ["file", "category_id", "category", "reason", "mode", "regex"])
        w.writeheader()
        for n in mine:
            r = done[n]
            w.writerow({"file": n, "category_id": r["category_id"], "category": CATEGORIES[r["category_id"]][0],
                        "reason": r["reason"], "mode": r.get("mode", ""), "regex": r.get("regex", "")})
    modes = Counter(done[n]["mode"] if done[n]["ok"] else "нет ответа" for n in mine)
    print(f"\nТаблица шага 2: {OUT_PREFIX}_step2.csv")
    print("Размышления закончились сами: %d, ответ после обрезки размышлений: %d, без ответа модели: %d"
          % (modes[MODE_SELF], modes[MODE_FORCED], modes["нет ответа"]))
    print("Категория 6 назначена регулярным выражением: %d" % sum(1 for n in mine if done[n].get("regex")))
    errors = modes["нет ответа"]

    s1 = load(Path(STEP1_JSONL))
    if not s1:
        print(f"Файл {STEP1_JSONL} не найден, итоговая таблица по всем звонкам не создана.")
        return
    rows, missing = [], 0
    for n, r1 in sorted(s1.items()):
        if r1["found"]:
            r2 = done.get(n)
            if r2:
                cid, reason = r2["category_id"], r2["reason"]
            else:
                cid, reason, missing = 13, "звонок отобран шагом 1, но не обработан на шаге 2", missing + 1
        else:
            cid, reason = 13, r1["note"]
        rows.append({"file": n, "category_id": cid, "category": CATEGORIES[cid][0], "reason": reason,
                     "evidence": r1["quote"], "purpose": r1["purpose"]})
    with open(OUT_PREFIX + ".csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, ["file", "category_id", "category", "reason", "evidence", "purpose"])
        w.writeheader()
        w.writerows(rows)
    print(f"Итоговая таблица: {OUT_PREFIX}.csv ({len(rows)} звонков)")
    if missing:
        print(f"Не обработано на шаге 2: {missing}")
        print("Распределение по категориям:")
    for k, v in Counter(r["category"] for r in rows).most_common():
        print(f"{v:5d}  {k}")


if __name__ == "__main__":
    main()