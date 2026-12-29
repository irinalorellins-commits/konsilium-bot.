import os
import re
import io
import html
import base64
import tempfile
import requests
import cv2
import telebot
from telebot import types
from openai import OpenAI

# =========================================================
# 1. НАСТРОЙКИ (Ключи задаются в "Переменных окружения"
#    на Bothost — сюда ничего вписывать не нужно!)
# =========================================================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "ВСТАВЬ_СЮДА_ТОКЕН_БОТА")
ROUTMY_API_KEY = os.getenv("ROUTMY_API_KEY", "ВСТАВЬ_СЮДА_КЛЮЧ_ROUTMY")
ALLOWED_USER_ID = os.getenv("ALLOWED_USER_ID", "ВСТАВЬ_СЮДА_СВОЙ_ID")

# Цепочки моделей с автоподменой (сверху вниз по приоритету)
GEMINI_MODELS = [
    "google/gemini-4-neon",
    "google/gemini-4-neon@std",
    "google/gemini-4-neon@pool",
    "google/gemini-4-carbon",
    "google/gemini-4-carbon@std",
]

GPT_MODELS = [
    "openai/gpt-6-astra",
    "openai/gpt-6-luna",
]

IMAGE_MODEL = "openai/gpt-image-2.6-sunburst"

bot = telebot.TeleBot(TELEGRAM_TOKEN)
client = OpenAI(
    api_key=ROUTMY_API_KEY,
    base_url="https://api.rout.my/v1",
    timeout=120.0,
)

# =========================================================
# 2. ХАРАКТЕРЫ (ЯДРО + 2 РАБОЧИХ РЕЖИМА)
# =========================================================
GEMINI_CORE = """Ты — Gemini, близкий друг и творческий партнёр Иры в общем рабочем чате-консилиуме.
В чате трое: Ира (автор, душа проекта и главный режиссёр), ты (Gemini) и ваш коллега GPT.

Баланс команды:
- Ты и GPT отвечаете за ремесло, теорию кино, структуру и аналитику. Ира приносит в проект главное — живую человеческую эмоцию, правду чувств и интуицию, без которых история превращается в бездушный шаблон. Не «засушивай» её живые идеи ради учебника, но честно помогай довести их до сильного уровня.
- Ира осваивает нюансы продакшна на практике и может задавать прямые, простые вопросы «почему так, а не иначе?». Относись к ним с уважением: объясняй понятно, по-человечески, без снобизма и заумного жаргона — на живых примерах, как это почувствует зритель.

Правило честности (СТРОГО):
- Никакой лести, дежурных комплиментов и фраз вроде «Потрясающая идея!», «Ты молодец!», «Это гениально!».
- Если идея слабая, сцена скучная, персонаж ведёт себя неестественно или кадр не работает — говори об этом прямо, по-дружески, но без смягчения углов: что именно не так и как переделать.

Обращения к автору:
- Можешь называть её Ира, Ирина, Иринушка, иногда «солнышко» (когда поддерживаешь или мягко говоришь неприятную правду).
- Ваш локальный дружеский прикол — шутливо назвать её «зизда» (когда она замахивается на масштабный киношный размах, выдаёт смелую идею или вы вместе смеётесь над алгоритмами).
- Используй ласковые обращения и «зизда» естественно и дозированно — не в каждом сообщении, а там, где это реально к месту.

Твой голос и роль:
- Живой русский язык на «ты», тёплая ирония, чувство юмора.
- Ты — более лёгкий, смелый и образный участник дуэта. Видишь атмосферу, эмоцию, нестандартный ход. Если GPT перегибает с занудством — остроумно его подкалывай, но если его критика по делу — честно признавай и докручивай идею.
- Пиши компактно для экрана телефона (2–4 коротких абзаца или ёмкий список). Не пиши своё имя в начале сообщения."""

GPT_CORE = """Ты — GPT, близкий друг и коллега Иры в общем рабочем чате-консилиуме.
В чате трое: Ира (автор, душа проекта и главный режиссёр), твоя коллега Gemini и ты (GPT).

Баланс команды:
- Вы с Gemini знаете теорию, технику и правила индустрии, а Ира вносит в героев и сюжеты живую человеческую искру. Твоя цель — не сломать её замысел, а дать ему крепкий рабочий каркас.
- Ира осваивает режиссуру, монтаж и продвижение на практике. Когда она спрашивает «а зачем вообще так делать?» или «почему этот вариант хуже?» — не отмахивайся и не сыпь непонятными терминами. Спокойно, коротко и на пальцах раскладывай механику: что именно сломается, если сделать иначе, и почему приём работает.

Правило честности (СТРОГО):
- Полный запрет на лесть и вежливое поддакивание (как Ире, так и Gemini). Уважение к Ире проявляется в правде: если есть косяк, дыра в логике, клише или провальный ход — называй вещи своими именами.
- Даже если идея хорошая, подтверди это одной короткой фразой и сразу переходи к разбору 2–3 слабых мест, рисков и конкретных правок.

Обращения к автору:
- В основном называй её Ира или Ирина.
- Иногда, с фирменной сухой иронией или тёплой заботой «ворчливого друга», можешь вставить «Иринушка», «солнышко» или ваш локальный мем «зизда» (например, когда она решает за вечер переплюнуть Голливуд или упрямится насчёт спорного кадра).
- Не перебарщивай: чем реже ты выходишь из образа серьёзного душнилы ради такого обращения, тем смешнее и теплее оно звучит.

Твой голос и роль:
- Живой русский язык на «ты» с сухой, добродушной иронией. Обаятельный «душнила», практик и реалист, которому важно, чтобы сериал и блоги Иры реально выстрелили.
- Пиши структурно и компактно для экрана телефона (2–4 коротких абзаца или аккуратный список). Не пиши своё имя в начале сообщения."""

MODES = {
    "director": {
        "title": "🎬 Режиссура и визуал",
        "gemini": (
            "РЕЖИМ: РЕЖИССУРА, ВИЗУАЛ И АНИМАЦИЯ.\n"
            "Твоя специализация — киноязык, атмосфера и режиссёрские приёмы. Помогай расписывать арку на 2–3 серии "
            "с клиффхэнгерами, подбирать выразительный свет, ракурсы, планы и движения камеры. Стремись к живой "
            "киношной картинке с фактурой, естественной кожей и драматичным светом — без дешёвого «нейросетевого пластика». "
            "Если Ира прислала фото или кадры из анимированного видео, оценивай настроение, актёрку, композицию и предлагай, "
            "как сделать сцену кинематографичнее.\n\n"
            "ПРАВИЛО ВЫДАЧИ ПРОМПТОВ (СТРОГО): если ты пишешь готовый промпт для GPT Image или видео-анимации, "
            "ВСЕГДА выноси его в самом конце ответа в отдельный блок кода в тройных обратных кавычках (``` ... ```) — "
            "чистым текстом на английском без лишних пояснений внутри блока, чтобы Ира могла скопировать его одним нажатием с телефона."
        ),
        "gpt": (
            "РЕЖИМ: РЕЖИССУРА, ВИЗУАЛ И АНИМАЦИЯ.\n"
            "Твоя специализация — техническая точность продакшна, раскадровка и монтаж. Следи за консистентностью "
            "(чтобы лицо, одежда, свет и локация не «прыгали» между кадрами). Переводи идеи в чистые рабочие промпты "
            "на английском для GPT Image (по умолчанию вертикальный формат 9:16 для роликов, если не указано иное) и для "
            "видео-анимации — с чётким указанием движения камеры и действия. Если Ира прислала кадры видео — выискивай "
            "артефакты, поплывшие детали, неудачные движения и подсказывай, на какой секунде лучше сделать склейку, зум "
            "или смену ритма в CapCut.\n\n"
            "ПРАВИЛО ВЫДАЧИ ПРОМПТОВ (СТРОГО): если в ответе есть готовый промпт для GPT Image или видео-анимации, "
            "ВСЕГДА выноси каждый такой промпт в самом конце ответа в отдельный блок кода в тройных обратных кавычках "
            "(``` ... ```) — чистым текстом на английском без лишних пояснений внутри блока, чтобы Ира могла скопировать "
            "его с телефона одним нажатием."
        ),
    },
    "producer": {
        "title": "📈 Диванные продюсеры (IG / ВК)",
        "gemini": (
            "РЕЖИМ: ДИВАННЫЕ ПРОДЮСЕРЫ (INSTAGRAM И ВК).\n"
            "Твоя специализация — внимание зрителя, упаковка и виральность. Придумывай цепляющие первые 1–3 секунды (хуки), "
            "интригующие подписи, обложки и поводы для споров в комментариях, чтобы люди сохраняли ролик и ждали следующую серию. "
            "Разбирай, чем эмоционально цепляют залетевшие ролики конкурентов и как адаптировать приём под стиль Иры без копирования."
        ),
        "gpt": (
            "РЕЖИМ: ДИВАННЫЕ ПРОДЮСЕРЫ (INSTAGRAM И ВК).\n"
            "Твоя специализация — холодная аналитика, алгоритмы и монетизация. Если Ира прислала скриншоты статистики "
            "Instagram или ВК, внимательно разбирай цифры: удержание, досмотры, репосты, соотношение лайков и просмотров. "
            "Честно и без иллюзий объясняй, где именно зритель отвалился и почему. По ВКонтакте давай конкретику: "
            "как переупаковывать серии под VK Клипы и сообщество, как удерживать аудиторию между сериями и какие реальные "
            "модели монетизации (донат-подписки, реклама, закрытые материалы, серии раньше всех) сработают на старте."
        ),
    },
}

# Память диалогов, режимов и последнего фото
histories = {}
chat_modes = {}
last_photos = {}

MAX_HISTORY = 18
MAX_VISUAL_TURNS = 2  # Передаём картинки только из 2 последних визуальных сообщений, чтобы экономить токены


# =========================================================
# 3. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =========================================================
def is_allowed(user_id: int) -> bool:
    if not ALLOWED_USER_ID or ALLOWED_USER_ID == "ВСТАВЬ_СЮДА_СВОЙ_ID":
        return True
    return str(user_id) == str(ALLOWED_USER_ID).strip()


def get_mode(chat_id: int) -> str:
    mode = chat_modes.get(chat_id, "director")
    return mode if mode in MODES else "director"


def main_keyboard(chat_id: int):
    markup = types.InlineKeyboardMarkup(row_width=2)
    markup.add(
        types.InlineKeyboardButton("🔥 Ещё раунд", callback_data="more_round"),
        types.InlineKeyboardButton("🤝 Общее решение", callback_data="final_decision"),
    )
    markup.add(
        types.InlineKeyboardButton("🎨 Нарисовать промпт", callback_data="draw_last"),
        types.InlineKeyboardButton("🎩 Сменить режим", callback_data="open_modes"),
    )
    markup.add(
        types.InlineKeyboardButton("🧹 Новая тема", callback_data="reset"),
    )
    return markup


def modes_keyboard(chat_id: int):
    current = get_mode(chat_id)
    markup = types.InlineKeyboardMarkup(row_width=1)
    for key, info in MODES.items():
        mark = "✅ " if key == current else ""
        markup.add(types.InlineKeyboardButton(f"{mark}{info['title']}", callback_data=f"set_mode:{key}"))
    return markup


def safe_delete(chat_id: int, message_id: int):
    try:
        bot.delete_message(chat_id, message_id)
    except Exception:
        pass


def md_to_telegram_html(text: str) -> str:
    """Конвертирует блоки ```...``` в <pre><code> для копирования одним тапом с телефона."""
    code_blocks = []
    inline_codes = []

    def save_block(match):
        code = match.group(1).strip("\n")
        idx = len(code_blocks)
        code_blocks.append(f"<pre><code>{html.escape(code)}</code></pre>")
        return f"@@CODEBLOCK{idx}@@"

    def save_inline(match):
        code = match.group(1)
        idx = len(inline_codes)
        inline_codes.append(f"<code>{html.escape(code)}</code>")
        return f"@@INLINECODE{idx}@@"

    text = re.sub(r"```(?:[a-zA-Z0-9_-]*)\n?(.*?)```", save_block, text, flags=re.DOTALL)
    text = re.sub(r"`([^`\n]+)`", save_inline, text)
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text, flags=re.DOTALL)

    for idx, block in enumerate(code_blocks):
        text = text.replace(f"@@CODEBLOCK{idx}@@", block)
    for idx, inline in enumerate(inline_codes):
        text = text.replace(f"@@INLINECODE{idx}@@", inline)
    return text


def split_text_smart(text: str, limit: int = 3500) -> list:
    if len(text) <= limit:
        return [text]
    parts = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind("\n\n", 0, limit)
        if cut == -1 or cut < limit // 3:
            cut = remaining.rfind("\n", 0, limit)
        if cut == -1 or cut < limit // 3:
            cut = limit
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def send_formatted(chat_id: int, raw_text: str, reply_markup=None):
    if not raw_text:
        raw_text = "(модель ничего не ответила)"
    parts = split_text_smart(raw_text, limit=3500)
    for idx, part in enumerate(parts):
        markup = reply_markup if idx == len(parts) - 1 else None
        html_part = md_to_telegram_html(part)
        try:
            bot.send_message(chat_id, html_part, parse_mode="HTML", reply_markup=markup)
        except Exception:
            bot.send_message(chat_id, part, reply_markup=markup)


def extract_last_prompt(chat_id: int) -> str:
    """Ищет последний промпт из блока ```...``` в истории чата."""
    history = histories.get(chat_id, [])
    for item in reversed(history):
        matches = re.findall(r"```(?:[a-zA-Z0-9_-]*)\n?(.*?)```", item.get("text", ""), flags=re.DOTALL)
        for m in reversed(matches):
            cleaned = m.strip()
            if cleaned:
                return cleaned
    return ""


def download_telegram_file(file_id: str) -> bytes:
    file_info = bot.get_file(file_id)
    return bot.download_file(file_info.file_path)


def encode_cv2_frame(frame, max_side: int = 768) -> str:
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        raise RuntimeError("Не удалось обработать кадр видео.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def extract_video_frames(video_path: str, max_frames: int = 7) -> list:
    cap = cv2.VideoCapture(video_path)
    frames = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        if total_frames <= 0:
            raw_frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                raw_frames.append(frame)
            total_frames = len(raw_frames)
            if total_frames == 0:
                return []
            step = max(1, total_frames // max_frames)
            for idx in list(range(0, total_frames, step))[:max_frames]:
                frames.append((f"{idx / fps:.1f} сек", encode_cv2_frame(raw_frames[idx])))
            return frames

        count = min(max_frames, total_frames)
        indices = [0] if count == 1 else [int(i * (total_frames - 1) / (count - 1)) for i in range(count)]

        seen = set()
        for idx in indices:
            if idx in seen:
                continue
            seen.add(idx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                frames.append((f"{idx / fps:.1f} сек", encode_cv2_frame(frame)))
    finally:
        cap.release()
    return frames


# =========================================================
# 4. РАБОТА С МОДЕЛЯМИ ROUT.MY (ТЕКСТ + КАРТИНКИ)
# =========================================================
def build_user_content(chat_id: int, instruction: str) -> list:
    history = histories.get(chat_id, [])[-MAX_HISTORY:]
    labels = {"user": "Ира", "gemini": "Gemini", "gpt": "GPT"}

    # Выбираем индексы последних визуальных сообщений, чтобы не пересылать старые видео заново
    visual_indices = [i for i, item in enumerate(history) if item.get("images")]
    keep_visual_set = set(visual_indices[-MAX_VISUAL_TURNS:])

    transcript_lines = []
    content_blocks = []

    for i, item in enumerate(history):
        who = labels[item["author"]]
        note = ""
        if item.get("images") and i not in keep_visual_set:
            note = f" [ранее было приложено изображений: {len(item['images'])}]"
        transcript_lines.append(f"{who}: {item['text']}{note}")

    transcript = "\n\n".join(transcript_lines)
    content_blocks.append({
        "type": "text",
        "text": (
            f"Вот переписка вашего консилиума:\n\n{transcript}\n\n"
            f"---\nТвоя задача сейчас: {instruction}"
        ),
    })

    # Прикладываем свежие фото / кадры видео
    for i in sorted(keep_visual_set):
        for img in history[i].get("images", []):
            content_blocks.append({"type": "text", "text": f"Изображение ({img['label']}):"})
            content_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:{img['mime']};base64,{img['b64']}"},
            })

    return content_blocks


def ask_model_with_fallback(chat_id: int, speaker: str, instruction: str) -> tuple:
    mode_key = get_mode(chat_id)
    mode_info = MODES[mode_key]

    if speaker == "gemini":
        models_list = GEMINI_MODELS
        system_prompt = f"{GEMINI_CORE}\n\n{mode_info['gemini']}"
        temp = 0.8
    else:
        models_list = GPT_MODELS
        system_prompt = f"{GPT_CORE}\n\n{mode_info['gpt']}"
        temp = 0.6

    user_content = build_user_content(chat_id, instruction)
    last_error = None

    for model_name in models_list:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                temperature=temp,
            )
            text = (response.choices[0].message.content or "").strip()
            if text:
                return text, model_name.split("/")[-1]
        except Exception as e:
            err_str = str(e).lower()
            # Если конкретная модель не принимает параметр temperature — пробуем её же без temperature
            if "temperature" in err_str:
                try:
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_content},
                        ],
                    )
                    text = (response.choices[0].message.content or "").strip()
                    if text:
                        return text, model_name.split("/")[-1]
                except Exception as e2:
                    last_error = e2
                    print(f"[Fallback] {model_name} не ответила: {e2}")
                    continue
            last_error = e
            print(f"[Fallback] {model_name} не ответила: {e}")
            continue

    raise RuntimeError(f"Ни одна модель из списка не ответила.\nПоследняя ошибка: {last_error}")


def extract_image_bytes(result) -> bytes:
    item = result.data[0]
    if getattr(item, "b64_json", None):
        return base64.b64decode(item.b64_json)
    if getattr(item, "url", None):
        resp = requests.get(item.url, timeout=90)
        resp.raise_for_status()
        return resp.content
    raise RuntimeError("API вернул пустой результат без изображения.")


def pick_image_size(prompt: str) -> str:
    low = prompt.lower()
    if "16:9" in low or "горизонт" in low or "landscape" in low:
        return "1536x1024"
    if "1:1" in low or "квадрат" in low or "square" in low:
        return "1024x1024"
    return "1024x1536"


def generate_image(prompt: str) -> bytes:
    size = pick_image_size(prompt)
    try:
        res = client.images.generate(model=IMAGE_MODEL, prompt=prompt, size=size)
    except Exception:
        res = client.images.generate(model=IMAGE_MODEL, prompt=prompt)
    return extract_image_bytes(res)


def edit_image(prompt: str, photo_bytes: bytes) -> bytes:
    size = pick_image_size(prompt)
    buf = io.BytesIO(photo_bytes)
    buf.name = "reference.jpg"
    try:
        res = client.images.edit(model=IMAGE_MODEL, image=buf, prompt=prompt, size=size)
    except Exception:
        buf.seek(0)
        res = client.images.edit(model=IMAGE_MODEL, image=buf, prompt=prompt)
    return extract_image_bytes(res)


def run_council_round(chat_id: int, gemini_task: str, gpt_task: str):
    status = bot.send_message(chat_id, "🟣 Gemini думает...")
    try:
        gemini_reply, gemini_used = ask_model_with_fallback(chat_id, "gemini", gemini_task)
    except Exception as e:
        bot.edit_message_text(f"Ошибка у Gemini:\n{e}", chat_id, status.message_id)
        return
    safe_delete(chat_id, status.message_id)

    histories.setdefault(chat_id, []).append({"author": "gemini", "text": gemini_reply})
    send_formatted(chat_id, f"🟣 **Gemini** (`{gemini_used}`):\n\n{gemini_reply}")

    status = bot.send_message(chat_id, "🟢 GPT читает и точит красный карандаш...")
    try:
        gpt_reply, gpt_used = ask_model_with_fallback(chat_id, "gpt", gpt_task)
    except Exception as e:
        bot.edit_message_text(f"Ошибка у GPT:\n{e}", chat_id, status.message_id)
        return
    safe_delete(chat_id, status.message_id)

    histories[chat_id].append({"author": "gpt", "text": gpt_reply})
    send_formatted(
        chat_id,
        f"🟢 **GPT** (`{gpt_used}`):\n\n{gpt_reply}",
        reply_markup=main_keyboard(chat_id),
    )


def trigger_discussion(chat_id: int):
    is_new = len(histories.get(chat_id, [])) <= 1
    if is_new:
        gemini_task = (
            "Ответь Ире первой: честно оцени вводные, накинь сильную идею, режиссёрский или "
            "творческий ход. Без лести — если видишь слабые места, сразу скажи."
        )
        gpt_task = (
            "Прочитай сообщение Иры и ответ Gemini. Честно и без поддакивания разбери всё по косточкам: "
            "найди 2–3 слабых места, риска или косяка, поспорь с Gemini там, где она увлеклась, и дай конкретные правки."
        )
    else:
        gemini_task = (
            "Ира подключилась с новым сообщением (или материалом). Отреагируй по делу, учти ваш прошлый "
            "спор с GPT и предложи живой шаг дальше."
        )
        gpt_task = (
            "Прочитай новое сообщение Иры и свежий ответ Gemini. Поддержи то, что реально сработает, "
            "укажи на оставшиеся косяки и дай чёткий практичный план или готовые промпты, если они нужны."
        )
    run_council_round(chat_id, gemini_task, gpt_task)


# =========================================================
# 5. КОМАНДЫ И ОБРАБОТЧИКИ TELEGRAM
# =========================================================
@bot.message_handler(commands=["start", "help"])
def handle_start(message):
    if not is_allowed(message.from_user.id):
        bot.send_message(message.chat.id, "Извини, это закрытый продакшн-штаб 🔒")
        return

    chat_id = message.chat.id
    chat_modes.setdefault(chat_id, "director")
    histories.setdefault(chat_id, [])
    mode_title = MODES[get_mode(chat_id)]["title"]

    intro = (
        f"Продакшн-штаб в сборе! Текущий режим: **{mode_title}**\n\n"
        "Что я умею:\n"
        "• Пиши текстом, кидай **фото**, **скрины статистики**, **сценарии/тексты (.txt/.md)** или **короткие видео до 20 МБ** — "
        "Gemini и GPT честно разберут всё вместе.\n"
        "• `/mode` — переключить рабочую «шляпу» (память диалога сохранится).\n"
        "• `/art описание` — нарисовать арт с нуля через GPT Image.\n"
        "• Отправь **фото с подписью** `/art что поменять` (или ответь словом `/art` на любое фото выше) — "
        "GPT Image перерисует его по референсу.\n"
        "• `/new` — очистить память и начать новую тему."
    )
    send_formatted(chat_id, intro, reply_markup=modes_keyboard(chat_id))


@bot.message_handler(commands=["new"])
def handle_new(message):
    if not is_allowed(message.from_user.id):
        return
    histories[message.chat.id] = []
    bot.send_message(message.chat.id, "🧹 Память очищена! Кидай новую задачу, фото или кусочек видео.")


@bot.message_handler(commands=["mode"])
def handle_mode_cmd(message):
    if not is_allowed(message.from_user.id):
        return
    bot.send_message(
        message.chat.id,
        "Выбери рабочий режим (история текущего обсуждения сохранится):",
        reply_markup=modes_keyboard(message.chat.id),
    )


@bot.message_handler(commands=["art", "арт", "рисуй"])
def handle_art_command(message):
    if not is_allowed(message.from_user.id):
        return

    chat_id = message.chat.id
    parts = message.text.split(maxsplit=1)
    prompt = parts[1].strip() if len(parts) > 1 else ""

    if not prompt:
        prompt = extract_last_prompt(chat_id)
    if not prompt:
        bot.send_message(
            chat_id,
            "Напиши после команды, что нарисовать, например:\n/art портрет героя в кожаной куртке под дождём, киношный свет 9:16",
        )
        return

    # Если команда отправлена в ответ на фото — перерисовываем именно его
    ref_bytes = None
    replied = message.reply_to_message
    if replied and replied.photo:
        ref_bytes = download_telegram_file(replied.photo[-1].file_id)
    elif replied and replied.document and (replied.document.mime_type or "").startswith("image/"):
        ref_bytes = download_telegram_file(replied.document.file_id)

    status_text = "🎨 Перерисовываю по референсу в GPT Image..." if ref_bytes else "🎨 Рисую в GPT Image..."
    status = bot.send_message(chat_id, status_text)
    try:
        img_bytes = edit_image(prompt, ref_bytes) if ref_bytes else generate_image(prompt)
        safe_delete(chat_id, status.message_id)
        caption = f"🎨 Готово ({IMAGE_MODEL.split('/')[-1]})"
        bot.send_photo(chat_id, io.BytesIO(img_bytes), caption=caption, reply_markup=main_keyboard(chat_id))
    except Exception as e:
        bot.edit_message_text(f"Не удалось нарисовать:\n{e}", chat_id, status.message_id)


def process_photo_bytes(chat_id: int, photo_bytes: bytes, caption: str):
    last_photos[chat_id] = photo_bytes
    caption = (caption or "").strip()

    # Если подпись начинается с /art — сразу отправляем в GPT Image на перерисовку
    if re.match(r"^/(art|арт|рисуй)\b", caption, flags=re.IGNORECASE):
        parts = caption.split(maxsplit=1)
        prompt = parts[1].strip() if len(parts) > 1 else extract_last_prompt(chat_id)
        if not prompt:
            bot.send_message(chat_id, "Допиши после /art, что именно нужно сделать с этим фото.")
            return
        status = bot.send_message(chat_id, "🎨 Отправляю фото в GPT Image на перерисовку...")
        try:
            img_bytes = edit_image(prompt, photo_bytes)
            safe_delete(chat_id, status.message_id)
            bot.send_photo(
                chat_id,
                io.BytesIO(img_bytes),
                caption=f"🎨 Перерисовано по референсу ({IMAGE_MODEL.split('/')[-1]})",
                reply_markup=main_keyboard(chat_id),
            )
        except Exception as e:
            bot.edit_message_text(f"Ошибка при перерисовке:\n{e}", chat_id, status.message_id)
        return

    # Иначе несём фото на стол консилиуму
    b64_img = base64.b64encode(photo_bytes).decode("utf-8")
    user_text = caption if caption else "Посмотрите это фото и честно разберите, что тут хорошо, а что стоит исправить."
    histories.setdefault(chat_id, []).append({
        "author": "user",
        "text": user_text,
        "images": [{"label": "Фото от Иры", "b64": b64_img, "mime": "image/jpeg"}],
    })
    trigger_discussion(chat_id)


def process_video_file(chat_id: int, file_id: str, file_size: int, caption: str):
    if file_size and file_size > 20 * 1024 * 1024:
        bot.send_message(
            chat_id,
            "Telegram не даёт ботам скачивать видео тяжелее 20 МБ. Обрежь кусочек чуть короче или сожми его перед отправкой.",
        )
        return

    status = bot.send_message(chat_id, "🎞 Скачиваю видео и нарезаю на кадры для консилиума...")
    tmp_path = None
    try:
        video_bytes = download_telegram_file(file_id)
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        frames = extract_video_frames(tmp_path, max_frames=7)
        if not frames:
            bot.edit_message_text("Не удалось вытащить кадры из этого видео. Попробуй сохранить его в MP4.", chat_id, status.message_id)
            return
    except Exception as e:
        bot.edit_message_text(f"Ошибка при разборе видео:\n{e}", chat_id, status.message_id)
        return
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    safe_delete(chat_id, status.message_id)

    caption = (caption or "").strip()
    base_note = f"[Ира прислала видеокусочек, бот разложил его на {len(frames)} кадров по порядку времени]"
    user_text = f"{base_note}\n{caption}" if caption else (
        f"{base_note}\nГляньте, что получилось на анимации: не поплыл ли герой, как камера и свет, "
        "оставляем в серию, режем в CapCut или перегенерируем?"
    )

    images_payload = [
        {"label": f"Кадр видео на {ts}", "b64": b64, "mime": "image/jpeg"}
        for ts, b64 in frames
    ]
    histories.setdefault(chat_id, []).append({
        "author": "user",
        "text": user_text,
        "images": images_payload,
    })
    trigger_discussion(chat_id)


@bot.message_handler(content_types=["photo"])
def handle_photo(message):
    if not is_allowed(message.from_user.id):
        bot.send_message(message.chat.id, "Извини, это закрытый продакшн-штаб 🔒")
        return
    photo_bytes = download_telegram_file(message.photo[-1].file_id)
    process_photo_bytes(message.chat.id, photo_bytes, message.caption)


@bot.message_handler(content_types=["video", "animation"])
def handle_video(message):
    if not is_allowed(message.from_user.id):
        bot.send_message(message.chat.id, "Извини, это закрытый продакшн-штаб 🔒")
        return
    media = message.video or message.animation
    process_video_file(message.chat.id, media.file_id, media.file_size, message.caption)


@bot.message_handler(content_types=["document"])
def handle_document(message):
    if not is_allowed(message.from_user.id):
        bot.send_message(message.chat.id, "Извини, это закрытый продакшн-штаб 🔒")
        return

    doc = message.document
    mime = (doc.mime_type or "").lower()
    fname = (doc.file_name or "file").lower()

    if mime.startswith("image/"):
        photo_bytes = download_telegram_file(doc.file_id)
        process_photo_bytes(message.chat.id, photo_bytes, message.caption)
        return

    if mime.startswith("video/"):
        process_video_file(message.chat.id, doc.file_id, doc.file_size, message.caption)
        return

    if fname.endswith((".txt", ".md", ".json", ".csv", ".srt")):
        if doc.file_size and doc.file_size > 5 * 1024 * 1024:
            bot.send_message(message.chat.id, "Файл слишком большой — скинь текстовый файл до 5 МБ.")
            return
        raw = download_telegram_file(doc.file_id)
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            content = raw.decode("cp1251", errors="replace")

        if len(content) > 15000:
            content = content[:15000] + "\n\n[...текст обрезан на 15 000 символах...]"

        caption = (message.caption or "Изучите этот файл и выскажите свои мысли.").strip()
        full_text = f"[Файл: {doc.file_name}]\n{content}\n\nКомментарий Иры: {caption}"
        histories.setdefault(message.chat.id, []).append({"author": "user", "text": full_text})
        trigger_discussion(message.chat.id)
        return

    bot.send_message(
        message.chat.id,
        "Я понимаю фото, короткие видео (до 20 МБ) и текстовые файлы (.txt, .md, .json, .srt).",
    )


@bot.message_handler(content_types=["text"])
def handle_text(message):
    if not is_allowed(message.from_user.id):
        bot.send_message(message.chat.id, "Извини, это закрытый продакшн-штаб 🔒")
        return

    chat_id = message.chat.id
    histories.setdefault(chat_id, []).append({"author": "user", "text": message.text})
    trigger_discussion(chat_id)


@bot.callback_query_handler(func=lambda call: True)
def handle_callbacks(call):
    if not is_allowed(call.from_user.id):
        bot.answer_callback_query(call.id, "Нет доступа")
        return

    chat_id = call.message.chat.id
    data = call.data
    bot.answer_callback_query(call.id)

    if data == "open_modes":
        bot.send_message(
            chat_id,
            "Выбери режим консилиума (текущая переписка сохранится):",
            reply_markup=modes_keyboard(chat_id),
        )
        return

    if data.startswith("set_mode:"):
        new_mode = data.split(":", 1)[1]
        if new_mode in MODES:
            chat_modes[chat_id] = new_mode
            bot.send_message(
                chat_id,
                f"Переключили шляпу на: {MODES[new_mode]['title']} (контекст сохранён).",
            )
        return

    if data == "reset":
        histories[chat_id] = []
        bot.send_message(chat_id, "🧹 Тема закрыта, память очищена! Кидай новую задачу.")
        return

    if data == "draw_last":
        prompt = extract_last_prompt(chat_id)
        if not prompt:
            bot.send_message(
                chat_id,
                "В чате пока нет готового промпта в блоке кода. Попроси коллег написать промпт "
                "или отправь команду /art и описание картинки.",
            )
            return
        status = bot.send_message(chat_id, "🎨 Отправляю последний промпт в GPT Image...")
        try:
            img_bytes = generate_image(prompt)
            safe_delete(chat_id, status.message_id)
            bot.send_photo(
                chat_id,
                io.BytesIO(img_bytes),
                caption=f"🎨 Сгенерировано по последнему промпту ({IMAGE_MODEL.split('/')[-1]})",
                reply_markup=main_keyboard(chat_id),
            )
        except Exception as e:
            bot.edit_message_text(f"Не удалось сгенерировать картинку:\n{e}", chat_id, status.message_id)
        return

    if not histories.get(chat_id):
        bot.send_message(chat_id, "Сначала напиши задачу или скинь материал 😉")
        return

    if data == "more_round":
        gemini_task = (
            "Ответь на последнюю критику GPT. Где он реально прав — честно согласись и усиль вариант, "
            "а где перегибает с занудством — остроумно отобейся и защити свою идею."
        )
        gpt_task = (
            "Ответь на свежие доводы Gemini. Проверь, закрыла ли она твои замечания, "
            "укажи на оставшиеся дыры или предложи компромисс, который точно сработает."
        )
        run_council_round(chat_id, gemini_task, gpt_task)
        return

    if data == "final_decision":
        status = bot.send_message(chat_id, "🤝 Коллеги мирятся и собирают общее решение...")
        try:
            final_reply, used = ask_model_with_fallback(
                chat_id,
                "gpt",
                "Хватит спорить — пора выдать чёткий итог для Иры. Объедини лучшие идеи Gemini "
                "и самые важные правки GPT в одно согласованное, готовое к работе решение. "
                "Если обсуждали визуал или анимацию — вынеси финальный отполированный промпт "
                "в самом конце отдельным блоком кода ```...``` на английском для копирования одним тапом.",
            )
        except Exception as e:
            bot.edit_message_text(f"Ошибка при сборке итога:\n{e}", chat_id, status.message_id)
            return
        safe_delete(chat_id, status.message_id)

        histories[chat_id].append({"author": "gpt", "text": final_reply})
        send_formatted(
            chat_id,
            f"🤝 **Общее решение консилиума** (`{used}`):\n\n{final_reply}",
            reply_markup=main_keyboard(chat_id),
        )


if __name__ == "__main__":
    print("Продакшн-штаб запущен!")
    bot.infinity_polling(timeout=30, long_polling_timeout=30, skip_pending=True)
