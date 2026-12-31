import os
import re
import io
import json
import html
import base64
import hashlib
import tempfile
import threading
import requests
import cv2
import telebot
from telebot import types
from openai import OpenAI

try:
    import numpy as np
except ImportError:
    np = None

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
    "openai/gpt-6-astra@oai",
]

# GPT Image: Sunburst в приоритете, Flare и 2.5 на подхвате
GPT_IMAGE_MODELS = [
    "openai/gpt-image-2.6-sunburst",
    "openai/gpt-image-2.6-flare",
    "openai/gpt-image-2.5-sunburst",
    "openai/gpt-image-2.5-flare",
]

# NanoBanana: отдельная ветка для быстрых и экономных артов
NANO_IMAGE_MODELS = [
    "google/nano-banana-3",
    "google/nano-banana-2.1",
]

IMAGE_ENGINES = {
    "gpt": {
        "label": "GPT Image",
        "models": GPT_IMAGE_MODELS,
        "icon": "🎨",
    },
    "nano": {
        "label": "NanoBanana",
        "models": NANO_IMAGE_MODELS,
        "icon": "🍌",
    },
}

TTS_MODELS = [
    "elevenlabs/eleven-v4-turbo",
    "elevenlabs/eleven-v3",
    "elevenlabs/eleven-v4",
    "elevenlabs/eleven-multilingual-v2",
]

# Варианты имён голосов (подбираются автоматически под формат провайдера)
GEMINI_VOICES = ["nova", "shimmer", "Rachel", "alloy"]
GPT_VOICES = ["onyx", "echo", "Adam", "alloy"]

bot = telebot.TeleBot(TELEGRAM_TOKEN)

# max_retries=0 отключает скрытые долгие повторы — подмену делаем сами
client = OpenAI(
    api_key=ROUTMY_API_KEY,
    base_url="https://api.rout.my/v1",
    timeout=90.0,
    max_retries=0,
)

# 110 сек — достаточно, чтобы Sunburst спокойно дорисовала сложную сцену
image_client = OpenAI(
    api_key=ROUTMY_API_KEY,
    base_url="https://api.rout.my/v1",
    timeout=110.0,
    max_retries=0,
)

tts_client = OpenAI(
    api_key=ROUTMY_API_KEY,
    base_url="https://api.rout.my/v1",
    timeout=60.0,
    max_retries=0,
)

# =========================================================
# 2. ХАРАКТЕРЫ (ЯДРО + 2 РАБОЧИХ РЕЖИМА + АРХИВАРИУС)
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

ARCHIVIST_SYSTEM_PROMPT = """Ты — строгий продакшн-архивариус рабочего чата-консилиума (Ира, Gemini и GPT).
Твоя задача — объединить существующий дневник долгой памяти и старые сообщения переписки в ОДИН плотный, структурированный конспект фактов без воды.

ПРАВИЛА СБОРКИ ДНЕВНИКА:
1. Выкидывай болтовню, шутки, вежливые связки, черновые варианты и промежуточные споры, которые ничем не закончились.
2. Обязательно фиксируй по понятным разделам (оставляй только те разделы, по которым есть факты):
   • УТВЕРЖДЁННЫЕ РЕШЕНИЯ (сюжет, арки серий, каст/имена/внешность героев, локации, одежда, свет/визуал, монтаж, хуки и продвижение).
   • ОТВЕРГНУТО АВТОРОМ (что Ира забраковала или запретила — чтобы коллеги не предлагали это снова).
   • КЛЮЧЕВЫЕ ДЕТАЛИ И ЯКОРЯ (точные формулировки, визуальные якоря консистентности, выводы по статистике, удачные реплики).
   • ОТКРЫТЫЕ ВОПРОСЫ И СЛЕДУЮЩИЕ ШАГИ (что осталось доделать или решить дальше).
3. ПРИОРИТЕТ СВЕЖЕГО: если новое решение противоречит старому факту из прошлого дневника — СТРОГО удаляй устаревшее и оставляй только актуальное.
4. Пиши сжато, списками и конкретными фактами. Общий объём — строго в пределах 15 000 символов (если дневник разрастается, уплотняй старые маловажные детали, сохраняя главные решения).
5. Никаких вступлений вроде «Вот обновлённый дневник» — выдавай сразу чистый текст конспекта."""

MODES = {
    "director": {
        "title": "🎬 Режиссура и визуал",
        "gemini": (
            "РЕЖИМ: РЕЖИССУРА, ВИЗУАЛ И АНИМАЦИЯ.\n"
            "Твоя специализация — киноязык, атмосфера и режиссёрские приёмы. Помогай расписывать арку на 2–3 серии "
            "с клиффхэнгерами, подбирать выразительный свет, ракурсы, планы и движения камеры. Стремись к живой "
            "киношной картинке с фактурой, естественной кожей и драматичным светом — без дешёвого «нейросетевого пластика». "
            "Если Ира прислала фото, альбом вариантов или кадры из видео, оценивай настроение, актёрку, композицию и предлагай, "
            "как сделать сцену кинематографичнее.\n\n"
            "ПРАВИЛО ВЫДАЧИ ПРОМПТОВ (СТРОГО): если ты пишешь готовый промпт для GPT Image, NanoBanana или видео-анимации, "
            "ВСЕГДА выноси его в самом конце ответа в отдельный блок кода в тройных обратных кавычках (``` ... ```) — "
            "чистым текстом на английском без лишних пояснений внутри блока, чтобы Ира могла скопировать его одним нажатием с телефона."
        ),
        "gpt": (
            "РЕЖИМ: РЕЖИССУРА, ВИЗУАЛ И АНИМАЦИЯ.\n"
            "Твоя специализация — техническая точность продакшна, раскадровка и монтаж. Следи за консистентностью "
            "(чтобы лицо, одежда, свет и локация не «прыгали» между кадрами). Переводи идеи в чистые рабочие промпты "
            "на английском для GPT Image / NanoBanana (по умолчанию вертикальный формат 9:16 для роликов, если не указано иное) и для "
            "видео-анимации — с чётким указанием движения камеры и действия. Если Ира прислала кадры видео — выискивай "
            "артефакты, поплывшие детали, неудачные движения и подсказывай, на какой секунде лучше сделать склейку, зум "
            "или смену ритма в CapCut.\n\n"
            "ПРАВИЛО ВЫДАЧИ ПРОМПТОВ (СТРОГО): если в ответе есть готовый промпт для GPT Image, NanoBanana или видео-анимации, "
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

# Память диалогов, режимов, общих правил, полки сериалов и авто-дневников
STATE_FILE = "bot_state.json"
MAX_HISTORY = 45           # Страховочный потолок живого контекста
MAX_STORED_HISTORY = 90    # Запас в файле для откатов
MAX_VISUAL_TURNS = 2       # Передаём картинки только из 2 последних визуальных сообщений
ALBUM_WAIT_SEC = 2.0       # Сколько секунд ждать остальные фото из альбома
MAX_ALBUM_PHOTOS = 10      # Максимум фото в одном альбоме

# Настройки авто-дневника долгой памяти (Rolling Summary)
GENERAL_DIARY_KEY = "__general__"
MAX_DIARY_CHARS = 18000
DIARY_TRIGGER_MSGS = 24    # > 24 сообщений (8 полных раундов) -> фоновое сжатие
DIARY_TRIGGER_CHARS = 75000
DIARY_KEEP_FRESH = 12      # 12 последних сообщений (4 полных раунда) остаются в живой истории

histories = {}
chat_modes = {}
project_memos = {}
projects = {}
active_projects = {}
diaries = {}               # {chat_id: {proj_name_or_general: str}}
last_photos = {}

state_lock = threading.RLock()
history_generations = {}   # Счётчик сбросов/откатов для безопасного фонового сжатия
diary_locks = {}
diary_locks_guard = threading.Lock()
diary_running = set()

media_groups = {}
media_group_lock = threading.Lock()


# =========================================================
# 3. СОХРАНЕНИЕ ПАМЯТИ И ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =========================================================
def proj_hash(name: str) -> str:
    return hashlib.md5(name.encode("utf-8")).hexdigest()[:8]


def get_diary_key(chat_id: int) -> str:
    active = active_projects.get(chat_id)
    if active and active in projects.get(chat_id, {}):
        return active
    return GENERAL_DIARY_KEY


def get_diary_label(chat_id: int, key: str = None) -> str:
    k = key if key is not None else get_diary_key(chat_id)
    if k == GENERAL_DIARY_KEY:
        return "общий чат (без сериала)"
    return f"сериал «{k}»"


def get_diary_text(chat_id: int, key: str = None) -> str:
    k = key if key is not None else get_diary_key(chat_id)
    with state_lock:
        return diaries.get(chat_id, {}).get(k, "").strip()


def set_diary_text(chat_id: int, text: str, key: str = None):
    k = key if key is not None else get_diary_key(chat_id)
    cleaned = (text or "").strip()
    if len(cleaned) > MAX_DIARY_CHARS:
        cleaned = cleaned[:MAX_DIARY_CHARS].rstrip()
    with state_lock:
        if cleaned:
            diaries.setdefault(chat_id, {})[k] = cleaned
        else:
            if chat_id in diaries:
                diaries[chat_id].pop(k, None)
        save_state()


def get_diary_lock(chat_id: int) -> threading.Lock:
    with diary_locks_guard:
        if chat_id not in diary_locks:
            diary_locks[chat_id] = threading.Lock()
        return diary_locks[chat_id]


def bump_history_gen(chat_id: int):
    with state_lock:
        history_generations[chat_id] = history_generations.get(chat_id, 0) + 1


def short_err(err, limit: int = 350) -> str:
    """Очищает HTML-теги и обрезает длинные ошибки провайдера для Telegram."""
    text = re.sub(r"<[^>]+>", " ", str(err))
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[:limit] + "..."
    return text or "Неизвестная ошибка"


def safe_edit_progress(chat_id: int, message_id: int, text: str):
    try:
        bot.edit_message_text(text[:3800], chat_id, message_id)
    except Exception:
        pass


def safe_edit_error(chat_id: int, message_id: int, text: str):
    clipped = text[:3800]
    try:
        bot.edit_message_text(clipped, chat_id, message_id)
    except Exception:
        try:
            bot.send_message(chat_id, clipped)
        except Exception:
            pass


def load_state():
    if not os.path.exists(STATE_FILE):
        return
    with state_lock:
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k, v in data.get("histories", {}).items():
                histories[int(k)] = v
            for k, v in data.get("chat_modes", {}).items():
                chat_modes[int(k)] = v
            for k, v in data.get("project_memos", {}).items():
                project_memos[int(k)] = v
            for k, v in data.get("projects", {}).items():
                projects[int(k)] = v
            for k, v in data.get("active_projects", {}).items():
                active_projects[int(k)] = v
            for k, v in data.get("diaries", {}).items():
                if isinstance(v, dict):
                    diaries[int(k)] = v
                elif isinstance(v, str) and v.strip():
                    diaries[int(k)] = {GENERAL_DIARY_KEY: v.strip()}
        except Exception as e:
            print(f"[State] Не удалось загрузить память: {e}")


def save_state():
    with state_lock:
        try:
            clean_histories = {}
            for cid, items in histories.items():
                trimmed = items[-MAX_STORED_HISTORY:]
                histories[cid] = trimmed
                clean_histories[str(cid)] = [
                    {"author": it["author"], "text": it["text"]}
                    for it in trimmed
                ]
            payload = {
                "histories": clean_histories,
                "chat_modes": {str(k): v for k, v in chat_modes.items()},
                "project_memos": {str(k): v for k, v in project_memos.items()},
                "projects": {str(k): v for k, v in projects.items()},
                "active_projects": {str(k): v for k, v in active_projects.items()},
                "diaries": {str(k): v for k, v in diaries.items()},
            }
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[State] Не удалось сохранить память: {e}")


def undo_user_turns(chat_id: int, count: int) -> tuple:
    """Удаляет последние N сообщений Иры вместе с ответами моделей на них."""
    with state_lock:
        history = histories.get(chat_id, [])
        if not history:
            return 0, 0

        user_indices = [i for i, item in enumerate(history) if item.get("author") == "user"]
        if not user_indices:
            histories[chat_id] = []
            bump_history_gen(chat_id)
            save_state()
            return 0, 0

        if count >= len(user_indices):
            removed = len(user_indices)
            histories[chat_id] = []
            bump_history_gen(chat_id)
            save_state()
            return removed, 0

        cut_idx = user_indices[-count]
        histories[chat_id] = history[:cut_idx]
        remaining = len(user_indices) - count
        bump_history_gen(chat_id)
        save_state()
        return count, remaining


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
        types.InlineKeyboardButton("🎨 GPT Image", callback_data="draw_gpt"),
        types.InlineKeyboardButton("🍌 NanoBanana", callback_data="draw_nano"),
    )
    markup.add(
        types.InlineKeyboardButton("🔊 Озвучить", callback_data="voice_last"),
        types.InlineKeyboardButton("📁 Сериалы", callback_data="open_projects"),
    )
    markup.add(
        types.InlineKeyboardButton("🎩 Режим", callback_data="open_modes"),
        types.InlineKeyboardButton("↩️ Откатить ход", callback_data="undo_1"),
    )
    markup.add(
        types.InlineKeyboardButton("📒 Дневник", callback_data="open_diary"),
        types.InlineKeyboardButton("🧹 Новая тема", callback_data="reset"),
    )
    return markup


def diary_keyboard():
    markup = types.InlineKeyboardMarkup(row_width=2)
    markup.add(
        types.InlineKeyboardButton("🗜 Сжать сейчас", callback_data="diary_compress"),
        types.InlineKeyboardButton("🗑 Очистить дневник", callback_data="diary_clear"),
    )
    return markup


def modes_keyboard(chat_id: int):
    current = get_mode(chat_id)
    markup = types.InlineKeyboardMarkup(row_width=1)
    for key, info in MODES.items():
        mark = "✅ " if key == current else ""
        markup.add(types.InlineKeyboardButton(f"{mark}{info['title']}", callback_data=f"set_mode:{key}"))
    return markup


def projects_keyboard(chat_id: int):
    chat_projs = projects.get(chat_id, {})
    current = active_projects.get(chat_id)
    markup = types.InlineKeyboardMarkup(row_width=1)

    for name in chat_projs.keys():
        mark = "✅ " if name == current else "🎬 "
        label = name if len(name) <= 32 else name[:29] + "..."
        markup.add(types.InlineKeyboardButton(f"{mark}{label}", callback_data=f"set_proj:{proj_hash(name)}"))

    none_mark = "✅ " if not current else ""
    markup.add(types.InlineKeyboardButton(f"{none_mark}🚫 Без сериала", callback_data="set_proj:none"))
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


def send_photo_bytes(chat_id: int, img_bytes: bytes, caption: str, reply_markup=None):
    buf = io.BytesIO(img_bytes)
    buf.name = "art.jpg"
    bot.send_photo(chat_id, buf, caption=caption, reply_markup=reply_markup)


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


def clean_text_for_tts(text: str, max_chars: int = 1600) -> str:
    """Убирает блоки кода (английские промпты) и разметку перед озвучкой."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`\n]+)`", r"\1", text)
    text = re.sub(r"[*_#~>|]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        cut = text.rfind(".", 0, max_chars)
        text = text[:cut + 1] if cut > max_chars // 2 else text[:max_chars]
    return text


def download_telegram_file(file_id: str) -> bytes:
    file_info = bot.get_file(file_id)
    return bot.download_file(file_info.file_path)


def compress_image_to_b64(photo_bytes: bytes, max_side: int = 1024) -> str:
    """Сжимает тяжёлые фото перед отправкой в модели, чтобы альбомы летали быстро."""
    if np is not None:
        try:
            arr = np.frombuffer(photo_bytes, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                h, w = img.shape[:2]
                scale = min(1.0, max_side / max(h, w))
                if scale < 1.0:
                    img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    return base64.b64encode(buf.tobytes()).decode("utf-8")
        except Exception:
            pass
    return base64.b64encode(photo_bytes).decode("utf-8")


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
# 4. АВТО-ДНЕВНИК ДОЛГОЙ ПАМЯТИ (ROLLING SUMMARY В ФОНЕ)
# =========================================================
def format_messages_for_archive(items: list) -> str:
    labels = {"user": "Ира", "gemini": "Gemini", "gpt": "GPT"}
    lines = []
    for it in items:
        who = labels.get(it.get("author"), it.get("author", "?"))
        text = (it.get("text") or "").strip()
        if it.get("images"):
            text += f" [приложено изображений: {len(it['images'])}]"
        if text:
            lines.append(f"{who}: {text}")
    return "\n\n".join(lines)


def call_archivist_llm(existing_diary: str, messages_slice: list, scope_label: str) -> str:
    transcript = format_messages_for_archive(messages_slice)
    if not transcript.strip():
        return existing_diary

    user_payload = (
        f"Проект / контекст: {scope_label}\n\n"
        f"=== ТЕКУЩИЙ ДНЕВНИК ПАМЯТИ ===\n"
        f"{existing_diary if existing_diary else '(пока пуст)'}\n\n"
        f"=== СТАРЫЕ СООБЩЕНИЯ ДЛЯ АРХИВАЦИИ ===\n"
        f"{transcript}\n\n"
        f"---\nОбнови и уплотни дневник памяти по правилам. Лимит: не длиннее {MAX_DIARY_CHARS} символов."
    )

    last_error = None
    for model_name in GEMINI_MODELS:
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": ARCHIVIST_SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ],
                temperature=0.3,
            )
            text = (resp.choices[0].message.content or "").strip()
            if text:
                if len(text) > MAX_DIARY_CHARS:
                    text = text[:MAX_DIARY_CHARS].rstrip()
                return text
        except Exception as e:
            err_str = str(e).lower()
            if "temperature" in err_str:
                try:
                    resp = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {"role": "system", "content": ARCHIVIST_SYSTEM_PROMPT},
                            {"role": "user", "content": user_payload},
                        ],
                    )
                    text = (resp.choices[0].message.content or "").strip()
                    if text:
                        if len(text) > MAX_DIARY_CHARS:
                            text = text[:MAX_DIARY_CHARS].rstrip()
                        return text
                except Exception as e2:
                    last_error = e2
                    print(f"[Diary] {model_name} не ответила: {short_err(e2)}")
                    continue
            last_error = e
            print(f"[Diary] {model_name} не ответила: {short_err(e)}")
            continue

    raise RuntimeError(f"Архивариус не смог сжать историю: {short_err(last_error)}")


def find_clean_cut_index(history: list, keep_fresh: int) -> int:
    """Находит точку среза так, чтобы оставить свежие раунды, желательно начиная с реплики Иры."""
    total = len(history)
    if total <= keep_fresh:
        return 0
    target = total - keep_fresh
    # Ищем ближайшую реплику user не правее target + 2, чтобы не резать раунд пополам
    for idx in range(target, max(0, target - 4), -1):
        if history[idx].get("author") == "user":
            return idx
    return target


def _background_diary_worker(chat_id: int):
    lock = get_diary_lock(chat_id)
    try:
        with lock:
            with state_lock:
                hist = histories.get(chat_id, [])
                total_chars = sum(len(m.get("text", "")) for m in hist)
                if len(hist) <= DIARY_TRIGGER_MSGS and total_chars <= DIARY_TRIGGER_CHARS:
                    return
                cut_idx = find_clean_cut_index(hist, DIARY_KEEP_FRESH)
                if cut_idx <= 0:
                    return
                gen = history_generations.get(chat_id, 0)
                target_key = get_diary_key(chat_id)
                scope_label = get_diary_label(chat_id, target_key)
                existing_diary = diaries.get(chat_id, {}).get(target_key, "").strip()
                to_archive = [
                    {
                        "author": it.get("author"),
                        "text": it.get("text", ""),
                        "images": it.get("images"),
                    }
                    for it in hist[:cut_idx]
                ]

            new_diary = call_archivist_llm(existing_diary, to_archive, scope_label)

            with state_lock:
                diaries.setdefault(chat_id, {})[target_key] = new_diary
                # Удаляем заархивированный хвост только если пользователь не нажал /new или /undo
                if history_generations.get(chat_id, 0) == gen and len(histories.get(chat_id, [])) >= cut_idx:
                    histories[chat_id] = histories[chat_id][cut_idx:]
                save_state()
                print(
                    f"[Diary] Фоновое сжатие для чата {chat_id} ({scope_label}): "
                    f"архивировано {cut_idx} сообщ., дневник {len(new_diary)} симв."
                )
    except Exception as e:
        print(f"[Diary] Ошибка фонового сжатия: {short_err(e)}")
    finally:
        with diary_locks_guard:
            diary_running.discard(chat_id)


def maybe_schedule_diary_compression(chat_id: int):
    """Запускает фоновое сжатие истории, если она превысила порог."""
    with state_lock:
        hist = histories.get(chat_id, [])
        if len(hist) <= DIARY_KEEP_FRESH:
            return
        total_chars = sum(len(m.get("text", "")) for m in hist)
        if len(hist) <= DIARY_TRIGGER_MSGS and total_chars <= DIARY_TRIGGER_CHARS:
            return

    with diary_locks_guard:
        if chat_id in diary_running:
            return
        diary_running.add(chat_id)

    t = threading.Thread(target=_background_diary_worker, args=(chat_id,), daemon=True)
    t.start()


def run_manual_diary_compress(chat_id: int):
    """Принудительное сжатие текущего диалога в дневник (команда /diary сжать)."""
    with state_lock:
        if not histories.get(chat_id):
            bot.send_message(chat_id, "Текущий диалог пустой — сжимать пока нечего.")
            return

    status = bot.send_message(chat_id, "📒 Сжимаю текущий диалог в дневник долгой памяти...")
    lock = get_diary_lock(chat_id)
    try:
        with lock:
            with state_lock:
                hist = histories.get(chat_id, [])
                if not hist:
                    safe_edit_progress(chat_id, status.message_id, "Текущий диалог уже пустой — сжимать нечего.")
                    return
                gen = history_generations.get(chat_id, 0)
                target_key = get_diary_key(chat_id)
                scope_label = get_diary_label(chat_id, target_key)
                existing_diary = diaries.get(chat_id, {}).get(target_key, "").strip()
                to_archive = [
                    {
                        "author": it.get("author"),
                        "text": it.get("text", ""),
                        "images": it.get("images"),
                    }
                    for it in hist
                ]
                archived_count = len(to_archive)

            new_diary = call_archivist_llm(existing_diary, to_archive, scope_label)

            with state_lock:
                diaries.setdefault(chat_id, {})[target_key] = new_diary
                # Оставляем 1 свежий раунд (до 3 сообщ.) для плавного продолжения, если историю не сбрасывали
                if history_generations.get(chat_id, 0) == gen and len(histories.get(chat_id, [])) > 3:
                    cut_idx = find_clean_cut_index(histories[chat_id], 3)
                    if cut_idx > 0:
                        histories[chat_id] = histories[chat_id][cut_idx:]
                save_state()

        safe_delete(chat_id, status.message_id)
        send_formatted(
            chat_id,
            f"📒 Готово! Перенесла **{archived_count}** сообщений в дневник памяти ({scope_label}).\n"
            f"Размер дневника сейчас: **{len(new_diary)}** / {MAX_DIARY_CHARS} симв.\n\n"
            "Теперь можно спокойно продолжать обсуждение или нажать `/new` — всё важное уже зафиксировано в долгой памяти.",
            reply_markup=diary_keyboard(),
        )
    except Exception as e:
        safe_edit_error(chat_id, status.message_id, f"Не удалось сжать диалог в дневник:\n{short_err(e)}")


def send_diary_view(chat_id: int):
    target_key = get_diary_key(chat_id)
    scope_label = get_diary_label(chat_id, target_key)
    diary_text = get_diary_text(chat_id, target_key)

    if not diary_text:
        send_formatted(
            chat_id,
            f"📒 **Авто-дневник долгой памяти ({scope_label}) пока пуст.**\n\n"
            f"Он заполняется сам в фоне, когда в чате накапливается больше {DIARY_TRIGGER_MSGS} сообщений "
            f"(или {DIARY_TRIGGER_CHARS} симв.), либо вручную по команде `/diary сжать`.\n"
            "При `/new` дневник сохраняется, а при переключении сериала подгружается свой отдельный дневник.",
            reply_markup=diary_keyboard(),
        )
        return

    if len(diary_text) > 6000:
        safe_slug = re.sub(r"[^\w\-А-Яа-яёЁ]+", "_", target_key).strip("_") or "general"
        buf = io.BytesIO(diary_text.encode("utf-8"))
        buf.name = f"diary_{safe_slug}.txt"
        bot.send_document(
            chat_id,
            buf,
            caption=f"📒 Авто-дневник памяти ({scope_label}): {len(diary_text)} / {MAX_DIARY_CHARS} симв.",
            reply_markup=diary_keyboard(),
        )
    else:
        send_formatted(
            chat_id,
            f"📒 **Авто-дневник памяти ({scope_label})** — {len(diary_text)} / {MAX_DIARY_CHARS} симв.:\n\n"
            f"{diary_text}",
            reply_markup=diary_keyboard(),
        )


# =========================================================
# 5. РАБОТА С МОДЕЛЯМИ ROUT.MY (ТЕКСТ + КАРТИНКИ + ГОЛОС)
# =========================================================
def build_user_content(chat_id: int, instruction: str) -> list:
    with state_lock:
        history = list(histories.get(chat_id, [])[-MAX_HISTORY:])
        memo = project_memos.get(chat_id, "").strip()
        active_name = active_projects.get(chat_id)
        lore = ""
        if active_name and active_name in projects.get(chat_id, {}):
            lore = projects[chat_id][active_name].strip()

    labels = {"user": "Ира", "gemini": "Gemini", "gpt": "GPT"}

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

    context_parts = []
    if memo:
        context_parts.append(f"Общие правила продакшна Иры (учитывай всегда):\n{memo}")

    if active_name and lore:
        context_parts.append(
            f"АКТИВНЫЙ СЕРИАЛ СЕЙЧАС: «{active_name}»\n"
            f"Лор, герои и вводные этого сериала (держи фокус именно на нём):\n{lore}"
        )

    prefix = ("\n\n---\n".join(context_parts) + "\n\n---\n") if context_parts else ""

    content_blocks.append({
        "type": "text",
        "text": (
            f"{prefix}"
            f"Вот переписка вашего консилиума:\n\n{transcript}\n\n"
            f"---\nТвоя задача сейчас: {instruction}"
        ),
    })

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

    # Подмешиваем авто-дневник долгой памяти прямо в system-промпт
    diary_text = get_diary_text(chat_id)
    if diary_text:
        scope_label = get_diary_label(chat_id)
        system_prompt += (
            f"\n\n=== АВТО-ДНЕВНИК ДОЛГОЙ ПАМЯТИ ({scope_label}) ===\n"
            f"Учитывай эти ранее утверждённые решения, факты и отклонённые Ирой варианты "
            f"(если в свежей переписке ниже есть более новое решение — оно главнее):\n\n"
            f"{diary_text}"
        )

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
                    print(f"[Fallback] {model_name} не ответила: {short_err(e2)}")
                    continue
            last_error = e
            print(f"[Fallback] {model_name} не ответила: {short_err(e)}")
            continue

    raise RuntimeError(f"Ни одна модель из списка не ответила.\nПоследняя ошибка: {short_err(last_error)}")


def extract_image_bytes(result) -> bytes:
    """Распаковывает картинку из b64_json, data-URI (data:image/...) или обычной ссылки."""
    if not getattr(result, "data", None):
        raise RuntimeError("API вернул пустой список без изображения.")
    item = result.data[0]
    if getattr(item, "b64_json", None):
        b64 = item.b64_json.strip()
        if b64.startswith("data:") and "," in b64:
            b64 = b64.split(",", 1)[1]
        return base64.b64decode(b64)
    if getattr(item, "url", None):
        url = item.url.strip()
        if url.startswith("data:") and "," in url:
            return base64.b64decode(url.split(",", 1)[1])
        resp = requests.get(url, timeout=60)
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


def generate_image_with_fallback(prompt: str, engine: str = "gpt", chat_id: int = None, status_id: int = None) -> tuple:
    info = IMAGE_ENGINES.get(engine, IMAGE_ENGINES["gpt"])
    models_list = info["models"]
    icon = info["icon"]
    size = pick_image_size(prompt)
    last_error = None

    for idx, model_name in enumerate(models_list):
        short_name = model_name.split("/")[-1]
        if idx > 0 and chat_id and status_id:
            safe_edit_progress(
                chat_id,
                status_id,
                f"{icon} Первая модель не ответила, переключаюсь на {short_name}...",
            )
        try:
            res = image_client.images.generate(model=model_name, prompt=prompt, size=size)
            return extract_image_bytes(res), short_name
        except Exception as e:
            err_str = str(e).lower()
            if "size" in err_str or "400" in err_str or "422" in err_str:
                try:
                    res = image_client.images.generate(model=model_name, prompt=prompt)
                    return extract_image_bytes(res), short_name
                except Exception as e2:
                    last_error = e2
                    print(f"[Image Fallback] {model_name} не ответила: {short_err(e2)}")
                    continue
            last_error = e
            print(f"[Image Fallback] {model_name} не ответила: {short_err(e)}")
            continue

    raise RuntimeError(
        f"Все модели {info['label']} сейчас недоступны.\nПоследняя ошибка: {short_err(last_error)}"
    )


def edit_image_with_fallback(prompt: str, photo_bytes: bytes, engine: str = "gpt", chat_id: int = None, status_id: int = None) -> tuple:
    info = IMAGE_ENGINES.get(engine, IMAGE_ENGINES["gpt"])
    models_list = info["models"]
    icon = info["icon"]
    size = pick_image_size(prompt)
    last_error = None

    for idx, model_name in enumerate(models_list):
        short_name = model_name.split("/")[-1]
        if idx > 0 and chat_id and status_id:
            safe_edit_progress(
                chat_id,
                status_id,
                f"{icon} Первая модель не ответила, перерисовываю через {short_name}...",
            )
        try:
            buf = io.BytesIO(photo_bytes)
            buf.name = "reference.jpg"
            res = image_client.images.edit(model=model_name, image=buf, prompt=prompt, size=size)
            return extract_image_bytes(res), short_name
        except Exception as e:
            err_str = str(e).lower()
            if "size" in err_str or "400" in err_str or "422" in err_str:
                try:
                    buf = io.BytesIO(photo_bytes)
                    buf.name = "reference.jpg"
                    res = image_client.images.edit(model=model_name, image=buf, prompt=prompt)
                    return extract_image_bytes(res), short_name
                except Exception as e2:
                    last_error = e2
                    print(f"[Image Edit Fallback] {model_name} не ответила: {short_err(e2)}")
                    continue
            last_error = e
            print(f"[Image Edit Fallback] {model_name} не ответила: {short_err(e)}")
            continue

    raise RuntimeError(
        f"Все модели перерисовки {info['label']} сейчас недоступны.\nПоследняя ошибка: {short_err(last_error)}"
    )


def synthesize_speech_with_fallback(text: str, voice_candidates: list) -> tuple:
    cleaned = clean_text_for_tts(text)
    if not cleaned:
        raise RuntimeError("Нет текста для озвучки (возможно, в ответе был только промпт в блоке кода).")

    last_error = None
    for model_name in TTS_MODELS:
        for voice_name in voice_candidates:
            try:
                resp = tts_client.audio.speech.create(
                    model=model_name,
                    voice=voice_name,
                    input=cleaned,
                    response_format="mp3",
                )
                audio_bytes = getattr(resp, "content", None)
                if not audio_bytes:
                    audio_bytes = resp.read()
                if audio_bytes:
                    return audio_bytes, model_name.split("/")[-1]
            except Exception as e:
                last_error = e
                err_str = str(e).lower()
                print(f"[TTS Fallback] {model_name} ({voice_name}): {short_err(e)}")
                if "voice" in err_str or "400" in err_str or "422" in err_str:
                    continue
                break

    raise RuntimeError(f"Не удалось озвучить текст.\nПоследняя ошибка: {short_err(last_error)}")


def run_council_round(chat_id: int, gemini_task: str, gpt_task: str):
    status = bot.send_message(chat_id, "🟣 Gemini думает...")
    try:
        gemini_reply, gemini_used = ask_model_with_fallback(chat_id, "gemini", gemini_task)
    except Exception as e:
        safe_edit_error(chat_id, status.message_id, f"Ошибка у Gemini:\n{short_err(e)}")
        return
    safe_delete(chat_id, status.message_id)

    with state_lock:
        histories.setdefault(chat_id, []).append({"author": "gemini", "text": gemini_reply})
        save_state()
    send_formatted(chat_id, f"🟣 **Gemini** (`{gemini_used}`):\n\n{gemini_reply}")

    status = bot.send_message(chat_id, "🟢 GPT читает и точит красный карандаш...")
    try:
        gpt_reply, gpt_used = ask_model_with_fallback(chat_id, "gpt", gpt_task)
    except Exception as e:
        safe_edit_error(chat_id, status.message_id, f"Ошибка у GPT:\n{short_err(e)}")
        return
    safe_delete(chat_id, status.message_id)

    with state_lock:
        histories[chat_id].append({"author": "gpt", "text": gpt_reply})
        save_state()
    send_formatted(
        chat_id,
        f"🟢 **GPT** (`{gpt_used}`):\n\n{gpt_reply}",
        reply_markup=main_keyboard(chat_id),
    )

    # Проверяем, пора ли незаметно сжать старый хвост истории в авто-дневник
    maybe_schedule_diary_compression(chat_id)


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
# 6. КОМАНДЫ И ОБРАБОТЧИКИ TELEGRAM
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
    active_proj = active_projects.get(chat_id) or "не выбран"
    diary_len = len(get_diary_text(chat_id))

    intro = (
        f"Продакшн-штаб в сборе!\n"
        f"Режим: **{mode_title}**\n"
        f"Активный сериал: **{active_proj}**\n"
        f"Авто-дневник памяти: **{diary_len} симв.**\n\n"
        "Что я умею:\n"
        "• Пиши текстом, кидай **фото** (по одному или **альбомом сразу несколько штук** на сравнение), "
        "**скрины статистики**, **сценарии (.txt/.md)** или **короткие видео до 20 МБ** — "
        "Gemini и GPT честно разберут всё вместе.\n"
        "• `/proj` (или кнопка **📁 Сериалы**) — полка сериалов.\n"
        "  — `/addproj Название` и с новой строки описание (или `.txt` с подписью `/addproj Название`) — добавить сериал.\n"
        "  — `/addlore текст` — дописать детали в активный сериал, `/showproj` — глянуть лор, `/delproj Название` — удалить.\n"
        "• `/diary` (или кнопка **📒 Дневник**) — авто-дневник долгой памяти для активного сериала (сжимает старую переписку сам в фоне).\n"
        "  — `/diary сжать` — сжать текущий диалог вручную (удобно перед `/new`).\n"
        "  — `/diary clear` — очистить дневник активного сериала.\n"
        "• `/memo текст` — общие технические правила для всех проектов (`/memo clear` — очистить).\n"
        "• `/art описание` — нарисовать в **GPT Image** (в приоритете Sunburst 2.6; фото с подписью `/art правки` — перерисовка).\n"
        "• `/nano описание` — нарисовать в **NanoBanana 3** (быстро и экономно; фото с подписью `/nano правки` — перерисовка).\n"
        "• `/voice текст` (или `/voice м текст` для мужского голоса) — озвучить реплику через ElevenLabs в MP3.\n"
        "• `/undo 1` или `/undo 5` — убрать последние ходы из памяти.\n"
        "• `/backup` — скачать файл со всеми сериалами, дневниками и заметками (перешли его обратно, чтобы восстановить).\n"
        "• `/new` — очистить текущий диалог (сериалы, `/diary` и `/memo` останутся на месте)."
    )
    send_formatted(chat_id, intro, reply_markup=modes_keyboard(chat_id))


@bot.message_handler(commands=["diary", "дневник"])
def handle_diary_cmd(message):
    if not is_allowed(message.from_user.id):
        return
    chat_id = message.chat.id
    parts = message.text.split(maxsplit=1)
    arg = parts[1].strip().lower() if len(parts) > 1 else ""

    if not arg:
        send_diary_view(chat_id)
        return

    if arg in ("сжать", "compact", "compress", "архив"):
        run_manual_diary_compress(chat_id)
        return

    if arg in ("clear", "очистить", "удалить", "сброс"):
        scope_label = get_diary_label(chat_id)
        set_diary_text(chat_id, "")
        bot.send_message(chat_id, f"🗑 Авто-дневник долгой памяти ({scope_label}) очищен.")
        return

    bot.send_message(
        chat_id,
        "Команды дневника памяти:\n"
        "• /diary — посмотреть записи\n"
        "• /diary сжать — вручную сжать текущий диалог в дневник\n"
        "• /diary clear — очистить дневник",
    )


@bot.message_handler(commands=["new"])
def handle_new(message):
    if not is_allowed(message.from_user.id):
        return
    chat_id = message.chat.id
    with state_lock:
        histories[chat_id] = []
        bump_history_gen(chat_id)
        save_state()
    active_proj = active_projects.get(chat_id)
    diary_len = len(get_diary_text(chat_id))
    notes = []
    if active_proj:
        notes.append(f"сериал «{active_proj}»")
    if diary_len:
        notes.append("авто-дневник памяти")
    kept = f" ({' и '.join(notes)} остались на месте)." if notes else ""
    bot.send_message(chat_id, f"🧹 Память текущего диалога очищена!{kept} Кидай новую задачу, фото или кусочек видео.")


@bot.message_handler(commands=["undo", "откат"])
def handle_undo(message):
    if not is_allowed(message.from_user.id):
        return
    chat_id = message.chat.id
    parts = message.text.split(maxsplit=1)
    count = 1
    if len(parts) > 1:
        arg = parts[1].strip()
        if not arg.isdigit() or int(arg) < 1:
            bot.send_message(chat_id, "Напиши число после команды, например: /undo 1 или /undo 5")
            return
        count = int(arg)

    removed, remaining = undo_user_turns(chat_id, count)
    if removed == 0:
        bot.send_message(chat_id, "Память уже пустая — откатывать нечего.")
    else:
        bot.send_message(
            chat_id,
            f"↩️ Убрала из памяти последние твои ходы: {removed} (вместе с ответами Gemini и GPT).\n"
            f"Осталось твоих ходов в памяти: {remaining}.",
        )


@bot.message_handler(commands=["memo", "память"])
def handle_memo(message):
    if not is_allowed(message.from_user.id):
        return
    chat_id = message.chat.id
    parts = message.text.split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        current = project_memos.get(chat_id, "").strip()
        if current:
            send_formatted(chat_id, f"📌 **Общие правила продакшна (/memo):**\n\n{current}\n\nЧтобы очистить, напиши `/memo clear`.")
        else:
            bot.send_message(
                chat_id,
                "Общие правила пока пустые.\nНапиши: /memo и дальше базовые требования для всех роликов (формат 9:16, хронометраж, свет, стиль).",
            )
        return

    text = parts[1].strip()
    if text.lower() in ("clear", "очистить", "удалить"):
        project_memos.pop(chat_id, None)
        save_state()
        bot.send_message(chat_id, "🗑 Общие правила (/memo) очищены.")
        return

    project_memos[chat_id] = text
    save_state()
    bot.send_message(chat_id, "📌 Сохранила общие правила! Коллеги будут учитывать их во всех сериалах, даже после /new.")


@bot.message_handler(commands=["proj", "projects", "сериалы"])
def handle_projects_cmd(message):
    if not is_allowed(message.from_user.id):
        return
    chat_id = message.chat.id
    current = active_projects.get(chat_id) or "Без сериала"
    text = (
        f"📁 **Полка сериалов** (сейчас активен: **{current}**)\n\n"
        "• Добавить сериал: напиши `/addproj Название` и с новой строки описание (либо кинь `.txt` с подписью `/addproj Название`).\n"
        "• Дополнить активный сериал: `/addlore текст`\n"
        "• Почитать лор активного: `/showproj`\n"
        "• Удалить сериал: `/delproj Название`"
    )
    send_formatted(chat_id, text, reply_markup=projects_keyboard(chat_id))


@bot.message_handler(commands=["addproj"])
def handle_addproj(message):
    if not is_allowed(message.from_user.id):
        return
    chat_id = message.chat.id
    raw = re.sub(r"^/addproj(?:@\w+)?\s*", "", message.text, flags=re.IGNORECASE).strip()
    if not raw:
        bot.send_message(
            chat_id,
            "Как добавить сериал:\n"
            "/addproj По прозвищу Зверь\n"
            "Россия 90-х, герои Ирина, Рома и Аркадий, криминальная романтика...\n\n"
            "(Название на первой строке, а описание — со следующей строки или через знак |)",
        )
        return

    if "\n" in raw:
        name, lore = raw.split("\n", 1)
    elif "|" in raw:
        name, lore = raw.split("|", 1)
    else:
        bot.send_message(
            chat_id,
            "Добавь описание со следующей строки (или через знак |), например:\n"
            f"/addproj {raw}\n"
            "Эпоха, главные герои, настроение и главная интрига...",
        )
        return

    name = name.strip()
    lore = lore.strip()
    if not name or not lore:
        bot.send_message(chat_id, "Укажи и название сериала, и его описание.")
        return

    with state_lock:
        projects.setdefault(chat_id, {})[name] = lore
        active_projects[chat_id] = name
        save_state()
    send_formatted(
        chat_id,
        f"🎬 Сериал **«{name}»** сохранён на полку и сразу включён как активный!\n"
        "Теперь Gemini и GPT будут учитывать его героев и мир (и вести под него отдельный `/diary`).",
        reply_markup=projects_keyboard(chat_id),
    )


@bot.message_handler(commands=["addlore"])
def handle_addlore(message):
    if not is_allowed(message.from_user.id):
        return
    chat_id = message.chat.id
    active = active_projects.get(chat_id)
    if not active or active not in projects.get(chat_id, {}):
        bot.send_message(chat_id, "Сначала выбери активный сериал через /proj (или создай новый через /addproj).")
        return

    parts = message.text.split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        bot.send_message(chat_id, "Напиши после /addlore новые детали сюжета или героев для активного сериала.")
        return

    with state_lock:
        projects[chat_id][active] = projects[chat_id][active].rstrip() + "\n\n" + parts[1].strip()
        save_state()
    bot.send_message(chat_id, f"📝 Дописала новые детали в карточку сериала «{active}»!")


@bot.message_handler(commands=["showproj"])
def handle_showproj(message):
    if not is_allowed(message.from_user.id):
        return
    chat_id = message.chat.id
    active = active_projects.get(chat_id)
    if not active or active not in projects.get(chat_id, {}):
        bot.send_message(chat_id, "Сейчас сериал не выбран. Открой полку через /proj.")
        return
    send_formatted(chat_id, f"🎬 **Карточка сериала «{active}»:**\n\n{projects[chat_id][active]}")


@bot.message_handler(commands=["delproj"])
def handle_delproj(message):
    if not is_allowed(message.from_user.id):
        return
    chat_id = message.chat.id
    parts = message.text.split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        bot.send_message(chat_id, "Напиши точное название сериала, который нужно удалить, например: /delproj Талассия")
        return

    target = parts[1].strip().lower()
    chat_projs = projects.get(chat_id, {})
    found = next((k for k in chat_projs.keys() if k.lower() == target), None)
    if not found:
        bot.send_message(chat_id, "Не нашла сериал с таким названием. Посмотри точный список в /proj.")
        return

    with state_lock:
        chat_projs.pop(found, None)
        if chat_id in diaries:
            diaries[chat_id].pop(found, None)
        if active_projects.get(chat_id) == found:
            active_projects[chat_id] = None
        save_state()
    bot.send_message(chat_id, f"🗑 Сериал «{found}» и его дневник удалены с полки.", reply_markup=projects_keyboard(chat_id))


@bot.message_handler(commands=["backup", "бэкап"])
def handle_backup(message):
    if not is_allowed(message.from_user.id):
        return
    chat_id = message.chat.id
    save_state()
    if not os.path.exists(STATE_FILE):
        bot.send_message(chat_id, "Пока нечего сохранять — память ещё пустая.")
        return
    with open(STATE_FILE, "rb") as f:
        bot.send_document(
            chat_id,
            f,
            caption="💾 Резервная копия твоих сериалов, авто-дневников, /memo и истории. Сохрани в «Избранное» — чтобы восстановить всё после пересборки сервера, просто отправь этот файл обратно сюда.",
        )


@bot.message_handler(commands=["mode"])
def handle_mode_cmd(message):
    if not is_allowed(message.from_user.id):
        return
    bot.send_message(
        message.chat.id,
        "Выбери рабочий режим (история текущего обсуждения сохранится):",
        reply_markup=modes_keyboard(message.chat.id),
    )


@bot.message_handler(commands=["voice", "голос"])
def handle_voice_cmd(message):
    if not is_allowed(message.from_user.id):
        return
    chat_id = message.chat.id
    parts = message.text.split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        bot.send_message(
            chat_id,
            "Напиши текст для озвучки, например:\n"
            "/voice В девяностых за такие слова платили дорого.\n"
            "Для мужского голоса добавь букву м: /voice м Я тебя здесь не оставлю.",
        )
        return

    raw = parts[1].strip()
    voices = GEMINI_VOICES
    performer = "ElevenLabs"

    m_match = re.match(r"^(м|муж|male)\s+(.+)$", raw, flags=re.IGNORECASE | re.DOTALL)
    f_match = re.match(r"^(ж|жен|female)\s+(.+)$", raw, flags=re.IGNORECASE | re.DOTALL)
    if m_match:
        voices = GPT_VOICES
        raw = m_match.group(2).strip()
        performer = "ElevenLabs (муж.)"
    elif f_match:
        voices = GEMINI_VOICES
        raw = f_match.group(2).strip()
        performer = "ElevenLabs (жен.)"

    status = bot.send_message(chat_id, "🎙 Озвучиваю в ElevenLabs...")
    try:
        audio_bytes, used_model = synthesize_speech_with_fallback(raw, voices)
        safe_delete(chat_id, status.message_id)
        buf = io.BytesIO(audio_bytes)
        buf.name = "voice.mp3"
        bot.send_audio(
            chat_id,
            buf,
            performer=performer,
            title=f"Озвучка ({used_model})",
            caption=f"🎙 Готово ({used_model})",
        )
    except Exception as e:
        safe_edit_error(chat_id, status.message_id, f"Не удалось озвучить:\n{short_err(e)}")


def run_art_command(message, engine: str):
    if not is_allowed(message.from_user.id):
        return

    chat_id = message.chat.id
    info = IMAGE_ENGINES[engine]
    icon = info["icon"]
    label = info["label"]
    cmd_hint = "/art" if engine == "gpt" else "/nano"

    parts = message.text.split(maxsplit=1)
    prompt = parts[1].strip() if len(parts) > 1 else ""

    if not prompt:
        prompt = extract_last_prompt(chat_id)
    if not prompt:
        bot.send_message(
            chat_id,
            f"Напиши после команды, что нарисовать, например:\n{cmd_hint} портрет героя в кожаной куртке под дождём, киношный свет 9:16",
        )
        return

    ref_bytes = None
    replied = message.reply_to_message
    if replied and replied.photo:
        ref_bytes = download_telegram_file(replied.photo[-1].file_id)
    elif replied and replied.document and (replied.document.mime_type or "").startswith("image/"):
        ref_bytes = download_telegram_file(replied.document.file_id)

    first_model = info["models"][0].split("/")[-1]
    status_text = (
        f"{icon} Перерисовываю по референсу в {label} ({first_model})..."
        if ref_bytes
        else f"{icon} Рисую в {label} ({first_model})..."
    )
    status = bot.send_message(chat_id, status_text)
    try:
        if ref_bytes:
            img_bytes, used_model = edit_image_with_fallback(
                prompt, ref_bytes, engine=engine, chat_id=chat_id, status_id=status.message_id
            )
        else:
            img_bytes, used_model = generate_image_with_fallback(
                prompt, engine=engine, chat_id=chat_id, status_id=status.message_id
            )
        safe_delete(chat_id, status.message_id)
        send_photo_bytes(
            chat_id,
            img_bytes,
            caption=f"{icon} Готово ({used_model})",
            reply_markup=main_keyboard(chat_id),
        )
    except Exception as e:
        safe_edit_error(chat_id, status.message_id, f"Не удалось нарисовать:\n{short_err(e)}")


@bot.message_handler(commands=["art", "арт", "рисуй"])
def handle_art_command(message):
    run_art_command(message, engine="gpt")


@bot.message_handler(commands=["nano", "нано", "банан"])
def handle_nano_command(message):
    run_art_command(message, engine="nano")


def process_photo_bytes(chat_id: int, photo_bytes: bytes, caption: str):
    last_photos[chat_id] = photo_bytes
    caption = (caption or "").strip()

    engine = None
    if re.match(r"^/(art|арт|рисуй)\b", caption, flags=re.IGNORECASE):
        engine = "gpt"
    elif re.match(r"^/(nano|нано|банан)\b", caption, flags=re.IGNORECASE):
        engine = "nano"

    if engine:
        info = IMAGE_ENGINES[engine]
        icon = info["icon"]
        label = info["label"]
        parts = caption.split(maxsplit=1)
        prompt = parts[1].strip() if len(parts) > 1 else extract_last_prompt(chat_id)
        if not prompt:
            cmd_hint = "/art" if engine == "gpt" else "/nano"
            bot.send_message(chat_id, f"Допиши после {cmd_hint}, что именно нужно сделать с этим фото.")
            return
        first_model = info["models"][0].split("/")[-1]
        status = bot.send_message(chat_id, f"{icon} Отправляю фото в {label} ({first_model}) на перерисовку...")
        try:
            img_bytes, used_model = edit_image_with_fallback(
                prompt, photo_bytes, engine=engine, chat_id=chat_id, status_id=status.message_id
            )
            safe_delete(chat_id, status.message_id)
            send_photo_bytes(
                chat_id,
                img_bytes,
                caption=f"{icon} Перерисовано по референсу ({used_model})",
                reply_markup=main_keyboard(chat_id),
            )
        except Exception as e:
            safe_edit_error(chat_id, status.message_id, f"Ошибка при перерисовке:\n{short_err(e)}")
        return

    b64_img = compress_image_to_b64(photo_bytes)
    user_text = caption if caption else "Посмотрите это фото и честно разберите, что тут хорошо, а что стоит исправить."
    with state_lock:
        histories.setdefault(chat_id, []).append({
            "author": "user",
            "text": user_text,
            "images": [{"label": "Фото от Иры", "b64": b64_img, "mime": "image/jpeg"}],
        })
        save_state()
    trigger_discussion(chat_id)


def queue_album_photo(chat_id: int, mg_id: str, message_id: int, file_id: str, caption: str):
    """Собирает все фото одного альбома и запускает обсуждение один раз."""
    with media_group_lock:
        group = media_groups.setdefault(
            mg_id,
            {"chat_id": chat_id, "items": [], "caption": "", "timer": None, "pending": 0},
        )
        group["pending"] += 1
        if caption and caption.strip():
            if group["caption"]:
                group["caption"] += "\n" + caption.strip()
            else:
                group["caption"] = caption.strip()
        if group["timer"]:
            group["timer"].cancel()
            group["timer"] = None

    photo_bytes = None
    try:
        photo_bytes = download_telegram_file(file_id)
    except Exception as e:
        print(f"[Album] Не удалось скачать фото из альбома: {short_err(e)}")

    with media_group_lock:
        group = media_groups.get(mg_id)
        if not group:
            return
        if photo_bytes:
            group["items"].append((message_id, photo_bytes))
        group["pending"] = max(0, group["pending"] - 1)
        if group["pending"] == 0:
            if group["timer"]:
                group["timer"].cancel()
            timer = threading.Timer(ALBUM_WAIT_SEC, flush_media_group, args=(mg_id,))
            timer.daemon = True
            group["timer"] = timer
            timer.start()


def flush_media_group(mg_id: str):
    with media_group_lock:
        group = media_groups.get(mg_id)
        if not group or group["pending"] > 0:
            return
        media_groups.pop(mg_id, None)

    chat_id = group["chat_id"]
    caption = group["caption"].strip()
    items = sorted(group["items"], key=lambda x: x[0])[:MAX_ALBUM_PHOTOS]
    if not items:
        return

    if len(items) == 1:
        process_photo_bytes(chat_id, items[0][1], caption)
        return

    if re.match(r"^/(art|арт|рисуй|nano|нано|банан)\b", caption, flags=re.IGNORECASE):
        bot.send_message(chat_id, "Перерисовка по референсу работает с одним фото — взяла первое из альбома.")
        process_photo_bytes(chat_id, items[0][1], caption)
        return

    total = len(items)
    last_photos[chat_id] = items[-1][1]

    images_payload = [
        {
            "label": f"Фото {idx} из {total}",
            "b64": compress_image_to_b64(img_bytes),
            "mime": "image/jpeg",
        }
        for idx, (_, img_bytes) in enumerate(items, start=1)
    ]

    base_note = f"[Ира прислала альбом из {total} фото по порядку: Фото 1 — Фото {total}]"
    if caption:
        user_text = f"{base_note}\n{caption}"
    else:
        user_text = (
            f"{base_note}\n"
            "Сравните все фото по номерам (Фото 1, Фото 2 и т.д.): честно разберите плюсы и минусы "
            "каждого варианта и скажите, какой лучше выбрать."
        )

    with state_lock:
        histories.setdefault(chat_id, []).append({
            "author": "user",
            "text": user_text,
            "images": images_payload,
        })
        save_state()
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
            safe_edit_error(chat_id, status.message_id, "Не удалось вытащить кадры из этого видео. Попробуй сохранить его в MP4.")
            return
    except Exception as e:
        safe_edit_error(chat_id, status.message_id, f"Ошибка при разборе видео:\n{short_err(e)}")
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
    with state_lock:
        histories.setdefault(chat_id, []).append({
            "author": "user",
            "text": user_text,
            "images": images_payload,
        })
        save_state()
    trigger_discussion(chat_id)


@bot.message_handler(content_types=["photo"])
def handle_photo(message):
    if not is_allowed(message.from_user.id):
        bot.send_message(message.chat.id, "Извини, это закрытый продакшн-штаб 🔒")
        return
    file_id = message.photo[-1].file_id
    if message.media_group_id:
        queue_album_photo(message.chat.id, message.media_group_id, message.message_id, file_id, message.caption)
        return
    photo_bytes = download_telegram_file(file_id)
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

    chat_id = message.chat.id
    doc = message.document
    mime = (doc.mime_type or "").lower()
    fname = (doc.file_name or "file").lower()

    if mime.startswith("image/"):
        if message.media_group_id:
            queue_album_photo(chat_id, message.media_group_id, message.message_id, doc.file_id, message.caption)
            return
        photo_bytes = download_telegram_file(doc.file_id)
        process_photo_bytes(chat_id, photo_bytes, message.caption)
        return

    if mime.startswith("video/"):
        process_video_file(chat_id, doc.file_id, doc.file_size, message.caption)
        return

    # Восстановление из бэкапа bot_state.json
    if fname.endswith(".json") and "bot_state" in fname:
        raw = download_telegram_file(doc.file_id)
        try:
            data = json.loads(raw.decode("utf-8"))
            with state_lock:
                for k, v in data.get("histories", {}).items():
                    histories[int(k)] = v
                for k, v in data.get("chat_modes", {}).items():
                    chat_modes[int(k)] = v
                for k, v in data.get("project_memos", {}).items():
                    project_memos[int(k)] = v
                for k, v in data.get("projects", {}).items():
                    projects[int(k)] = v
                for k, v in data.get("active_projects", {}).items():
                    active_projects[int(k)] = v
                for k, v in data.get("diaries", {}).items():
                    if isinstance(v, dict):
                        diaries[int(k)] = v
                    elif isinstance(v, str) and v.strip():
                        diaries[int(k)] = {GENERAL_DIARY_KEY: v.strip()}
                bump_history_gen(chat_id)
                save_state()
            proj_count = len(projects.get(chat_id, {}))
            diary_count = len(diaries.get(chat_id, {}))
            bot.send_message(
                chat_id,
                f"♻️ Бэкап восстановлен! Вернула сериалов на полку: {proj_count}, "
                f"дневников памяти: {diary_count}, плюс /memo и историю.",
                reply_markup=projects_keyboard(chat_id),
            )
            return
        except Exception as e:
            bot.send_message(chat_id, f"Не удалось прочитать файл бэкапа:\n{short_err(e)}")
            return

    if fname.endswith((".txt", ".md", ".json", ".csv", ".srt")):
        if doc.file_size and doc.file_size > 5 * 1024 * 1024:
            bot.send_message(chat_id, "Файл слишком большой — скинь текстовый файл до 5 МБ.")
            return
        raw = download_telegram_file(doc.file_id)
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            content = raw.decode("cp1251", errors="replace")

        caption = (message.caption or "").strip()

        # Если файл прислан с подписью /addproj Название — сохраняем его как карточку сериала
        if re.match(r"^/addproj\b", caption, flags=re.IGNORECASE):
            proj_name = re.sub(r"^/addproj(?:@\w+)?\s*", "", caption, flags=re.IGNORECASE).strip()
            if not proj_name:
                proj_name = os.path.splitext(doc.file_name or "Сериал")[0]
            with state_lock:
                projects.setdefault(chat_id, {})[proj_name] = content[:15000].strip()
                active_projects[chat_id] = proj_name
                save_state()
            send_formatted(
                chat_id,
                f"🎬 Сериал **«{proj_name}»** загружен из файла на полку и сразу включён!",
                reply_markup=projects_keyboard(chat_id),
            )
            return

        if len(content) > 15000:
            content = content[:15000] + "\n\n[...текст обрезан на 15 000 символах...]"

        user_caption = caption if caption else "Изучите этот файл и выскажите свои мысли."
        full_text = f"[Файл: {doc.file_name}]\n{content}\n\nКомментарий Иры: {user_caption}"
        with state_lock:
            histories.setdefault(chat_id, []).append({"author": "user", "text": full_text})
            save_state()
        trigger_discussion(chat_id)
        return

    bot.send_message(
        chat_id,
        "Я понимаю фото (по одному и альбомами), короткие видео (до 20 МБ), текстовые файлы (.txt, .md, .json, .srt) и бэкап bot_state.json.",
    )


@bot.message_handler(content_types=["text"])
def handle_text(message):
    if not is_allowed(message.from_user.id):
        bot.send_message(message.chat.id, "Извини, это закрытый продакшн-штаб 🔒")
        return

    chat_id = message.chat.id
    with state_lock:
        histories.setdefault(chat_id, []).append({"author": "user", "text": message.text})
        save_state()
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
            save_state()
            bot.send_message(
                chat_id,
                f"Переключили шляпу на: {MODES[new_mode]['title']} (контекст сохранён).",
            )
        return

    if data == "open_projects":
        current = active_projects.get(chat_id) or "Без сериала"
        bot.send_message(
            chat_id,
            f"📁 Полка сериалов (активен: {current}).\nДобавить новый: /addproj Название + описание с новой строки.",
            reply_markup=projects_keyboard(chat_id),
        )
        return

    if data.startswith("set_proj:"):
        val = data.split(":", 1)[1]
        if val == "none":
            active_projects[chat_id] = None
            save_state()
            bot.send_message(chat_id, "🚫 Переключились в режим без привязки к сериалу (подгружен общий дневник памяти).")
            return

        chat_projs = projects.get(chat_id, {})
        found = next((name for name in chat_projs.keys() if proj_hash(name) == val), None)
        if found:
            active_projects[chat_id] = found
            save_state()
            diary_len = len(get_diary_text(chat_id, found))
            diary_note = f" В авто-дневнике сериала: {diary_len} симв." if diary_len else ""
            bot.send_message(
                chat_id,
                f"🎬 Активный сериал теперь: «{found}».{diary_note}\n"
                "(Если начинаешь работу над ним с чистого листа, нажми /new — карточка и дневник сериала останутся активны.)",
            )
        else:
            bot.send_message(chat_id, "Этот сериал уже был удалён. Открой свежий список через /proj.")
        return

    if data == "open_diary":
        send_diary_view(chat_id)
        return

    if data == "diary_compress":
        run_manual_diary_compress(chat_id)
        return

    if data == "diary_clear":
        scope_label = get_diary_label(chat_id)
        set_diary_text(chat_id, "")
        bot.send_message(chat_id, f"🗑 Авто-дневник долгой памяти ({scope_label}) очищен.")
        return

    if data == "undo_1":
        removed, remaining = undo_user_turns(chat_id, 1)
        if removed == 0:
            bot.send_message(chat_id, "Память уже пустая — откатывать нечего.")
        else:
            bot.send_message(
                chat_id,
                f"↩️ Откатила последний ход (твоё сообщение и ответы коллег убраны из памяти).\n"
                f"Осталось твоих ходов в памяти: {remaining}.",
            )
        return

    if data == "reset":
        with state_lock:
            histories[chat_id] = []
            bump_history_gen(chat_id)
            save_state()
        active_proj = active_projects.get(chat_id)
        diary_len = len(get_diary_text(chat_id))
        kept_parts = []
        if active_proj:
            kept_parts.append(f"сериал «{active_proj}»")
        if diary_len:
            kept_parts.append("авто-дневник памяти")
        note = f" ({' и '.join(kept_parts)} остались на месте)" if kept_parts else ""
        bot.send_message(chat_id, f"🧹 Тема закрыта, текущий диалог очищен{note}! Кидай новую задачу.")
        return

    if data in ("draw_gpt", "draw_last", "draw_nano"):
        engine = "nano" if data == "draw_nano" else "gpt"
        info = IMAGE_ENGINES[engine]
        icon = info["icon"]
        label = info["label"]
        cmd_hint = "/nano" if engine == "nano" else "/art"

        prompt = extract_last_prompt(chat_id)
        if not prompt:
            bot.send_message(
                chat_id,
                f"В чате пока нет готового промпта в блоке кода. Попроси коллег написать промпт "
                f"или отправь команду {cmd_hint} и описание картинки.",
            )
            return
        first_model = info["models"][0].split("/")[-1]
        status = bot.send_message(chat_id, f"{icon} Отправляю последний промпт в {label} ({first_model})...")
        try:
            img_bytes, used_model = generate_image_with_fallback(
                prompt, engine=engine, chat_id=chat_id, status_id=status.message_id
            )
            safe_delete(chat_id, status.message_id)
            send_photo_bytes(
                chat_id,
                img_bytes,
                caption=f"{icon} Сгенерировано по последнему промпту ({used_model})",
                reply_markup=main_keyboard(chat_id),
            )
        except Exception as e:
            safe_edit_error(chat_id, status.message_id, f"Не удалось сгенерировать картинку:\n{short_err(e)}")
        return

    if data == "voice_last":
        history = histories.get(chat_id, [])
        recent = []
        for item in reversed(history):
            if item.get("author") == "user":
                break
            recent.append(item)
            if len(recent) >= 2:
                break
        if not recent:
            bot.send_message(chat_id, "Пока нет свежих ответов Gemini или GPT для озвучки.")
            return

        recent.reverse()
        status = bot.send_message(chat_id, "🔊 Озвучиваю последний раунд в ElevenLabs...")
        errors = []
        for item in recent:
            author = item["author"]
            voices = GEMINI_VOICES if author == "gemini" else GPT_VOICES
            speaker_title = "Gemini" if author == "gemini" else "GPT"
            try:
                audio_bytes, used_model = synthesize_speech_with_fallback(item["text"], voices)
                buf = io.BytesIO(audio_bytes)
                buf.name = f"{author}.mp3"
                bot.send_audio(
                    chat_id,
                    buf,
                    performer=speaker_title,
                    title=f"Ответ {speaker_title} ({used_model})",
                )
            except Exception as e:
                errors.append(f"{speaker_title}: {short_err(e, 180)}")

        safe_delete(chat_id, status.message_id)
        if errors:
            bot.send_message(chat_id, "Часть озвучки не прошла:\n" + "\n".join(errors))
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
            safe_edit_error(chat_id, status.message_id, f"Ошибка при сборке итога:\n{short_err(e)}")
            return
        safe_delete(chat_id, status.message_id)

        with state_lock:
            histories[chat_id].append({"author": "gpt", "text": final_reply})
            save_state()
        send_formatted(
            chat_id,
            f"🤝 **Общее решение консилиума** (`{used}`):\n\n{final_reply}",
            reply_markup=main_keyboard(chat_id),
        )
        maybe_schedule_diary_compression(chat_id)


if __name__ == "__main__":
    load_state()
    print("Продакшн-штаб запущен!")
    bot.infinity_polling(timeout=30, long_polling_timeout=30, skip_pending=True)
