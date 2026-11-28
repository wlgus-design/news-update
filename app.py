import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import markdown
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from google import genai
from google.genai import types

load_dotenv(override=True)
api_key = (os.getenv("GEMINI_API_KEY") or "").strip()

if api_key:
    masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else "(길이가 짧음)"
else:
    masked_key = "(없음 - .env 확인 필요)"
print(f"[로드된 GEMINI_API_KEY]: {masked_key}")

# 속도 개선: 응답 대기 상한(ms)을 두어 무한 대기를 막는다
client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=20000))

# 같은 키워드+어조는 10분간 결과 재사용 (두 번째부터 즉시 응답)
CACHE_TTL = 600
_summary_cache = {}

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'kyonggi_news_secret_key')  # 배포 시 환경변수 SECRET_KEY 로 교체

def init_db():
    conn = sqlite3.connect('news_service.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            pw TEXT NOT NULL
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS search_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            keyword TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

init_db()

def seed_demo_user():
    """무료 배포 환경은 재시작 시 DB가 초기화되므로, 환경변수로 데모 계정을 자동 생성한다."""
    uid, upw = os.getenv("SEED_USER"), os.getenv("SEED_PW")
    if not (uid and upw):
        return
    conn = sqlite3.connect('news_service.db')
    conn.execute('INSERT OR IGNORE INTO users (id, pw) VALUES (?, ?)', (uid, upw))
    conn.commit()
    conn.close()

seed_demo_user()

def get_google_news(keyword):
    encoded_keyword = urllib.parse.quote(keyword)
    url = f"https://news.google.com/rss/search?q={encoded_keyword}&hl=ko&gl=KR&ceid=KR:ko"
    news_list = []

    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=3) as response:
            xml_data = response.read()

        root = ET.fromstring(xml_data)
        items = root.findall('.//item')[:3]

        for item in items:
            title = item.find('title').text if item.find('title') is not None else "제목 없음"
            link = item.find('link').text if item.find('link') is not None else "#"
            pub_date = item.find('pubDate').text if item.find('pubDate') is not None else ""

            description_elem = item.find('description')
            raw_desc = description_elem.text if description_elem is not None else ""
            clean_desc = BeautifulSoup(raw_desc, 'html.parser').get_text() if raw_desc else "내용 없음"

            news_list.append({
                'title': title,
                'content': clean_desc,
                'description': f"배포일시: {pub_date}",
                'link': link
            })
        if news_list:
            return news_list
    except Exception as e:
        print(f"[RSS 크롤링 실패 - 예비 데이터 사용]: {e}")

    return [
        {
            'title': f"[{keyword}] 관련 최신 동향 및 산업계 반응",
            'content': f"최근 {keyword} 분야에서 주요 변화와 정책·시장 논의가 이어지며 관련 업계의 관심이 높아지고 있습니다.",
            'description': "배포일시: 예비 데이터",
            'link': "https://news.google.com"
        },
        {
            'title': f"{keyword} 이슈 확산 속 주요 쟁점과 전망",
            'content': f"전문가들은 {keyword} 관련 단기 변동성과 중장기 방향성을 함께 살펴볼 필요가 있다고 분석합니다.",
            'description': "배포일시: 예비 데이터",
            'link': "https://news.google.com"
        },
        {
            'title': f"시장에서 주목하는 '{keyword}' 핵심 포인트",
            'content': f"{keyword} 관련 대응 전략과 후속 조치 여부가 향후 흐름을 가를 주요 변수로 꼽힙니다.",
            'description': "배포일시: 예비 데이터",
            'link': "https://news.google.com"
        }
    ]

# 로그로 확인된, 이 API 키에서 쓸 수 있는 모델. 가볍고 덜 붐비는 lite를 앞에 둔다.
_env_model = os.getenv("GEMINI_MODEL")
MODEL_PREFERENCE = ([_env_model] if _env_model else []) + [
    "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash",
    "gemini-3.5-flash", "gemini-3.7-flash", "gemini-3.8-flash", "gemini-2.5-flash-lite",
]
_last_good = None          # 마지막으로 성공한 모델은 다음 요청에서 가장 먼저 시도
_cooldown = {}             # 503/504가 난 모델은 60초간 건너뜀
_no_thinking_cfg = set()   # thinking 설정을 거부한 모델 기억

OVERLOAD_KEYS = ("500", "503", "504", "UNAVAILABLE", "DEADLINE", "INTERNAL", "overloaded", "timed out", "timeout")

def _make_config(model, max_tokens):
    kwargs = dict(max_output_tokens=max_tokens, temperature=0.4)
    if model not in _no_thinking_cfg and "gemini-3" in model:
        try:
            kwargs['thinking_config'] = types.ThinkingConfig(thinking_level="low")
        except Exception as e:
            print(f"[thinking 설정 미지원 SDK - 생략]: {e}")
    return types.GenerateContentConfig(**kwargs)

def _ordered_models():
    now = time.time()
    order = list(dict.fromkeys(MODEL_PREFERENCE))
    if _last_good in order:
        order.remove(_last_good)
        order.insert(0, _last_good)
    ready = [m for m in order if _cooldown.get(m, 0) <= now]
    return ready or order   # 전부 쿨다운이면 그냥 전체 시도

def generate_with_retry(prompt, max_retries=5, delay=0.5, max_tokens=2048):
    """서버 혼잡 대비: 모델을 바꿔가며 시도하고, 실패한 모델은 잠시 건너뛴다."""
    global _last_good
    last_error = None
    models = _ordered_models()
    attempt = 0
    idx = 0
    while attempt < max_retries and idx < len(models):
        model = models[idx]
        start = time.time()
        try:
            response = client.models.generate_content(
                model=model, contents=prompt, config=_make_config(model, max_tokens))
            print(f"[Gemini 성공] model={model} {time.time()-start:.1f}초 (시도 {attempt+1})")
            _last_good = model
            return response.text
        except Exception as e:
            last_error = e
            err = str(e)
            print(f"[Gemini 시도 {attempt+1}/{max_retries} model={model} {time.time()-start:.1f}초 실패]: {err[:160]}")
            if "429" in err or "RESOURCE_EXHAUSTED" in err:
                break
            if "thinking" in err.lower() and model not in _no_thinking_cfg:
                _no_thinking_cfg.add(model)   # 같은 모델을 설정 없이 즉시 재시도 (시도 횟수 차감 없음)
                continue
            attempt += 1
            if any(k in err for k in OVERLOAD_KEYS):
                _cooldown[model] = time.time() + 60
            idx += 1
            time.sleep(delay)
    raise last_error

def build_fallback_md(keyword, news):
    """Gemini 실패 시에도 실제 기사 내용을 바탕으로 요약 형식을 만들어 보여준다."""
    def clip(t, n):
        t = (t or "").strip().replace("\n", " ")
        return t if len(t) <= n else t[:n] + "…"
    issues = "\n".join(f"- **{clip(n['title'], 60)}** — {clip(n['content'], 110)}" for n in news)
    lines = "\n".join(f"{i}. {clip(n['title'], 70)}" for i, n in enumerate(news[:3], 1))
    return f"""### 1) 주요 이슈 분석
'{keyword}' 관련 최신 기사 {len(news)}건의 핵심 내용입니다.
{issues}

### 2) 핵심 3줄 요약
{lines}

### 3) 전체적인 트렌드 및 향후 전망
위 기사들을 종합하면 '{keyword}' 분야의 흐름을 확인할 수 있습니다. (현재 Gemini 서버 혼잡으로 AI 분석 대신 기사 기반 요약을 표시합니다. 잠시 후 다시 검색하면 AI 심층 분석이 표시됩니다.)"""

def clean_plain(text):
    """마크다운 기호를 걷어낸 읽기 쉬운 순수 텍스트 (줄바꿈 유지)."""
    t = re.sub(r'^\s*#{1,6}\s*', '', text, flags=re.M)
    t = re.sub(r'\*\*(.+?)\*\*', r'\1', t)
    t = re.sub(r'^\s*[\*\-]\s+', '• ', t, flags=re.M)
    return re.sub(r'\n{3,}', '\n\n', t).strip()

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        uid = request.form.get('username')
        upw = request.form.get('password')

        conn = sqlite3.connect('news_service.db')
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM users WHERE id = ? AND pw = ?', (uid, upw))
        user = cursor.fetchone()
        conn.close()

        if user:
            session['user_id'] = uid
            return redirect(url_for('index'))
        else:
            error = "아이디 또는 비밀번호가 잘못되었습니다."
    return render_template('login.html', error=error)

@app.route('/register', methods=['GET', 'POST'])
def register():
    error = None
    if request.method == 'POST':
        uid = request.form.get('username')
        upw = request.form.get('password')

        conn = sqlite3.connect('news_service.db')
        cursor = conn.cursor()
        try:
            cursor.execute('INSERT INTO users (id, pw) VALUES (?, ?)', (uid, upw))
            conn.commit()
            conn.close()
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            error = "이미 존재하는 아이디입니다."
            conn.close()
    return render_template('register.html', error=error)

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    return redirect(url_for('login'))

@app.route('/')
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_id = session['user_id']
    conn = sqlite3.connect('news_service.db')
    cursor = conn.cursor()

    cursor.execute('''
        SELECT keyword, COUNT(*) as cnt 
        FROM search_history 
        WHERE user_id = ? 
        GROUP BY keyword 
        ORDER BY cnt DESC LIMIT 1
    ''', (user_id,))
    top_search = cursor.fetchone()

    cursor.execute('''
        SELECT DISTINCT keyword 
        FROM search_history 
        WHERE user_id = ? 
        ORDER BY timestamp DESC LIMIT 5
    ''', (user_id,))
    recent_searches = [row[0] for row in cursor.fetchall()]

    cursor.execute('''
        SELECT keyword, COUNT(*) as cnt 
        FROM search_history 
        GROUP BY keyword 
        ORDER BY cnt DESC LIMIT 5
    ''')
    popular_searches = [row[0] for row in cursor.fetchall()]
    conn.close()

    if top_search:
        fav_keyword = top_search[0]
        rec_map = {
            '경제': '부동산 및 물가 안정',
            '인공지능': '로봇공학 및 반도체 산업',
            '뷰티': '친환경 화장품 및 패션 트렌드',
            '영화': 'OTT 오리지널 콘텐츠 시장'
        }
        rec_topic = rec_map.get(fav_keyword, '최신 시사 상식 및 글로벌 이슈')
        recommendation = {'fav': fav_keyword, 'topic': rec_topic}
    else:
        recommendation = {'fav': '기본 관심사', 'topic': '인공지능 기술 동향'}

    return render_template('index.html', user_id=user_id, recommendation=recommendation, recent_searches=recent_searches, popular_searches=popular_searches)

@app.route('/result', methods=['POST'])
def result():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    keyword = request.form.get('keyword') or request.form.get('category')
    tone = request.form.get('tone', 'general')

    if not keyword:
        return redirect(url_for('index'))

    user_id = session['user_id']
    conn = sqlite3.connect('news_service.db')
    cursor = conn.cursor()
    cursor.execute('INSERT INTO search_history (user_id, keyword) VALUES (?, ?)', (user_id, keyword))
    conn.commit()
    conn.close()

    matched_news = get_google_news(keyword)
    summary_html = ""

    news_texts = "\n\n".join([f"제목: {n['title']}\n내용 요약: {n['content'][:300]}" for n in matched_news])

    tone_instructions = {
        'general': '표준적이고 객관적인 뉴스 분석 어조로 정리해 주세요.',
        'student': '대학생 리포트처럼 논리적이고 정돈된 학술적 어조로 작성해 주세요.',
        'expert': '날카롭고 전문적인 경제/시사 전문가의 시각으로 분석해 주세요.',
        'kids': '초등학생도 이해하기 쉽도록 아주 친근하고 쉬운 단어로 요약해 주세요.'
    }
    tone_desc = tone_instructions.get(tone, tone_instructions['general'])

    prompt = f"""다음은 실시간 뉴스 '{keyword}' 관련 주요 기사 내용입니다. [{tone_desc}] 
이 내용을 바탕으로 아래 3가지 목차를 포함해 간결하게(전체 600자 이내) 정리해 주세요:
1) 주요 이슈 분석
2) 핵심 3줄 요약
3) 전체적인 트렌드 및 향후 전망

[뉴스 본문 데이터]
{news_texts}"""

    cache_key = (keyword, tone)
    cached = _summary_cache.get(cache_key)
    try:
        if cached and time.time() - cached[0] < CACHE_TTL:
            summary_html = cached[1]
        else:
            generated_text = generate_with_retry(prompt, max_retries=5)
            summary_html = markdown.markdown(generated_text)
            _summary_cache[cache_key] = (time.time(), summary_html)
    except Exception as e:
        print(f"[Gemini 요약 최종 실패]: {e}")
        err_msg = str(e)
        if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
            summary_html = "<div class='alert alert-warning'><strong>무료 일일 요청 한도 초과(429):</strong> 현재 API 키의 일일 할당량이 모두 소진되었습니다.</div>"
        elif any(k in err_msg for k in OVERLOAD_KEYS):
            fallback_md = build_fallback_md(keyword, matched_news)
            summary_html = markdown.markdown(fallback_md)
        else:
            summary_html = f"<div class='alert alert-danger'><strong>Gemini API 호출 실패:</strong> {e}</div>"

    return render_template('result.html', summary=summary_html, category=keyword, news_list=matched_news)

@app.route('/chat', methods=['POST'])
def chat():
    if 'user_id' not in session:
        return jsonify({'answer': '로그인이 만료되었습니다.'}), 401

    data = request.get_json()
    user_question = data.get('question')
    news_context = (data.get('context') or "")[:1500]  # 너무 긴 본문은 응답 지연의 원인이 되므로 제한
    print(f"[챗봇 요청] 질문 {len(user_question or '')}자 / 컨텍스트 {len(news_context)}자")

    if not user_question:
        return jsonify({'answer': '질문을 입력해 주세요.'}), 400

    prompt = f"""당신은 뉴스 분석 어시스턴트입니다. 아래 뉴스 내용을 참고하되, 직접적인 해답이 없으면 일반적인 배경지식을 함께 활용해 답변하세요.

[답변 형식 규칙 - 반드시 지킬 것]
- 전체 300자 이내, 최대 4줄로 짧게 답한다. 서론·맺음말·사과는 쓰지 않는다.
- 첫 줄에 **핵심 결론**을 한 문장으로 쓴다.
- 이어서 핵심 포인트를 2~3개, 각각 이모지로 시작하는 한 줄로 쓴다. (예: 📌 ... / 💡 ... / ⚠️ ...)
- 중요한 단어는 **굵게** 표시한다. 제목(#)·표·긴 문단은 쓰지 않는다.

[참고 뉴스 내용]
{news_context}

[사용자 질문]
{user_question}"""

    try:
        answer = generate_with_retry(prompt, max_retries=5, max_tokens=1200)
    except Exception as e:
        print(f"[챗봇 최종 실패]: {e}")
        err_msg = str(e)
        if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
            answer = "현재 Gemini API 무료 일일 요청 한도가 초과되어 답변할 수 없습니다."
        elif any(k in err_msg for k in OVERLOAD_KEYS):
            answer = f"현재 Gemini 모델 서버 응답이 지연되고 있습니다. 잠시 뒤 다시 보내주세요. (오류: {err_msg[:80]})"
        else:
            answer = f"[에러 발생] {e}"

    # answer: 기호 제거한 순수 텍스트(기존 화면 호환) / answer_html: 굵게·줄바꿈이 적용된 HTML
    return jsonify({
        'answer': clean_plain(answer),
        'answer_html': markdown.markdown(answer, extensions=['nl2br']),
    })

if __name__ == '__main__':
    app.run(debug=os.getenv('FLASK_DEBUG') == '1')