"""
阿拉丁 · AI 创作
=================
T2I: 通义万相 t2i-turbo (¥0.04/次)
I2I: 通义万相 imageedit (风格迁移)
T2V: prunaai/p-video (Replicate, ~$0.01/次)
IVoice: 静态图 + Edge TTS 配音 → MP4 幻灯片 (免费!)
Copy: LLM 文案生成 (文生文 / 图生文 / 视频生文)
"""

import asyncio as _asyncio
import base64
import json
import os
import re
import subprocess
import tempfile
import threading
import time as _time
import uuid
from io import BytesIO
from pathlib import Path

import dashscope
import edge_tts
import httpx
import replicate
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

load_dotenv()
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY", "")
from dashscope import Generation, ImageSynthesis, MultiModalConversation

BASE_DIR = Path(__file__).resolve().parent

# ---- LLM Config ----
_llm_api_key = os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY", "")
_llm_model = os.getenv("LLM_MODEL", "qwen-plus")
_vision_model = os.getenv("VISION_MODEL", "qwen-vl-plus")
_llm_ok = bool(_llm_api_key)

# ---- Styles ----
with open(BASE_DIR / "styles.json", encoding="utf-8") as f:
    STYLES_DATA = json.load(f)
IMG_STYLES = STYLES_DATA["image_styles"]
VID_STYLES = STYLES_DATA["video_styles"]
VOICE_STYLES = STYLES_DATA["voice_styles"]
COPY_STYLES = STYLES_DATA.get("copy_styles", [])
IMG_MAP = {s["id"]: s for s in IMG_STYLES}
VID_MAP = {s["id"]: s for s in VID_STYLES}
VOICE_MAP = {s["id"]: s for s in VOICE_STYLES}
COPY_MAP = {s["id"]: s for s in COPY_STYLES}

app = FastAPI(title="阿拉丁", version="13.0.0")

T2I_MODEL = "wanx2.1-t2i-turbo"
I2I_MODEL = "wanx2.1-imageedit"
T2V_MODEL = "prunaai/p-video"

_tasks: dict[str, dict] = {}


# ============================================================
# Helpers
# ============================================================
def _to_size(ar: str) -> str:
    MAP = {"16:9":"1280*720","9:16":"720*1280","4:3":"1152*864","3:4":"864*1152"}
    if ar in MAP: return MAP[ar]
    if '*' in ar: return ar
    return "1024*1024"


def _has_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        return True
    except:
        try:
            subprocess.run(["apt-get", "update", "-qq"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
            subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            return True
        except:
            return False


def _extract_keyframes(video_path: str, num_frames: int = 4) -> list[bytes]:
    """Extract evenly-spaced keyframes from video using ffmpeg."""
    frames = []
    with tempfile.TemporaryDirectory() as tmpdir:
        out_pattern = os.path.join(tmpdir, "frame_%d.jpg")
        # Get video duration
        probe = subprocess.run([
            "ffmpeg", "-i", video_path, "-f", "null", "-"
        ], stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, timeout=30)
        stderr = probe.stderr.decode("utf-8", errors="ignore")
        dur_match = re.search(r"Duration: (\d+):(\d+):(\d+)\.(\d+)", stderr)
        if not dur_match:
            return frames
        total_sec = int(dur_match.group(1))*3600 + int(dur_match.group(2))*60 + int(dur_match.group(3))
        if total_sec < 1:
            total_sec = 1

        interval = max(1, total_sec // num_frames)
        for i in range(num_frames):
            t = min(i * interval, total_sec - 1)
            out_path = os.path.join(tmpdir, f"frame_{i}.jpg")
            subprocess.run([
                "ffmpeg", "-y", "-ss", str(t), "-i", video_path,
                "-vframes", "1", "-q:v", "2", out_path,
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            if os.path.exists(out_path):
                with open(out_path, "rb") as f:
                    frames.append(f.read())
    return frames


# ============================================================
# Workers — Image
# ============================================================
def _t2i(tid: str, prompt: str, size: str):
    """文生图：通义万相"""
    try:
        r = ImageSynthesis.call(model=T2I_MODEL, prompt=prompt, n=1, size=size)
        if r.status_code != 200 or not r.output or not r.output.results:
            raise RuntimeError(str(r.message or "T2I error"))
        _tasks[tid] = {"status": "done", "image": httpx.get(r.output.results[0].url, timeout=60).content}
    except Exception as e:
        _tasks[tid] = {"status": "failed", "error": str(e)[:200]}


def _i2i(tid: str, prompt: str, image_b64: str, size: str):
    """图生图：通义万相 imageedit — 风格迁移"""
    try:
        data_uri = f"data:image/png;base64,{image_b64}"
        r = ImageSynthesis.call(
            model=I2I_MODEL, prompt=prompt,
            base_image_url=data_uri, function="stylization_all",
            n=1, size=size,
        )
        task_id = getattr(r.output, "task_id", None)
        if not task_id:
            # Sync fallback
            if r.output and r.output.results:
                _tasks[tid] = {"status": "done", "image": httpx.get(r.output.results[0].url, timeout=60).content}
                return
            raise RuntimeError(str(r.message or "I2I error"))

        for _ in range(45):
            s = getattr(r.output, "task_status", "")
            if s == "SUCCEEDED" and r.output.results:
                _tasks[tid] = {"status": "done", "image": httpx.get(r.output.results[0].url, timeout=60).content}
                return
            if s == "FAILED":
                raise RuntimeError(f"I2I failed: {getattr(r.output, 'message', 'unknown')}")
            _time.sleep(2)
            r = ImageSynthesis.fetch(task_id, model=I2I_MODEL)
        raise RuntimeError("I2I timeout")
    except Exception as e:
        _tasks[tid] = {"status": "failed", "error": str(e)[:200]}


# ============================================================
# Workers — Video
# ============================================================
def _t2v(tid: str, prompt: str, video_aspect: str, voice_id: str, duration_sec: int, voice_script: str):
    """文生视频：prunaai/p-video"""
    try:
        aspect = video_aspect if video_aspect else "9:16"
        voice_info = VOICE_MAP.get(voice_id, {})
        voice_tag = voice_info.get("tag", "")

        audio_file = None
        tts_text = voice_script.strip()
        if tts_text and voice_tag:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                raw_audio = f.name
            async def gen(): await edge_tts.Communicate(tts_text, voice_tag).save(raw_audio)
            _asyncio.run(gen())
            with open(raw_audio, "rb") as f:
                data = f.read()
            target_bytes = duration_sec * 16000
            if len(data) > target_bytes:
                data = data[:target_bytes]
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                audio_file = f.name
                f.write(data)
            try: os.remove(raw_audio)
            except: pass

        inp = {"prompt": prompt, "aspect_ratio": aspect, "fps": 24}
        if audio_file and os.path.exists(audio_file):
            inp["audio"] = open(audio_file, "rb")
        else:
            inp["duration"] = duration_sec

        for attempt in range(3):
            try:
                out = replicate.run(T2V_MODEL, input=inp)
                break
            except replicate.exceptions.ReplicateError as e:
                if "429" in str(e) and attempt < 2:
                    _time.sleep((attempt + 1) * 5)
                    continue
                raise
        url = out.url if hasattr(out, "url") else (out[0].url if hasattr(out[0], "url") else out[0])
        _tasks[tid] = {"status": "done", "video": httpx.get(str(url), timeout=120).content}
        if audio_file and os.path.exists(audio_file):
            try: os.remove(audio_file)
            except: pass
    except Exception as e:
        _tasks[tid] = {"status": "failed", "error": str(e)[:200]}


def _ivoice(tid: str, prompt: str, size: str, voice_id: str, voice_script: str):
    """图生视频/图文配音：T2I生成图片 + Edge TTS配音 → ffmpeg合成MP4"""
    try:
        # Step 1: T2I
        r = ImageSynthesis.call(model=T2I_MODEL, prompt=prompt, n=1, size=size)
        if r.status_code != 200 or not r.output or not r.output.results:
            raise RuntimeError(str(r.message or "T2I error"))
        img_data = httpx.get(r.output.results[0].url, timeout=60).content

        # Step 2: TTS
        voice_info = VOICE_MAP.get(voice_id, {})
        voice_tag = voice_info.get("tag", "zh-CN-YunyangNeural")
        tts_text = voice_script.strip() or prompt

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            audio_path = f.name
        async def gen(): await edge_tts.Communicate(tts_text, voice_tag).save(audio_path)
        _asyncio.run(gen())

        # Step 3: Combine
        if not _has_ffmpeg():
            _tasks[tid] = {"status": "done", "image": img_data}
            try: os.remove(audio_path)
            except: pass
            return

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            img_path = f.name
            f.write(img_data)

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            out_path = f.name

        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-i", img_path, "-i", audio_path,
            "-c:v", "libx264", "-tune", "stillimage", "-c:a", "aac", "-b:a", "128k",
            "-pix_fmt", "yuv420p", "-shortest", "-movflags", "+faststart",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            out_path,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)

        with open(out_path, "rb") as f:
            video_data = f.read()

        _tasks[tid] = {"status": "done", "video": video_data}

        for p in [img_path, audio_path, out_path]:
            try: os.remove(p)
            except: pass
    except Exception as e:
        _tasks[tid] = {"status": "failed", "error": str(e)[:200]}


# ============================================================
# Workers — Copy (文案)
# ============================================================
def _llm_chat(messages: list, temperature: float = 0.7, max_tokens: int = 1200, model: str = None) -> str:
    """Call LLM via DashScope Generation API."""
    if not _llm_ok:
        raise RuntimeError("未配置 LLM API Key。请设置 LLM_API_KEY 或 DASHSCOPE_API_KEY 环境变量。")
    model = model or _llm_model
    r = Generation.call(
        model=model, messages=messages,
        temperature=temperature, max_tokens=max_tokens,
        result_format="message",
    )
    if r.status_code != 200:
        raise RuntimeError(f"LLM error: {r.message or r.code}")
    return r.output.choices[0].message.content.strip()


def _text2text(tid: str, scenario: str, answers: dict, free_text: str, style_id: str):
    """文生文：意图引导 → LLM 生成指定风格文案"""
    try:
        style_info = COPY_MAP.get(style_id, COPY_STYLES[0] if COPY_STYLES else {})
        style_prompt = style_info.get("tag", "")
        temperature = style_info.get("temperature", 0.7)

        # Build prompt from scenario + answers
        if scenario == "自由发挥":
            user_content = f"用户的想法：{free_text}"
        else:
            parts = [f"使用场景：{scenario}"]
            for q, a in answers.items():
                if a and a.strip():
                    # Extract label from question emoji format
                    label = q.split("？")[0].split("?")[0] if "？" in q or "?" in q else q
                    parts.append(f"{label}：{a}")
            user_content = "\n".join(parts)

        system_prompt = f"""你是一个专业的文案创作助手。请根据用户提供的信息，生成一段高质量的文案。

风格要求：{style_prompt}

要求：
1. 严格遵循风格要求
2. 文案要有创意和感染力
3. 如果是营销类，要有明确的行动号召或记忆点
4. 控制在200-500字之间
5. 只输出文案内容，不要有任何说明或前缀"""

        result = _llm_chat([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ], temperature=temperature, max_tokens=1200)

        _tasks[tid] = {"status": "done", "text": result, "style": style_id}
    except Exception as e:
        _tasks[tid] = {"status": "failed", "error": str(e)[:200]}


def _call_vision(system_prompt: str, user_content: list, temperature: float = 0.7, max_tokens: int = 1200) -> str:
    """Call DashScope MultiModalConversation and return text result."""
    if not _llm_ok:
        raise RuntimeError("未配置 LLM API Key。请设置 LLM_API_KEY 或 DASHSCOPE_API_KEY 环境变量。")
    r = MultiModalConversation.call(
        model=_vision_model,
        messages=[{"role": "system", "content": [{"text": system_prompt}]},
                   {"role": "user", "content": user_content}],
        temperature=temperature, max_tokens=max_tokens,
    )
    if r.status_code != 200:
        raise RuntimeError(f"Vision error: {r.message or r.code}")
    # MultiModalConversation returns content as list of dicts
    out = r.output.choices[0].message.content
    if isinstance(out, list):
        out = "".join(item.get("text", "") for item in out if isinstance(item, dict))
    return out.strip()


def _img2text(tid: str, image_b64: str, purpose: str, style_id: str):
    """图生文：多模态视觉理解 → 生成文案"""
    try:
        style_info = COPY_MAP.get(style_id, COPY_STYLES[0] if COPY_STYLES else {})
        style_prompt = style_info.get("tag", "")
        temperature = style_info.get("temperature", 0.7)

        purpose_map = {
            "描述图片内容": "请客观、详细地描述这张图片的内容，包括人物、场景、色彩、构图和氛围。",
            "创作小故事": "请根据这张图片创作一个引人入胜的小故事，要有情节和情感。",
            "产品营销文案": "假设这张图片展示了一个产品，请为此写一段有吸引力的营销文案，突出卖点。",
            "朋友圈/小红书配文": "请为这张图片写一段适合社交媒体（朋友圈/小红书）发布的配文，要有网感和态度。",
            "诗歌/散文": "请根据这张图片的意境，写一首短诗或一段优美的散文。",
        }

        vision_prompt = purpose_map.get(purpose, purpose_map["描述图片内容"])

        result = _call_vision(
            system_prompt=f"你是一个专业的文案创作助手。{style_prompt}",
            user_content=[
                {"text": f"{vision_prompt}\n\n请用以下风格创作：{style_prompt}\n只输出文案内容，不要有任何前缀说明。"},
                {"image": f"data:image/jpeg;base64,{image_b64}"},
            ],
            temperature=temperature, max_tokens=1200,
        )

        _tasks[tid] = {"status": "done", "text": result, "style": style_id}
    except Exception as e:
        _tasks[tid] = {"status": "failed", "error": str(e)[:200]}


def _video2text(tid: str, video_data: bytes, purpose: str, style_id: str):
    """视频生文：提取关键帧 → 多模态理解 → 生成文案"""
    try:
        style_info = COPY_MAP.get(style_id, COPY_STYLES[0] if COPY_STYLES else {})
        style_prompt = style_info.get("tag", "")
        temperature = style_info.get("temperature", 0.7)

        # Save video to temp file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            video_path = f.name
            f.write(video_data)

        # Extract keyframes
        frames = _extract_keyframes(video_path, num_frames=4)
        try: os.remove(video_path)
        except: pass

        if not frames:
            raise RuntimeError("无法从视频中提取关键帧，请确认视频格式正确。")

        purpose_map = {
            "概括视频内容": "请概括这个视频的内容，写出一个精彩的视频简介。",
            "感人小故事": "请根据这个视频的内容，创作一个感人的小故事。",
            "解说词": "请为这个视频写一段富有感染力的解说词。",
            "提炼主题思想": "请提炼这个视频的核心主题和思想。",
            "心情文字": "请根据这个视频的氛围，写一段心情文字。",
        }

        vision_prompt = purpose_map.get(purpose, purpose_map["概括视频内容"])

        # Build DashScope-format multimodal content
        user_content = [
            {"text": f"""以下是从一个视频中提取的{len(frames)}个关键帧（按时间顺序）。
请综合分析这些帧，理解视频的主题、氛围和内容变化。

{vision_prompt}

风格要求：{style_prompt}

只输出文案内容，不要有任何前缀说明。"""},
        ]
        for frame_bytes in frames:
            frame_b64 = base64.b64encode(frame_bytes).decode("utf-8")
            user_content.append({"image": f"data:image/jpeg;base64,{frame_b64}"})

        result = _call_vision(
            system_prompt=f"你是一个专业的视频文案创作助手。{style_prompt}",
            user_content=user_content,
            temperature=temperature, max_tokens=1200,
        )

        _tasks[tid] = {"status": "done", "text": result, "style": style_id}
    except Exception as e:
        _tasks[tid] = {"status": "failed", "error": str(e)[:200]}


def _multi_style_copy(tid: str, base_content: str):
    """对已有文案生成多种风格变体"""
    try:
        styles_result = {}
        for s in COPY_STYLES:
            try:
                style_prompt = s["tag"]
                result = _llm_chat([
                    {"role": "system", "content": f"你是一个文案改写助手。请将以下文案用指定风格改写。风格：{style_prompt}\n只输出改写后的文案，不要说明。"},
                    {"role": "user", "content": base_content},
                ], temperature=s.get("temperature", 0.7), max_tokens=800)
                styles_result[s["name"]] = result
            except:
                styles_result[s["name"]] = f"[生成失败] {base_content[:100]}..."
        _tasks[tid] = {"status": "done", "multi_text": styles_result}
    except Exception as e:
        _tasks[tid] = {"status": "failed", "error": str(e)[:200]}


# ============================================================
# Routes
# ============================================================
@app.get("/")
def index():
    p = BASE_DIR / "index.html"
    return HTMLResponse(p.read_text("utf-8"), headers={"Cache-Control": "no-store,max-age=0"}) if p.exists() else HTMLResponse("404", 404)


@app.get("/styles")
def styles(mode: str = "image"):
    if mode == "voice":
        return {"styles": [{"id": v["id"], "name": v["name"], "desc": v.get("desc",""), "icon": v.get("icon","")} for v in VOICE_STYLES]}
    if mode == "copy":
        return {"styles": [{"id": s["id"], "name": s["name"], "icon": s.get("icon",""), "temperature": s.get("temperature", 0.7)} for s in COPY_STYLES]}
    src = VID_STYLES if mode == "video" else IMG_STYLES
    return {"styles": [{"id": s["id"], "name": s["name"], "icon": s.get("icon",""), "thumb_url": s.get("thumb_url",""), "tag": s.get("tag","")} for s in src]}


@app.post("/generate")
async def generate(
    prompt: str = Form(""),
    style_id: str = Form(...),
    mode: str = Form("text"),
    aspect: str = Form("1024*1024"),
    video_aspect: str = Form("portrait"),
    video_duration: int = Form(5, ge=5, le=20),
    voice_id: str = Form("vn_yunyang"),
    voice_script: str = Form(""),
    strength: int = Form(50, ge=10, le=90),
    file: UploadFile = File(None),
):
    """多模式生成入口 — 覆盖 图/视频 两个 tab 的所有子模式"""
    tid = uuid.uuid4().hex[:12]
    _tasks[tid] = {"status": "processing"}

    if mode == "img2img":
        # 图生图
        if not file:
            raise HTTPException(400, "图生图模式请上传一张参考图片")
        user_text = prompt.strip() or "artistic stylization"
        style_info = IMG_MAP.get(style_id, {})
        tag = style_info.get("tag", "")
        full = f"{user_text}, {tag}"
        image_b64 = base64.b64encode(await file.read()).decode("utf-8")
        threading.Thread(target=_i2i, args=(tid, full, image_b64, aspect), daemon=True).start()

    elif mode == "video":
        # 文生视频
        user_text = prompt.strip()
        if len(user_text) < 2:
            raise HTTPException(400, "请输入至少 2 个字")
        style_map, tag = VID_MAP, VID_MAP.get(style_id, {}).get("tag", "")
        if not style_map.get(style_id):
            raise HTTPException(400, f"未知风格: {style_id}")
        full = f"{user_text}. {tag}, Chinese people, smooth cinematic quality"
        threading.Thread(target=_t2v, args=(tid, full, aspect, voice_id, video_duration, voice_script), daemon=True).start()

    elif mode == "ivoice":
        # 图生视频 / 图文配音
        user_text = prompt.strip()
        if len(user_text) < 2:
            raise HTTPException(400, "请输入至少 2 个字")
        style_map, tag = IMG_MAP, IMG_MAP.get(style_id, {}).get("tag", "")
        if not style_map.get(style_id):
            raise HTTPException(400, f"未知风格: {style_id}")
        full = f"{user_text}，{tag}"
        t2i_size = _to_size(aspect)
        threading.Thread(target=_ivoice, args=(tid, full, t2i_size, voice_id, voice_script), daemon=True).start()

    else:
        # 文生图 (default mode="text")
        user_text = prompt.strip()
        if len(user_text) < 2:
            raise HTTPException(400, "请输入至少 2 个字")
        style_map, tag = IMG_MAP, IMG_MAP.get(style_id, {}).get("tag", "")
        if not style_map.get(style_id):
            raise HTTPException(400, f"未知风格: {style_id}")
        full = f"{user_text}，{tag}"
        threading.Thread(target=_t2i, args=(tid, full, aspect), daemon=True).start()

    return {"task_id": tid, "status": "processing"}


@app.post("/generate-copy")
async def generate_copy(
    mode: str = Form("text2text"),
    scenario: str = Form(""),
    answers_json: str = Form("{}"),
    free_text: str = Form(""),
    style_id: str = Form("professional"),
    purpose: str = Form("描述图片内容"),
    file: UploadFile = File(None),
):
    """文案生成入口 — 覆盖 文 tab 的所有子模式"""
    tid = uuid.uuid4().hex[:12]
    _tasks[tid] = {"status": "processing"}

    # Default style
    if not COPY_MAP.get(style_id) and COPY_STYLES:
        style_id = COPY_STYLES[0]["id"]

    if mode == "text2text":
        # 文生文
        if scenario == "自由发挥" and len(free_text.strip()) < 2:
            raise HTTPException(400, "请输入至少 2 个字描述你的想法")
        answers = json.loads(answers_json) if answers_json else {}
        threading.Thread(target=_text2text, args=(tid, scenario, answers, free_text, style_id), daemon=True).start()

    elif mode == "img2text":
        # 图生文
        if not file:
            raise HTTPException(400, "请上传一张图片")
        image_b64 = base64.b64encode(await file.read()).decode("utf-8")
        threading.Thread(target=_img2text, args=(tid, image_b64, purpose, style_id), daemon=True).start()

    elif mode == "video2text":
        # 视频生文
        if not file:
            raise HTTPException(400, "请上传一个视频文件")
        video_data = await file.read()
        threading.Thread(target=_video2text, args=(tid, video_data, purpose, style_id), daemon=True).start()

    elif mode == "multi_style":
        # 对已有文案生成多风格变体
        if len(free_text.strip()) < 10:
            raise HTTPException(400, "请提供至少 10 个字的原始文案")
        threading.Thread(target=_multi_style_copy, args=(tid, free_text), daemon=True).start()

    else:
        raise HTTPException(400, f"未知的文案模式: {mode}")

    return {"task_id": tid, "status": "processing"}


@app.get("/status/{tid}")
def status(tid: str):
    t = _tasks.get(tid)
    if not t:
        raise HTTPException(404, "Not found")
    if t["status"] == "done":
        # Text result (copy modes)
        if "text" in t:
            return {"status": "done", "text": t["text"], "style": t.get("style", "")}
        if "multi_text" in t:
            return {"status": "done", "multi_text": t["multi_text"]}

        # Binary result (image/video modes)
        rd = BASE_DIR / "results"; rd.mkdir(exist_ok=True)
        ext = "mp4" if "video" in t else "jpg"
        fn = f"{tid}.{ext}"; fp = rd / fn
        data = t.get("video") or t.get("image")
        if data and isinstance(data, bytes) and not fp.exists():
            fp.write_bytes(data)
        if "video" in t:
            return StreamingResponse(BytesIO(t["video"]), media_type="video/mp4", headers={
                "X-Task-Status": "done", "X-Media-Type": "video",
                "X-Download-Url": f"/dl/{fn}",
            })
        return StreamingResponse(BytesIO(t["image"]), media_type="image/jpeg", headers={
            "X-Task-Status": "done", "X-Media-Type": "image",
            "X-Download-Url": f"/dl/{fn}",
        })
    if t["status"] == "failed":
        return {"status": "failed", "error": t.get("error", "unknown")}
    return {"status": "processing"}


@app.get("/dl/{fn}")
def dl(fn: str):
    fp = BASE_DIR / "results" / fn
    if not fp.exists(): raise HTTPException(404)
    mt = "video/mp4" if fn.endswith(".mp4") else "image/jpeg"
    return FileResponse(fp, media_type=mt, filename=fn, headers={"Content-Disposition": f'attachment; filename="{fn}"'})


@app.get("/health")
def health():
    return {
        "ok": True,
        "t2i": T2I_MODEL, "i2i": I2I_MODEL, "t2v": T2V_MODEL,
        "tts": "edge-tts", "ivoice": _has_ffmpeg(),
        "llm": _llm_ok, "llm_model": _llm_model, "vision_model": _vision_model,
        "tasks": len(_tasks),
    }


_static = BASE_DIR / "static"; _static.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(_static)), name="static")
