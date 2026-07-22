"""
图片风格化插画生成器 — 后端 API
===================================
FastAPI + Replicate (SDXL ControlNet Lineart)
"""

import json
import os
import random
from io import BytesIO
from pathlib import Path
from typing import Optional

import replicate
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from PIL import Image, ImageDraw, ImageFont

# ============================================================================
# 初始化
# ============================================================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STYLES_FILE = BASE_DIR / "styles.json"

with open(STYLES_FILE, "r", encoding="utf-8") as f:
    STYLES_DATA: dict = json.load(f)

STYLES_MAP: dict[str, dict] = {s["id"]: s for s in STYLES_DATA["styles"]}

# ============================================================================
# CJK 字体探测
# ============================================================================

_CJK_FONT_CANDIDATES = [
    # Windows
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/STKAITI.ttf",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]

CJK_FONT_PATH: Optional[Path] = None
for candidate in _CJK_FONT_CANDIDATES:
    p = Path(candidate)
    if p.exists():
        CJK_FONT_PATH = p
        break

if CJK_FONT_PATH:
    print(f"[OK] CJK font loaded: {CJK_FONT_PATH}")
else:
    print("[WARN] No CJK font found. Doodle text will use default font (may not render Chinese).")
    print("       Linux: apt install fonts-noto-cjk")
    print("       macOS: bundled PingFang / STHeiti")

# ============================================================================
# 字体目录（云端跨平台兼容）
# ============================================================================
# 云端可能没中文字体，通过环境变量指定或自动探测
_FONT_DIR = os.getenv("FONT_DIR", "")
if _FONT_DIR:
    _CJK_FONT_CANDIDATES.insert(0, os.path.join(_FONT_DIR, "NotoSansCJK-Regular.ttc"))
    _CJK_FONT_CANDIDATES.insert(0, os.path.join(_FONT_DIR, "SimHei.ttf"))

# ============================================================================
# 涂鸦字库（仅 doodle_sad）
# ============================================================================

DOODLE_CHARS = ["？", "算了", "啧", "哈", "啊？", "~", "!", "……", "诶"]

# ============================================================================
# FastAPI 应用
# ============================================================================

app = FastAPI(
    title="图片风格化插画生成器",
    version="0.2.0",
)


# ============================================================================
# 工具函数
# ============================================================================

def _load_font(size: int) -> ImageFont.FreeTypeFont:
    if CJK_FONT_PATH:
        return ImageFont.truetype(str(CJK_FONT_PATH), size)
    return ImageFont.load_default()


def add_doodle_text(image: Image.Image) -> Image.Image:
    """
    在图片随机位置添加 1~2 个手写感中文涂鸦字符。
    - 字体大小 28~48px 随机
    - 旋转 -25° ~ 25°
    - 深灰色
    - 仅 doodle_sad 风格调用
    """
    img_w, img_h = image.size

    if image.mode != "RGBA":
        image = image.convert("RGBA")

    count = random.randint(1, 2)
    chars = random.sample(DOODLE_CHARS, min(count, len(DOODLE_CHARS)))

    for char in chars:
        font_size = random.randint(28, 48)
        font = _load_font(font_size)

        # 测量文字尺寸
        tmp = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
        tmp_draw = ImageDraw.Draw(tmp)
        bbox = tmp_draw.textbbox((0, 0), char, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        del tmp, tmp_draw

        # 随机位置（留 10px 边距）
        margin = 10
        x = random.randint(margin, max(img_w - text_w - margin, margin + 1))
        y = random.randint(margin, max(img_h - text_h - margin, margin + 1))

        # 在独立图层绘制 + 旋转
        pad = 30
        layer = Image.new("RGBA", (text_w + pad * 2, text_h + pad * 2), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        draw.text((pad, pad), char, font=font, fill=(51, 51, 51, 220))  # #333333

        angle = random.uniform(-25, 25)
        layer = layer.rotate(angle, expand=True, resample=Image.BICUBIC)

        image.alpha_composite(layer, (x - pad, y - pad))

    return image


# ============================================================================
# 路由
# ============================================================================

@app.get("/")
async def serve_index():
    """提供前端页面"""
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>index.html 未找到</h1>", status_code=404)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/url")
async def current_url():
    """返回当前公网隧道 URL"""
    url_file = BASE_DIR / "current_url.txt"
    if url_file.exists():
        url = url_file.read_text().strip()
        if url:
            return {"url": url}
    return {"url": None, "hint": "Tunnel reconnecting..."}


@app.get("/styles")
async def get_styles():
    """返回风格列表"""
    result = []
    for s in STYLES_DATA["styles"]:
        result.append({
            "id": s["id"],
            "name": s["name"],
            "description": s.get("description", ""),
        })
    return {"styles": result}


@app.post("/generate")
async def generate_image(
    file: UploadFile = File(..., description="图片文件（jpg/png）"),
    style_id: str = Form(..., description="风格 ID"),
    strength: int = Form(50, ge=0, le=100, description="还原度 0-100"),
):
    """
    上传图片 → AI 生成插画 → 可选涂鸦后处理 → 返回图片二进制。

    返回 image/jpeg 流，前端可直接 <img src="..."> 展示。
    """
    # ---- 校验风格 ----
    if style_id not in STYLES_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"未知风格「{style_id}」，可用：{list(STYLES_MAP.keys())}",
        )

    style = STYLES_MAP[style_id]
    denoising_strength = max(0.0, min(1.0, strength / 100.0))

    # ---- 读取上传图片 ----
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="上传的图片为空")
        pil_input = Image.open(BytesIO(contents))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"无法解析图片：{exc}")

    # ---- 缩放到 SDXL 安全尺寸（避免 CUDA OOM）----
    MAX_DIM = 1024  # SDXL GPU 安全像素上限
    w, h = pil_input.size
    if max(w, h) > MAX_DIM:
        ratio = MAX_DIM / max(w, h)
        new_w, new_h = int(w * ratio), int(h * ratio)
        pil_input = pil_input.resize((new_w, new_h), Image.LANCZOS)
        print(f"[RESIZE] {w}x{h} -> {new_w}x{new_h}")

    # ---- 将输入图保存为临时 PNG（Replicate 需要文件路径）----
    tmp_input_path = BASE_DIR / f"_tmp_input_{style_id}.png"
    tmp_result_path = BASE_DIR / f"_tmp_result_{style_id}.png"

    try:
        pil_input.save(tmp_input_path, "PNG")

        # ---- 调用 Replicate ----
        # 模型: cuuupid/sdxl-lineart（含版本号，SDK v1 必须用版本级 API）
        # prompt_strength = denoising_strength（还原度控制）
        # lora_scale 对应 styles.json 中的 controlnet_scale
        print(f"[START] Calling Replicate | style={style_id} | prompt_strength={denoising_strength:.2f}")

        with open(tmp_input_path, "rb") as f:
            output = replicate.run(
                "cuuupid/sdxl-lineart:832244dd34fc61d4938103f1723db31a1c601bacd9b203858d4b4ab6399fa0f4",
                input={
                    "image": f,
                    "prompt": style["prompt"],
                    "negative_prompt": style["negative_prompt"],
                    "prompt_strength": denoising_strength,
                    "lora_scale": style.get("controlnet_scale", 0.7),
                    "num_inference_steps": 25,
                    "disable_safety_checker": True,
                },
            )

        # Replicate SDK v1 返回 FileOutput 对象或 list[FileOutput]
        if isinstance(output, list):
            item = output[0]
            generated_url = item.url if hasattr(item, "url") else str(item)
        elif hasattr(output, "url"):
            generated_url = output.url
        elif isinstance(output, str):
            generated_url = output
        else:
            generated_url = str(output)

        print(f"[DONE] AI generated: {generated_url}")

    except replicate.exceptions.ReplicateError as exc:
        raise HTTPException(status_code=502, detail=f"Replicate API 错误：{exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"调用 AI 模型失败：{exc}")

    # ---- 下载生成图 ----
    try:
        resp = requests.get(generated_url, timeout=120)
        resp.raise_for_status()
        gen_image = Image.open(BytesIO(resp.content))
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"下载 AI 生成图失败：{exc}")

    # ---- 涂鸦后处理（仅 doodle_sad）----
    if style_id == "doodle_sad":
        gen_image = add_doodle_text(gen_image)

    # ---- 转为 JPEG 二进制流 ----
    if gen_image.mode in ("RGBA", "P"):
        gen_image = gen_image.convert("RGB")

    buf = BytesIO()
    gen_image.save(buf, format="JPEG", quality=92)
    buf.seek(0)

    # ---- 清理临时文件 ----
    for p in (tmp_input_path, tmp_result_path):
        if p.exists():
            p.unlink(missing_ok=True)

    return StreamingResponse(
        buf,
        media_type="image/jpeg",
        headers={
            "Content-Disposition": f'inline; filename="generated_{style_id}.jpg"',
            "X-Style-Id": style_id,
            "X-Style-Name": style.get("name", style_id).encode("ascii", "ignore").decode(),
            "X-Strength": str(strength),
        },
    )


@app.get("/health")
async def health():
    """存活检查"""
    return {
        "status": "ok",
        "cjk_font_available": CJK_FONT_PATH is not None,
        "font_path": str(CJK_FONT_PATH) if CJK_FONT_PATH else None,
        "styles_count": len(STYLES_DATA["styles"]),
    }
