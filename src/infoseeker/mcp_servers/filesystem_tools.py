#!/usr/bin/env python
"""
FastMCP filesystem-tools server (async OpenAI edition).

Dependencies
------------
pip install \
  yt_dlp ffmpeg-python pillow \
  opencv-python numpy scenedetect \
  openai>=1.14.0  # must include AsyncOpenAI
"""

from __future__ import annotations

import asyncio
import base64
import io
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, List, Literal, Optional, Tuple
from urllib import parse as urllib_parse
from urllib.parse import urlparse

import anyio
import cv2
import ffmpeg
import httpx
import nest_asyncio
import numpy as np
import pandas as pd
import requests
import xmltodict
import yt_dlp
from yt_dlp.utils import DownloadError
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from openai import AsyncOpenAI
from openai import APIError, RateLimitError
from PIL import Image
from loguru import logger
from pydantic import BaseModel, Field
from retry import retry
from scenedetect import SceneManager, open_video
from scenedetect.detectors import ContentDetector

# --- Optional third-party dependencies ---
try:
    import assemblyai as aai
except ImportError:
    aai = None

try:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
except ImportError:
    Presentation = None
    MSO_SHAPE_TYPE = None

try:
    from docx2markdown._docx_to_markdown import docx_to_markdown
except ImportError:
    docx_to_markdown = None

try:
    from chunkr_ai import Chunkr
except ImportError:
    Chunkr = None

try:
    from xls2xlsx import XLS2XLSX
except ImportError:
    XLS2XLSX = None

try:
    from openpyxl import load_workbook
except ImportError:
    load_workbook = None

# Apply nest_asyncio
nest_asyncio.apply()

load_dotenv()  # picks up OPENAI_* variables from .env if present

# --------------------------------------------------------------------------- #
#  Configuration from environment                                             #
# --------------------------------------------------------------------------- #

VISION_MODEL = os.getenv("VISION_MODEL", "google/gemini-3-flash-preview")
VISION_API_KEY = os.getenv("OPENROUTER_API_KEY")
VISION_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# --------------------------------------------------------------------------- #
#  OpenAI clients (async)                                                     #
# --------------------------------------------------------------------------- #

openai_client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)

model_client = AsyncOpenAI(
    api_key=VISION_API_KEY,
    base_url=VISION_BASE_URL,
)

# --------------------------------------------------------------------------- #
#  FastMCP instance                                                            #
# --------------------------------------------------------------------------- #

mcp = FastMCP("filesystem_tools")

# --------------------------------------------------------------------------- #
#  Shared retry helper (eliminates ~120 lines of duplicate retry code)        #
# --------------------------------------------------------------------------- #


async def _retry_with_backoff(
    coro_factory,
    *,
    max_retries: int = 5,
    initial_delay: float = 2.0,
    backoff_factor: float = 2.0,
    max_delay: float = 60.0,
    context: str = "API call",
):
    """Generic retry with exponential backoff for OpenAI API calls.

    Args:
        coro_factory: Callable that returns a new coroutine on each call.
        max_retries: Maximum number of attempts.
        initial_delay: Initial delay in seconds.
        backoff_factor: Multiplier for each subsequent delay.
        max_delay: Maximum delay cap.
        context: Label for log messages.

    Returns:
        The result of the successful coroutine.
    """
    for attempt in range(max_retries):
        try:
            return await coro_factory()
        except (RateLimitError, APIError) as e:
            is_rate_limit = (
                (hasattr(e, "status_code") and e.status_code == 429)
                or "429" in str(e)
                or "rate limit" in str(e).lower()
            )
            if attempt == max_retries - 1:
                raise

            delay = min(initial_delay * (backoff_factor ** attempt), max_delay)

            # Check retry-after header
            if hasattr(e, "response") and e.response and hasattr(e.response, "headers"):
                headers = e.response.headers
                ra_ms = headers.get("retry-after-ms")
                ra = headers.get("Retry-After")
                if ra_ms:
                    try:
                        delay = max(delay, int(ra_ms) / 1000.0 + 0.1)
                    except (ValueError, TypeError):
                        pass
                elif ra:
                    try:
                        delay = max(delay, int(ra) + 0.1)
                    except (ValueError, TypeError):
                        pass

            delay = min(delay, max_delay)
            label = "Rate limit" if is_rate_limit else "API error"
            logger.warning(
                f"{label} on {context} attempt {attempt + 1}/{max_retries}. "
                f"Retrying in {delay:.1f}s... Error: {str(e)[:200]}"
            )
            await asyncio.sleep(delay)

        except Exception as e:
            if attempt == max_retries - 1:
                raise
            delay = min(initial_delay * (backoff_factor ** attempt), max_delay)
            logger.warning(
                f"{context} failed (attempt {attempt + 1}/{max_retries}). "
                f"Retrying in {delay:.1f}s... Error: {e}"
            )
            await asyncio.sleep(delay)

    raise RuntimeError(f"{context} failed after {max_retries} attempts")


# --------------------------------------------------------------------------- #
#  Helper: image utilities                                                    #
# --------------------------------------------------------------------------- #


def _images_to_base64(imgs: List[Image.Image]) -> List[str]:
    out: List[str] = []
    for im in imgs:
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGB")
        elif im.mode != "RGB":
            im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out


# --------------------------------------------------------------------------- #
#  ImageAnalysisToolkit                                                       #
# --------------------------------------------------------------------------- #


class ImageAnalysisToolkit:
    """Wrapper around OpenAI Vision / GPT models for image analysis."""

    def __init__(self, timeout: float | None = None):
        self.timeout = timeout or 15

    async def image_to_text(self, image_path: str, sys_prompt: Optional[str] = None) -> str:
        default_sys = (
            "You are an expert image analyst. Provide a rich, concise "
            "description of everything visible, including any text."
        )
        return await self._chat_with_image(
            image_path,
            user_prompt="Please describe the contents of this image.",
            system_prompt=sys_prompt or default_sys,
        )

    async def ask_question_about_image(
        self, image_path: str, question: str, sys_prompt: Optional[str] = None
    ) -> str:
        default_sys = (
            "You answer questions about images by careful visual inspection, "
            "reading any text, and reasoning from what you see. "
            "Please consider the requirements of the question carefully"
        )
        return await self._chat_with_image(
            image_path,
            user_prompt=question,
            system_prompt=sys_prompt or default_sys,
        )

    async def _chat_with_image(
        self, image_path: str, user_prompt: str, system_prompt: str
    ) -> str:
        image_url = await self._prepare_image(image_path)
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ]

        async def _call():
            response = await model_client.chat.completions.create(
                model=VISION_MODEL,
                messages=messages,
            )
            return response.choices[0].message.content.strip()

        return await _retry_with_backoff(_call, context="image analysis")

    async def _prepare_image(self, path: str) -> str:
        parsed = urlparse(path)

        def _pil_from_remote(url: str) -> Image.Image:
            resp = requests.get(url, timeout=30, stream=True)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content))

        def _pil_from_local(p: str) -> Image.Image:
            return Image.open(p)

        try:
            if parsed.scheme in ("http", "https"):
                img = await anyio.to_thread.run_sync(lambda: _pil_from_remote(path))
            else:
                img = await anyio.to_thread.run_sync(lambda: _pil_from_local(path))

            b64 = (await anyio.to_thread.run_sync(lambda: _images_to_base64([img])))[0]
            return f"data:image/jpeg;base64,{b64}"
        except Exception as e:
            logger.warning(f"_prepare_image failed for {path}: {e}, falling back to direct URL")
            return path


# --------------------------------------------------------------------------- #
#  ExcelToolkit                                                               #
# --------------------------------------------------------------------------- #


class ExcelToolkit:
    """Extracts rich information from Excel (.xls/.xlsx) or CSV files."""

    def __init__(self, timeout: Optional[float] = None):
        self.timeout = timeout

    def extract_excel_content(self, document_path: str) -> str:
        if not document_path.lower().endswith((".xls", ".xlsx", ".csv")):
            raise ValueError("Only .xls, .xlsx or .csv files are supported.")
        logger.info(f"Processing Excel/CSV file: {document_path}")
        if document_path.lower().endswith(".csv"):
            return self._handle_csv(document_path)
        if document_path.lower().endswith(".xls"):
            from xls2xlsx import XLS2XLSX
            out_path = document_path.rsplit(".", 1)[0] + ".xlsx"
            XLS2XLSX(document_path).to_xlsx(out_path)
            document_path = out_path
            logger.debug(f"Converted .xls → .xlsx : {out_path}")
        return self._handle_xlsx(document_path)

    def _handle_csv(self, path: str) -> str:
        try:
            df = pd.read_csv(path)
        except Exception as e:
            logger.error(f"CSV read failed: {e}")
            raise
        return "CSV File Processed:\n" + self._df_to_md(df)

    def _handle_xlsx(self, path: str) -> str:
        from openpyxl import load_workbook
        from openpyxl.utils import get_column_letter

        wb = load_workbook(path, data_only=True)
        try:
            output_parts = []
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                cells_info = []
                for row in ws.iter_rows():
                    for cell in row:
                        try:
                            if hasattr(cell, "column_letter"):
                                col_let = cell.column_letter
                            else:
                                col_let = get_column_letter(cell.column)
                            coord = f"{cell.row}{col_let}"
                        except Exception:
                            continue
                        font_rgb = (
                            cell.font.color.rgb
                            if cell.font and cell.font.color and hasattr(cell.font.color, "rgb")
                            else None
                        )
                        fill_rgb = (
                            cell.fill.fgColor.rgb
                            if cell.fill and cell.fill.fgColor and hasattr(cell.fill.fgColor, "rgb")
                            else None
                        )
                        cells_info.append({
                            "index": coord,
                            "value": cell.value,
                            "font_color": font_rgb,
                            "fill_color": fill_rgb,
                        })
                df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
                part = (
                    f"Sheet Name: {sheet_name}\n"
                    f"Cell information list:\n{cells_info}\n\n"
                    f"Markdown View of the content:\n{self._df_to_md(df)}\n"
                    + "-" * 40
                )
                output_parts.append(part)
            return "\n".join(output_parts)
        finally:
            wb.close()

    @staticmethod
    def _df_to_md(df: pd.DataFrame) -> str:
        from tabulate import tabulate
        return tabulate(df, headers="keys", tablefmt="pipe")


# --------------------------------------------------------------------------- #
#  DocumentProcessingToolkit                                                  #
# --------------------------------------------------------------------------- #


class DocumentProcessingToolkit:
    """General-purpose document processing: images, audio, PPTX, spreadsheets,
    ZIP, text, JSON, XML, DOCX, video, PDF."""

    def __init__(self, cache_dir: Optional[str] = None):
        self.excel_tool = ExcelToolkit()
        self.image_tool = ImageAnalysisToolkit()
        self.cache_dir = cache_dir or "tmp/"

    @retry(Exception, tries=5, delay=2, backoff=2)
    def extract_document_content(self, document_path: str) -> Tuple[bool, str]:
        logger.debug(f"[extract_document_content] {document_path=}")

        # 1. Images
        if document_path.lower().endswith((".jpg", ".jpeg", ".png")):
            caption = asyncio.run(
                self.image_tool.ask_question_about_image(
                    document_path,
                    "Please make a detailed caption about the image."
                )
            )
            return True, caption

        # 2. Audio
        if document_path.lower().endswith((".mp3", ".wav", ".m4a")):
            aai.settings.api_key = os.getenv("ASSEMBLYAI_API_KEY")
            config = aai.TranscriptionConfig(speech_model=aai.SpeechModel.best)
            transcript = aai.Transcriber(config=config).transcribe(document_path)
            logger.info(transcript.text)
            if transcript.status == "error":
                raise RuntimeError(f"Transcription failed: {transcript.error}")
            return True, transcript.text

        # 3. PPTX
        if document_path.lower().endswith(".pptx"):
            return True, asyncio.run(self._extract_pptx(document_path))

        # 4. Spreadsheets
        if document_path.lower().endswith((".xls", ".xlsx", ".csv")):
            return True, self.excel_tool.extract_excel_content(document_path)

        # 5. Zip
        if document_path.lower().endswith(".zip"):
            return True, f"The extracted files are: {self._unzip_file(document_path)}"

        # 6. Simple text-like formats
        simple_exts = {".py", ".txt", ".md", ".markdown"}
        ext = os.path.splitext(document_path)[1].lower()
        if ext in simple_exts:
            return True, open(document_path, encoding="utf-8").read()

        # 7. JSON
        if document_path.lower().endswith((".json", ".jsonl", ".jsonld")):
            return True, self._extract_json(document_path, encoding="utf-8")

        # 8. XML
        if document_path.lower().endswith(".xml"):
            data = open(document_path, encoding="utf-8").read()
            try:
                return True, xmltodict.parse(data)
            except Exception:
                return True, data

        # 9. DOCX → markdown
        if document_path.lower().endswith(".docx"):
            md_path = f"{os.path.basename(document_path)}.md"
            docx_to_markdown(document_path, md_path)
            return True, open(md_path, encoding="utf-8").read()

        # 10. MOV video
        if document_path.lower().endswith(".mov"):
            description = asyncio.run(
                ask_question_about_video(
                    document_path, "Please make a detailed description about the video."
                )
            )
            return True, description

        # 11. Fallback – Chunkr / PDF text
        return self._try_chunkr_then_fallback(document_path)

    def _extract_json(self, json_path: str, encoding: str = "utf-8") -> str:
        with open(json_path, "r", encoding=encoding) as f:
            if json_path.lower().endswith((".json", ".jsonld")):
                return json.load(f)
            elif json_path.lower().endswith(".jsonl"):
                return [json.loads(line) for line in f]

    async def _extract_pptx(self, pptx_path: str) -> str:
        prs = Presentation(pptx_path)
        base = pptx_path.rsplit(".", 1)[0]
        out = []
        for slide_idx, slide in enumerate(prs.slides, 1):
            txt = [f"Page {slide_idx}"]
            captions = []
            img_count = 0
            for shape_idx, shape in enumerate(slide.shapes):
                if getattr(shape, "text", "").strip():
                    txt.append(shape.text.strip())
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    img_count += 1
                    img = Image.open(io.BytesIO(shape.image.blob))
                    img_path = f"{base}_slide_{slide_idx}_img_{shape_idx}.png"
                    img.save(img_path)
                    try:
                        ai_response = await ask_question_about_image(
                            img_path, "Please make a detailed caption about the image."
                        )
                        captions.append(f"Image {img_count}: {ai_response}")
                    except Exception as e:
                        logger.warning(f"Failed to analyze image {img_path}: {e}")
                        captions.append(f"Image {img_count}: [Analysis Failed]")
                    finally:
                        if os.path.exists(img_path):
                            try:
                                os.remove(img_path)
                            except Exception as cleanup_error:
                                logger.warning(f"Failed to delete temp file {img_path}: {cleanup_error}")
            out.append("\n".join(txt + captions))
        return "\n\n".join(out)

    def _try_chunkr_then_fallback(self, path: str) -> Tuple[bool, str]:
        if path.lower().endswith(".pdf"):
            chunkr_available = Chunkr is not None and os.getenv("CHUNKR_API_KEY")
            if chunkr_available:
                try:
                    text = asyncio.run(
                        self._extract_with_chunkr(path, output_format="markdown")
                    )
                    return True, text
                except Exception as e:
                    logger.warning(f"Chunkr failed: {e}, falling back to PyPDF2")
            try:
                from PyPDF2 import PdfReader
                text = "".join(
                    p.extract_text() for p in PdfReader(open(path, "rb")).pages
                )
                if not text.strip():
                    return False, "PDF file appears to be empty or contains only images (no extractable text)"
                return True, text
            except ImportError:
                return False, "PyPDF2 library not installed. Please install it with: pip install PyPDF2"
            except Exception as e2:
                return False, f"PDF extraction failed: {e2}"

        if Chunkr is not None and os.getenv("CHUNKR_API_KEY"):
            try:
                text = asyncio.run(
                    self._extract_with_chunkr(path, output_format="markdown")
                )
                return True, text
            except Exception as e:
                logger.warning(f"Chunkr failed: {e}")
                return False, f"Unsupported file type or processing error: {e}"

        return False, f"Unsupported file type: {Path(path).suffix}. Chunkr AI is not configured (CHUNKR_API_KEY not set)."

    async def _extract_with_chunkr(
        self, path: str, output_format: Literal["json", "markdown"] = "markdown"
    ) -> str:
        if Chunkr is None:
            raise RuntimeError("Chunkr AI library not installed")
        api_key = os.getenv("CHUNKR_API_KEY")
        if not api_key:
            raise RuntimeError("CHUNKR_API_KEY not set.")
        chunkr = Chunkr(api_key=api_key)
        result = await chunkr.upload(path)
        if result.status == "Failed":
            raise RuntimeError(result.message)
        out_path = f"{os.path.basename(path)}.{'json' if output_format == 'json' else 'md'}"
        (result.json if output_format == "json" else result.markdown)(out_path)
        return open(out_path, encoding="utf-8").read()

    def _unzip_file(self, zip_path: str) -> List[str]:
        dest = os.path.join(self.cache_dir, os.path.splitext(os.path.basename(zip_path))[0])
        os.makedirs(dest, exist_ok=True)
        subprocess.run(["unzip", "-o", zip_path, "-d", dest], check=True)
        return [os.path.join(r, f) for r, _, fs in os.walk(dest) for f in fs]


# --------------------------------------------------------------------------- #
#  Video helpers                                                              #
# --------------------------------------------------------------------------- #


def _capture_screenshot(video_file: str, timestamp: float, width: int = 320) -> Image.Image:
    out, _ = (
        ffmpeg.input(video_file, ss=timestamp)
        .filter("scale", width, -1)
        .output("pipe:", vframes=1, format="image2", vcodec="png")
        .run(capture_stdout=True, capture_stderr=True)
    )
    return Image.open(io.BytesIO(out))


def _extract_audio(video_file: str, output_format: str = "mp3") -> str:
    basename = os.path.splitext(video_file)[0]
    out_path = f"{basename}.{output_format}"
    (
        ffmpeg.input(video_file)
        .output(out_path, vn=None, acodec="libmp3lame")
        .run(quiet=True)
    )
    return out_path


async def _transcribe_audio_async(audio_path: str) -> str:
    if not openai_client.api_key:
        return ""
    rsp = await openai_client.audio.transcriptions.create(
        model="whisper-1",
        file=open(audio_path, "rb"),
    )
    return rsp.text.strip()


def _normalize(img: Image.Image, target_width: int = 512) -> Image.Image:
    w, h = img.size
    return img.resize(
        (target_width, int(target_width * h / w)), Image.Resampling.LANCZOS
    ).convert("RGB")


def _extract_keyframes(
    video_path: str,
    frame_interval: float = 2.0,
    max_frames: int = 200,
    target_width: int = 512,
) -> List[Image.Image]:
    cap = cv2.VideoCapture(video_path)
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    duration = total / fps if fps else 0
    cap.release()
    desired = min(max(int(duration / frame_interval) or 1, 1), max_frames)
    video = open_video(video_path)
    sm = SceneManager()
    sm.add_detector(ContentDetector())
    sm.detect_scenes(video)
    scenes = sm.get_scene_list()
    frames: List[Image.Image] = []
    if scenes:
        for i in np.linspace(0, len(scenes) - 1, min(len(scenes), desired), dtype=int):
            frames.append(_capture_screenshot(video_path, scenes[i][0].get_seconds()))
    while len(frames) < desired and duration:
        t = len(frames) * frame_interval
        try:
            frames.append(_capture_screenshot(video_path, t))
        except ffmpeg.Error:
            break
    return [_normalize(f, target_width) for f in frames]


# --------------------------------------------------------------------------- #
#  Initialize toolkits                                                        #
# --------------------------------------------------------------------------- #

document_toolkit = DocumentProcessingToolkit()
image_toolkit = ImageAnalysisToolkit()
excel_toolkit = ExcelToolkit()


# --------------------------------------------------------------------------- #
#  MCP Tools                                                                  #
# --------------------------------------------------------------------------- #


@mcp.tool()
async def process_document(document_path: str) -> str:
    """
    Process a document at the given *document_path*. The document can be multimedia
    (image, audio, video), a presentation (PPTX), a spreadsheet, a ZIP archive,
    a text file, JSON, XML, Word document, or PDF.
    Return the extracted text / markdown representation of *document_path*.
    Supported formats: .png, .jpeg, .jpg, .mp3, .m4a, .pptx, .xlsx, .csv, .txt,
    .json, .jsonl, .jsonld, .zip, .xml, .docx, .mov, and .pdf.
    """
    success, content = await anyio.to_thread.run_sync(
        document_toolkit.extract_document_content, document_path
    )
    if not success:
        raise ValueError(content)
    return content


@mcp.tool()
async def convert_pdf_page_to_image(pdf_path: str, page_number: int) -> str:
    """
    Converts a specific page of a PDF to an image for visual analysis.
    Useful when a PDF page contains charts, diagrams, or visual layouts
    that cannot be extracted as text.

    Parameters:
    - pdf_path (str): The local path to the PDF file.
    - page_number (int): The page number to convert (1-based index).

    Returns:
    - str: The file path of the saved image (JPEG format).
    """
    try:
        from pdf2image import convert_from_path
    except ImportError:
        raise RuntimeError("The 'pdf2image' library is not installed. Please run: pip install pdf2image")

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    try:
        images = await anyio.to_thread.run_sync(
            lambda: convert_from_path(pdf_path, first_page=page_number, last_page=page_number)
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to convert PDF page: {e}. "
            "Ensure 'poppler' is installed on your system."
        )

    if not images:
        raise ValueError(f"Could not convert page {page_number}. Check if the page number is valid.")

    output_path = f"{os.path.splitext(pdf_path)[0]}_page_{page_number}.jpg"
    await anyio.to_thread.run_sync(lambda: images[0].save(output_path, "JPEG"))
    logger.info(f"Converted PDF page {page_number} to image: {output_path}")
    return output_path


@mcp.tool()
async def download_video(
    url: str,
    download_directory: str | None = None,
    cookies_path: str | None = None,
) -> str:
    """
    Downloads a video from the given URL using yt_dlp and returns the local file path.

    Parameters:
    - url (str): The URL of the video to download.
    - download_directory (Optional[str]): Directory to save the video. Defaults to a temp directory.
    - cookies_path (Optional[str]): Path to a cookies.txt file for authenticated sites.

    Returns:
    - str: The full file path of the downloaded video file.
    """
    download_directory = download_directory or tempfile.mkdtemp()
    Path(download_directory).mkdir(parents=True, exist_ok=True)
    template = str(Path(download_directory) / "%(title)s.%(ext)s")

    opts = {
        "format": "bestvideo+bestaudio/best",
        "outtmpl": template,
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
    }
    if cookies_path:
        opts["cookiefile"] = cookies_path

    def _download():
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                return ydl.prepare_filename(info)
        except DownloadError as e:
            msg = str(e)
            if "Sign in to confirm you're not a bot" in msg or "consent.youtube.com" in msg:
                raise RuntimeError(
                    "YOUTUBE_AUTH_REQUIRED: This YouTube video requires login / human verification. "
                    "Please either provide a cookies_path or use a browser-based tool."
                ) from e
            raise

    return await anyio.to_thread.run_sync(_download)


@mcp.tool()
async def get_video_bytes(video_path: str) -> bytes:
    """
    Reads and returns the raw bytes of the video file at *video_path*.
    """
    with open(video_path, "rb") as fh:
        return fh.read()


@mcp.tool()
async def get_video_screenshots(video_path: str, amount: int = 3) -> List[str]:
    """
    Captures uniformly distributed screenshots from the video and returns
    them as base64-encoded JPEG strings.

    Parameters:
    - video_path (str): The local path to the video file.
    - amount (int): Number of screenshots. Default is 3.

    Returns:
    - List[str]: Base64-encoded JPEG images.
    """
    def _get_screens():
        probe = ffmpeg.probe(video_path)
        dur = float(probe["format"]["duration"])
        step = dur / (amount + 1)
        imgs = [_capture_screenshot(video_path, (i + 1) * step) for i in range(amount)]
        return _images_to_base64(imgs)

    return await anyio.to_thread.run_sync(_get_screens)


VIDEO_QA_PROMPT = """
Use the key-frames and (optional) transcription to answer.

Transcription (may be empty):
{transcription}

Question:
{question}
""".strip()


@mcp.tool()
async def ask_question_about_video(
    video_path: str,
    question: str,
    use_audio_transcription: bool = False,
) -> str:
    """
    Answers a question about a video by analyzing keyframes and optionally
    audio transcription.

    Parameters:
    - video_path (str): The local path to the video file.
    - question (str): The question to answer.
    - use_audio_transcription (bool): Include audio transcription. Default False.

    Returns:
    - str: AI-generated answer.
    """
    if not openai_client.api_key:
        return "OPENAI_API_KEY not set."

    frames = await anyio.to_thread.run_sync(_extract_keyframes, video_path)
    images_b64 = await anyio.to_thread.run_sync(_images_to_base64, frames)

    # Limit to 15 frames (max 16 files allowed including text)
    MAX_FRAMES = 15
    if len(images_b64) > MAX_FRAMES:
        indices = np.linspace(0, len(images_b64) - 1, MAX_FRAMES, dtype=int)
        images_b64 = [images_b64[i] for i in indices]

    transcription = ""
    if use_audio_transcription:
        audio_path = await anyio.to_thread.run_sync(_extract_audio, video_path)
        transcription = await _transcribe_audio_async(audio_path)

    user_message = [
        {
            "type": "text",
            "text": VIDEO_QA_PROMPT.format(transcription=transcription, question=question),
        },
        *(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}}
            for b in images_b64
        ),
    ]

    messages = [{"role": "user", "content": user_message}]

    async def _call():
        chat = await model_client.chat.completions.create(
            model=VISION_MODEL,
            messages=messages,
            max_completion_tokens=2048,
        )
        content = chat.choices[0].message.content
        if content is None:
            finish_reason = chat.choices[0].finish_reason if chat.choices else "unknown"
            raise RuntimeError(
                f"API returned empty content for video analysis. Finish reason: {finish_reason}."
            )
        result = content.strip()
        if not result:
            finish_reason = chat.choices[0].finish_reason if chat.choices else "unknown"
            raise RuntimeError(
                f"API returned empty string for video analysis. Finish reason: {finish_reason}."
            )
        return result

    return await _retry_with_backoff(_call, context="video analysis")


@mcp.tool()
async def image_to_text(image_path: str, sys_prompt: Optional[str] = None) -> str:
    """
    Generates a detailed caption of the image at *image_path*.

    Parameters:
    - image_path (str): File path or URL of the image.
    - sys_prompt (Optional[str]): Optional system prompt to guide captioning.

    Returns:
    - str: Detailed natural language description.
    """
    return await image_toolkit.image_to_text(image_path, sys_prompt)


@mcp.tool()
async def ask_question_about_image(
    image_path: str, question: str, sys_prompt: Optional[str] = None
) -> str:
    """
    Answers a question about the image at *image_path*.

    Parameters:
    - image_path (str): File path or URL of the image.
    - question (str): The question to answer.
    - sys_prompt (Optional[str]): Optional system prompt for guidance.

    Returns:
    - str: Answer based on visual analysis.
    """
    return await image_toolkit.ask_question_about_image(image_path, question, sys_prompt)


# --------------------------------------------------------------------------- #
#  Standard Filesystem Tools                                                  #
# --------------------------------------------------------------------------- #


@mcp.tool()
async def read_file(file_path: str, encoding: str = "utf-8") -> str:
    """Read the contents of a file at the given path."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if path.is_dir():
        raise ValueError(f"Path is a directory, not a file: {file_path}")
    try:
        return await anyio.to_thread.run_sync(lambda: path.read_text(encoding=encoding))
    except UnicodeDecodeError:
        content = await anyio.to_thread.run_sync(lambda: path.read_bytes())
        return base64.b64encode(content).decode()


@mcp.tool()
async def write_file(file_path: str, content: str, encoding: str = "utf-8") -> str:
    """Write content to a file. Creates parent directories if needed."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.is_dir():
        raise ValueError(f"Path is a directory, not a file: {file_path}")
    await anyio.to_thread.run_sync(lambda: path.write_text(content, encoding=encoding))
    return f"Successfully wrote {len(content)} characters to {file_path}"


@mcp.tool()
async def list_directory(directory_path: str, recursive: bool = False) -> List[dict]:
    """List the contents of a directory."""
    path = Path(directory_path)
    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {directory_path}")
    if not path.is_dir():
        raise ValueError(f"Path is not a directory: {directory_path}")

    def _list_dir(p: Path, rec: bool) -> List[dict]:
        items = []
        try:
            for item in p.iterdir():
                item_info = {
                    "name": item.name,
                    "path": str(item.absolute()),
                    "type": "directory" if item.is_dir() else "file",
                }
                if item.is_file():
                    try:
                        item_info["size"] = item.stat().st_size
                    except OSError:
                        item_info["size"] = 0
                items.append(item_info)
                if rec and item.is_dir():
                    items.extend(_list_dir(item, rec))
        except PermissionError:
            pass
        return items

    return await anyio.to_thread.run_sync(lambda: _list_dir(path, recursive))


@mcp.tool()
async def create_directory(directory_path: str, parents: bool = True) -> str:
    """Create a directory at the given path."""
    path = Path(directory_path)
    if path.exists():
        if path.is_dir():
            return f"Directory already exists: {directory_path}"
        else:
            raise ValueError(f"Path exists but is not a directory: {directory_path}")
    await anyio.to_thread.run_sync(lambda: path.mkdir(parents=parents, exist_ok=False))
    return f"Successfully created directory: {directory_path}"


@mcp.tool()
async def move_file(source_path: str, destination_path: str) -> str:
    """Move or rename a file or directory."""
    source = Path(source_path)
    destination = Path(destination_path)
    if not source.exists():
        raise FileNotFoundError(f"Source path does not exist: {source_path}")
    if destination.exists():
        raise ValueError(f"Destination path already exists: {destination_path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    await anyio.to_thread.run_sync(lambda: source.rename(destination))
    return f"Successfully moved {source_path} to {destination_path}"


@mcp.tool()
async def delete_file(file_path: str, recursive: bool = False) -> str:
    """Delete a file or directory."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {file_path}")

    def _delete(p: Path, rec: bool):
        if p.is_dir():
            if not rec:
                raise ValueError(f"Path is a directory. Set recursive=True: {file_path}")
            shutil.rmtree(p)
        else:
            p.unlink()

    await anyio.to_thread.run_sync(lambda: _delete(path, recursive))
    return f"Successfully deleted: {file_path}"


@mcp.tool()
async def search_files(
    directory_path: str,
    pattern: str,
    recursive: bool = True,
) -> List[str]:
    """Search for files matching a glob pattern in a directory."""
    from glob import glob

    path = Path(directory_path)
    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {directory_path}")
    if not path.is_dir():
        raise ValueError(f"Path is not a directory: {directory_path}")

    if recursive:
        search_pattern = str(path / "**" / pattern)
    else:
        search_pattern = str(path / pattern)

    def _search():
        matches = glob(search_pattern, recursive=recursive)
        return [m for m in matches if Path(m).is_file()]

    return await anyio.to_thread.run_sync(_search)


# --------------------------------------------------------------------------- #
#  URL Download Tools                                                         #
# --------------------------------------------------------------------------- #

MAX_FILE_SIZE_MB = 500
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
DEFAULT_DOWNLOAD_DIR = Path.home() / "Downloads" / "mcp_downloads"
MAX_CONCURRENT_DOWNLOADS = 10
MAX_URLS_PER_REQUEST = 100
MAX_URL_LENGTH = 2048

ALLOWED_BASE_DIRS = [
    Path.home() / "Downloads",
    Path.home() / "Documents",
    Path.home() / "Desktop",
    Path("/tmp"),
]

BLOCKED_IP_RANGES = [
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
]

ALLOWED_CONTENT_TYPES = {
    "application/pdf", "application/json", "application/xml",
    "text/plain", "text/html", "text/css", "text/javascript", "text/csv",
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/zip", "application/gzip", "application/x-tar",
    "application/octet-stream",
    "image/jpeg", "image/png", "image/gif", "image/svg+xml", "image/webp",
    "video/mp4", "video/mpeg", "video/quicktime", "video/x-msvideo",
    "video/webm", "video/x-matroska",
    "audio/mpeg", "audio/wav", "audio/mp4", "audio/x-m4a",
}


class DownloadResult(BaseModel):
    file_path: str = Field(..., description="Full path where the file was saved")
    file_name: str = Field(..., description="Name of the downloaded file")
    file_size: int = Field(..., description="Size in bytes")
    content_type: str | None = Field(None, description="MIME type")
    success: bool = Field(..., description="Whether download succeeded")
    error: str | None = Field(None, description="Error message if failed")


class DownloadResponse(BaseModel):
    results: list[DownloadResult] = Field(..., description="List of download results")
    success_count: int = Field(..., description="Number of successes")
    failed_count: int = Field(..., description="Number of failures")


def _validate_output_dir(output_dir: str) -> Path:
    output_path = Path(output_dir).resolve()
    for allowed_dir in ALLOWED_BASE_DIRS:
        try:
            output_path.relative_to(allowed_dir.resolve())
            return output_path
        except ValueError:
            continue
    allowed_dirs_str = ", ".join(str(d) for d in ALLOWED_BASE_DIRS)
    raise ValueError(f"Output directory must be within: {allowed_dirs_str}")


def _validate_url_safe(url: str) -> None:
    if len(url) > MAX_URL_LENGTH:
        raise ValueError(f"URL too long (max {MAX_URL_LENGTH})")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported protocol: {parsed.scheme}")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Invalid URL: no hostname")
    localhost_names = ("localhost", "127.0.0.1", "0.0.0.0", "[::1]", "::1")
    if hostname.lower() in localhost_names:
        raise ValueError("Access to localhost is not allowed")
    try:
        addrs = socket.getaddrinfo(hostname, None)
        for addr in addrs:
            ip = ipaddress.ip_address(addr[4][0])
            for blocked_range in BLOCKED_IP_RANGES:
                if ip in blocked_range:
                    raise ValueError(f"Access to {hostname} ({ip}) is blocked")
    except socket.gaierror as e:
        raise ValueError(f"Cannot resolve hostname: {hostname}") from e


def _sanitize_error(error: Exception, url: str = "") -> str:
    error_str = str(error)
    error_str = re.sub(r"/[\w/.-]+", "[PATH]", error_str)
    error_str = re.sub(r"[A-Z]:\\[\w\\.-]+", "[PATH]", error_str)
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        if status == 403:
            return f"HTTP error: {status} (Forbidden)."
        elif status == 404:
            return f"HTTP error: {status} (Not Found)."
        return f"HTTP error: {status}"
    elif isinstance(error, httpx.TimeoutException):
        base_msg = "Download timeout exceeded"
        if url and _is_likely_pdf(url):
            return f"{base_msg}. For large PDFs, try increasing timeout to 300s."
        return base_msg
    elif isinstance(error, httpx.ConnectError):
        return "Connection failed."
    elif isinstance(error, ValueError):
        return error_str
    else:
        return "Download failed"


def _is_likely_pdf(url: str, content_type: str | None = None) -> bool:
    url_lower = url.lower()
    if url_lower.endswith(".pdf"):
        return True
    if content_type and "pdf" in content_type.lower():
        return True
    pdf_keywords = ["annual", "report", "10-k", "form", "filing", "sec.gov", "investor"]
    return any(kw in url_lower for kw in pdf_keywords)


def _auto_determine_timeout(url: str) -> int:
    url_lower = url.lower()
    if _is_likely_pdf(url) or any(kw in url_lower for kw in ["annual", "10-k", "report"]):
        return 300
    elif any(ext in url_lower for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]):
        return 300
    else:
        return 120


def _sanitize_filename(filename: str) -> str:
    sanitized = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", filename)
    sanitized = sanitized.strip(". ")
    if not sanitized:
        sanitized = "downloaded_file"
    if len(sanitized) > 255:
        name, ext = Path(sanitized).stem, Path(sanitized).suffix
        sanitized = name[: 255 - len(ext)] + ext
    return sanitized


def _extract_filename_from_url(url: str) -> str:
    try:
        parsed_url = urlparse(url)
        path = parsed_url.path
        filename = Path(path).name
        filename = urllib_parse.unquote(filename)
        if not filename:
            query_params = urllib_parse.parse_qs(parsed_url.query)
            for key in ["file", "filename", "name"]:
                if key in query_params:
                    filename = query_params[key][0]
                    break
        if not filename:
            filename = "downloaded_file"
        if "." not in filename:
            filename = f"{filename}.bin"
        return _sanitize_filename(filename)
    except Exception:
        return "downloaded_file.bin"


def _get_unique_filepath(file_path: Path) -> Path:
    if not file_path.exists():
        return file_path
    unique_id = uuid.uuid4().hex[:8]
    return file_path.parent / f"{file_path.stem}_{unique_id}{file_path.suffix}"


async def _download_single_file_internal(
    url: str,
    output_dir: str,
    filename: str | None,
    timeout: int,
    max_size_mb: int,
    max_retries: int = 2,
) -> DownloadResult:
    last_error = None
    last_result = None

    for attempt in range(max_retries + 1):
        file_path = None
        try:
            retry_timeout = min(timeout * (2 ** attempt), 300)
            if attempt > 0:
                logger.info(f"Retrying download (attempt {attempt + 1}/{max_retries + 1}) with timeout {retry_timeout}s...")
                await asyncio.sleep(2 ** attempt)

            _validate_url_safe(url)
            output_path = _validate_output_dir(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            if not filename:
                filename = _extract_filename_from_url(url)
            else:
                filename = _sanitize_filename(filename)

            file_path = _get_unique_filepath(output_path / filename)
            final_filename = file_path.name
            max_size_bytes = max_size_mb * 1024 * 1024

            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept": "*/*",
                "Accept-Language": "en-US,en;q=0.9",
                "Accept-Encoding": "gzip, deflate, br",
                "Connection": "keep-alive",
            }

            from httpx import Timeout as HTTPXTimeout
            timeout_config = HTTPXTimeout(
                connect=10.0,
                read=float(retry_timeout),
                write=10.0,
                pool=10.0,
            )

            async with httpx.AsyncClient(timeout=timeout_config, follow_redirects=True) as client:
                # HEAD check for size
                file_size = None
                try:
                    head_response = await client.head(url, headers=headers)
                    content_length = head_response.headers.get("Content-Length")
                    if content_length:
                        file_size = int(content_length)
                        if file_size > max_size_bytes:
                            size_mb = file_size / (1024 * 1024)
                            raise ValueError(f"File size ({size_mb:.2f} MB) exceeds max ({max_size_mb} MB)")
                        if file_size > 10 * 1024 * 1024:
                            estimated_time = (file_size / (1024 * 1024)) / 1.0 + 30
                            min_timeout = min(int(estimated_time), 300)
                            if retry_timeout < min_timeout:
                                retry_timeout = min_timeout
                                timeout_config = HTTPXTimeout(connect=10.0, read=float(retry_timeout), write=10.0, pool=10.0)
                except httpx.HTTPStatusError:
                    pass

                async with client.stream("GET", url, headers=headers) as response:
                    response.raise_for_status()
                    content_type = response.headers.get("Content-Type", "").split(";")[0]
                    downloaded = 0
                    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
                        raise ValueError(f"File type not allowed: {content_type}")

                    with open(file_path, "wb") as f:
                        async for chunk in response.aiter_bytes(chunk_size=8192):
                            downloaded += len(chunk)
                            if downloaded > max_size_bytes:
                                if file_path.exists():
                                    file_path.unlink()
                                raise ValueError(f"File exceeded size limit ({downloaded / (1024*1024):.2f} MB > {max_size_mb} MB)")
                            f.write(chunk)

                    if not file_path.exists():
                        raise ValueError("File was not created")

                    actual_size = file_path.stat().st_size
                    return DownloadResult(
                        file_path=str(file_path),
                        file_name=final_filename,
                        file_size=actual_size,
                        content_type=content_type,
                        success=True,
                        error=None,
                    )

        except (httpx.TimeoutException, asyncio.TimeoutError) as e:
            last_error = e
            last_result = DownloadResult(
                file_path="", file_name=filename or "", file_size=0,
                content_type=None, success=False, error=_sanitize_error(e, url),
            )
            if file_path and file_path.exists():
                try:
                    file_path.unlink()
                except Exception:
                    pass
            if attempt < max_retries:
                continue
            return last_result

        except Exception as e:
            if file_path and file_path.exists():
                try:
                    file_path.unlink()
                except Exception:
                    pass
            return DownloadResult(
                file_path="", file_name=filename or "", file_size=0,
                content_type=None, success=False, error=_sanitize_error(e, url),
            )

    return last_result if last_result else DownloadResult(
        file_path="", file_name=filename or "", file_size=0,
        content_type=None, success=False,
        error=f"Download failed after {max_retries + 1} attempts: {last_error or 'Unknown'}",
    )


@mcp.tool()
async def download_files(
    urls: Annotated[List[str], Field(description="List of URLs to download")],
    timeout: Annotated[int | None, Field(description="Timeout per file in seconds (auto if not set)", ge=1, le=300)] = None,
    max_size_mb: Annotated[int, Field(description="Max file size in MB (default: 500)", ge=1, le=5000)] = MAX_FILE_SIZE_MB,
) -> DownloadResponse:
    """Download files from URLs to local filesystem (~/Downloads/mcp_downloads)."""
    output_dir = str(DEFAULT_DOWNLOAD_DIR)
    if len(urls) > MAX_URLS_PER_REQUEST:
        raise ValueError(f"Maximum {MAX_URLS_PER_REQUEST} URLs per request")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_DOWNLOADS)

    async def download_with_limit(url: str) -> DownloadResult:
        file_timeout = timeout if timeout is not None else _auto_determine_timeout(url)
        async with semaphore:
            return await _download_single_file_internal(url, output_dir, None, file_timeout, max_size_mb)

    tasks = [download_with_limit(url) for url in urls]
    results = await asyncio.gather(*tasks, return_exceptions=False)
    success_count = sum(1 for r in results if r.success)
    return DownloadResponse(results=results, success_count=success_count, failed_count=len(results) - success_count)


# --------------------------------------------------------------------------- #
#  Entrypoint                                                                 #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    mcp.run(transport="stdio")