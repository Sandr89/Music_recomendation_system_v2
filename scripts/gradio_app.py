"""
Localhost UI: upload MP3 (or other audio), run MERT + CLAP + fusion, show top-5 FAISS neighbors with players.

Uses Gradio (good fit for ML demos: file upload + Audio components + minimal boilerplate).

Run from project root:

    python scripts/gradio_app.py

Optional:

    python scripts/gradio_app.py --index_dir artifacts/faiss_final/weighted --server_port 7860
"""

from __future__ import annotations

import argparse
import traceback
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr

from src.recommend_upload import RecommendationResult, recommend_for_uploaded_audio


def _upload_to_path(upload: object) -> Path:
    """Gradio Audio/File with type='filepath' usually passes a str path."""
    if upload is None:
        raise ValueError("Файл не завантажено.")
    if isinstance(upload, str) and upload.strip():
        return Path(upload)
    if isinstance(upload, dict):
        p = upload.get("path") or upload.get("name")
        if p:
            return Path(str(p))
    name = getattr(upload, "name", None)
    if name:
        return Path(str(name))
    raise ValueError(f"Невідомий тип завантаження: {type(upload)}")


def _format_markdown(result: RecommendationResult) -> str:
    q = result.query_analysis
    lines: list[str] = [
        "### Аналіз завантаженого треку",
        "",
        f"- **Audio encoder:** `{q.encoder_name}` (ембедінги для порівняння з базою)",
        f"- **Жанри (zero-shot CLAP):** `{q.genre_classifier_name}`",
        f"- **Стратегія злиття (як у FAISS-індексі):** `{q.fusion_strategy}`",
        f"- **Розмірність фінального вектора:** `{q.embedding_dim}`",
        "",
        "**Топ жанрових гіпотез (ймовірності з softmax по текстових промптах):**",
        "",
    ]
    for g, p in q.top_genres:
        lines.append(f"- **{g}** — {p:.3f}")
    lines.append("")
    lines.append(
        "*Примітка: для пошуку використовується той самий пайплайн, що й при побудові індексу "
        "(MERT + CLAP + fusion). Косинусна близькість відповідає inner product у FAISS.*"
    )
    if result.warnings:
        lines.extend(["", "#### Попередження", ""])
        lines.extend(f"- {w}" for w in result.warnings)
    return "\n".join(lines)


def _discover_faiss_indices(preferred: Path) -> tuple[list[str], str | None]:
    """Return (list of index paths, default path matching ``preferred`` if present)."""
    base = PROJECT_ROOT / "artifacts" / "faiss_final"
    paths: list[str] = []
    if base.is_dir():
        for sub in sorted(base.iterdir()):
            if sub.is_dir() and (sub / "index.faiss").is_file():
                paths.append(str(sub.resolve()))
    pref = preferred.resolve()
    default = next((p for p in paths if Path(p).resolve() == pref), None)
    if default is None and paths:
        default = paths[0]
    if not paths and (preferred / "index.faiss").is_file():
        paths = [str(pref)]
        default = paths[0]
    return paths, default


def _build_interface(index_dir: Path, metadata_csv: Path | None, top_k: int):
    index_dir = index_dir.resolve()
    index_choices, default_index = _discover_faiss_indices(index_dir)

    def run(upload: object, index_path: str | None) -> tuple:
        empty_audio = [None] * top_k
        idx = Path(index_path or "").resolve() if index_path else index_dir
        if not index_path and not index_choices:
            return ("Немає зібраних FAISS індексів у artifacts/faiss_final/. Запусти build_faiss_indices.py.", *empty_audio)
        if upload is None:
            return ("Завантажте аудіофайл (MP3 тощо).", *empty_audio)
        try:
            path = _upload_to_path(upload)
        except Exception as exc:
            return (f"Помилка шляху файлу: {exc}", *empty_audio)

        try:
            result = recommend_for_uploaded_audio(
                audio_path=path,
                index_dir=idx,
                metadata_csv=metadata_csv,
                project_root=PROJECT_ROOT,
                top_k=top_k,
            )
        except Exception:
            tb = traceback.format_exc()
            return (f"Помилка обробки:\n```\n{tb}\n```", *empty_audio)

        md = _format_markdown(result)
        md += "\n\n### Рекомендації з бази\n"
        for r in result.recommendations:
            tags = r.genre_tags.replace(";", ", ") if r.genre_tags else "—"
            md += f"\n**#{r.rank}** · `{r.track_id}` · score={r.score:.4f} · теги: {tags}\n"

        audios: list[str | None] = []
        for r in result.recommendations:
            p = r.audio_path
            audios.append(str(p) if p.is_file() else None)
        while len(audios) < top_k:
            audios.append(None)

        return (md, *audios[:top_k])

    title = "# Рекомендації музики (localhost prototype)"
    desc = (
        "Завантаж свій трек — моделі порахують **аудіо-ембедінги (MERT)** і **жанрові ймовірності (CLAP)**, "
        "потім покажемо **топ схожих** з локальної бази (FAISS). Нижче — плеєри для порівняння на слух."
    )

    with gr.Blocks(title="Music Recommender (local)") as demo:
        gr.Markdown(title)
        gr.Markdown(desc)
        index_select = gr.Dropdown(
            label="FAISS індекс (fusion strategy; каталог з index.faiss)",
            choices=index_choices if index_choices else [str(index_dir)],
            value=default_index or str(index_dir),
        )
        with gr.Row():
            upload = gr.Audio(
                sources=["upload"],
                type="filepath",
                label="Завантаж аудіо (MP3, WAV, …)",
            )
            go = gr.Button("Отримати топ рекомендації", variant="primary")

        analysis = gr.Markdown()
        gr.Markdown("### Прослухати рекомендовані треки з датасету")
        players = [gr.Audio(label=f"#{i}", type="filepath") for i in range(1, top_k + 1)]

        go.click(fn=run, inputs=[upload, index_select], outputs=[analysis, *players])

    return demo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gradio localhost UI for FAISS music recommendations.")
    p.add_argument(
        "--index_dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "faiss_final" / "weighted",
        help="Каталог з index.faiss та index_meta.json (за замовчуванням weighted).",
    )
    p.add_argument(
        "--metadata_csv",
        type=Path,
        default=None,
        help="Опційно: CSV з треками (якщо шлях у meta з іншої машини не існує).",
    )
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--server_name", type=str, default="127.0.0.1")
    p.add_argument("--server_port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="Публічне посилання Gradio (опційно).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.index_dir / "index.faiss").is_file():
        raise SystemExit(
            f"Не знайдено index.faiss у {args.index_dir}. Спочатку збери індекс (build_faiss_indices.py)."
        )
    demo = _build_interface(
        index_dir=args.index_dir,
        metadata_csv=args.metadata_csv,
        top_k=args.top_k,
    )
    demo.launch(server_name=args.server_name, server_port=args.server_port, share=args.share)


if __name__ == "__main__":
    main()
