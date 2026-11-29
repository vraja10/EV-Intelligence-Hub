"""Lightweight pure-Python PDF report generator for EV Intelligence Hub."""

from __future__ import annotations

from datetime import datetime


def _pdf_escape(text: str) -> str:
    """Escape characters for PDF literal strings and keep ASCII-safe output."""
    safe = text.encode("latin-1", "replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_line(text: str, max_chars: int = 88) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= max_chars:
            current += " " + word
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def generate_pdf_report(
    report_title: str,
    sections: list[tuple[str, list[str]]],
) -> bytes:
    """Generate a valid multi-page PDF 1.4 document from structured text sections."""
    page_lines: list[list[tuple[str, int, str]]] = [[]]
    y = 755
    margin_bottom = 55

    def add_line(text: str, size: int = 10, font: str = "F1", gap: int = 14) -> None:
        nonlocal y
        if y < margin_bottom:
            page_lines.append([])
            y = 755
        page_lines[-1].append((text, size, font, y))
        y -= gap

    add_line(report_title, size=16, font="F2", gap=20)
    add_line(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | EV Intelligence Hub",
        size=9,
        font="F1",
        gap=18,
    )

    for heading, lines in sections:
        add_line("", size=8, font="F1", gap=6)
        add_line(heading, size=12, font="F2", gap=16)
        for raw in lines:
            for wrapped in _wrap_line(raw):
                add_line(wrapped, size=10, font="F1", gap=13)

    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: F1 Helvetica, 4: F2 Helvetica-Bold
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    page_obj_ids = []
    content_obj_ids = []
    next_id = 5
    for _ in page_lines:
        page_obj_ids.append(next_id)
        content_obj_ids.append(next_id + 1)
        next_id += 2

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_ids)} >>\nendobj\n".encode("latin-1"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    objects.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n")

    for pid, cid, lines_on_page in zip(page_obj_ids, content_obj_ids, page_lines):
        stream_cmds = ["BT"]
        for text, size, font, pos_y in lines_on_page:
            stream_cmds.append(f"/{font} {size} Tf")
            stream_cmds.append(f"1 0 0 1 50 {pos_y} Tm")
            stream_cmds.append(f"({_pdf_escape(text)}) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1")

        page_obj = (
            f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {cid} 0 R >>\nendobj\n"
        ).encode("latin-1")
        content_obj = (
            f"{cid} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(pdf)
