#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
SURNAME_PARTICLES = {"de", "del", "la", "las", "los", "el", "y"}
COMPOUND_NAME_ALIASES = {
    ("maria", "isabel"): "maribel",
    ("joaquin", "manuel"): "joaquinma",
    ("maria", "rosario"): "charo",
}
BACKGROUND_REMOVAL_EXCEPTIONS = {
    "diaz torres gema",
    "gonzalez macias rocio de la salud",
}

MM_PER_INCH = 25.4


@dataclass(frozen=True)
class Person:
    surnames: str
    name: str
    position: str

    @property
    def display_name(self) -> str:
        return f"{self.name} {self.surnames}".strip()


@dataclass(frozen=True)
class Match:
    person: Person
    photo: Path | None


@dataclass(frozen=True)
class GenerationContext:
    matches: list[Match]
    present: list[Match]
    missing: list[Person]
    use_rembg: bool
    use_opencv: bool


@dataclass(frozen=True)
class LayoutArea:
    x: int
    y: int
    width: int
    height: int


def normalize(text: str) -> str:
    text = text.replace("ñ", "n").replace("Ñ", "N")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def first_word(text: str) -> str:
    cleaned = normalize(text)
    return cleaned.split()[0] if cleaned else ""


def surname_words(text: str) -> list[str]:
    words = normalize(text).split()
    return [word for word in words if word not in SURNAME_PARTICLES]


def name_words(text: str) -> list[str]:
    words = normalize(text).split()
    useful_words = [word for word in words if word not in SURNAME_PARTICLES]
    joined_names = ["".join(useful_words)] if len(useful_words) > 1 else []
    aliases = [
        alias
        for compound, alias in COMPOUND_NAME_ALIASES.items()
        if all(part in useful_words for part in compound)
    ]
    return list(dict.fromkeys(useful_words + joined_names + aliases))


def read_people(csv_path: Path) -> list[Person]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        people = []
        for row in reader:
            surnames = (row.get("Apellidos") or "").strip()
            name = (row.get("Nombre") or "").strip()
            position = (row.get("Especialidad / Puesto") or "").strip()
            if surnames or name:
                people.append(Person(surnames=surnames, name=name, position=position))
        return people


def photo_sort_key(path: Path, prefer: str) -> tuple[int, int, int, str]:
    path_text = normalize(str(path))
    png_first = 0 if path.suffix.lower() == ".png" else 1
    preferred = 0 if normalize(prefer) in path_text else 1
    # Prefer newer folders when names are repeated across years.
    years = [int(y) for y in re.findall(r"20\d{2}", str(path))]
    newest_first = -max(years) if years else 0
    return (png_first, preferred, newest_first, str(path).lower())


def build_photo_index(photo_root: Path, prefer: str) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for photo in photo_root.rglob("*"):
        if not photo.is_file() or photo.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        stem = photo.stem
        stem = re.sub(r"_editad[ao]s?_carnet$", "", stem, flags=re.IGNORECASE)
        stem = re.sub(r"\s*\(\d+\)$", "", stem)
        stem = stem.replace("_", " ")
        norm_stem = normalize(stem)
        if not norm_stem:
            continue
        index.setdefault(norm_stem, []).append(photo)

        if "," in stem:
            surname_part, name_part = stem.split(",", 1)
            compact_key = f"{first_word(surname_part)} {first_word(name_part)}".strip()
            if compact_key:
                index.setdefault(compact_key, []).append(photo)
        else:
            parts = norm_stem.split()
            if len(parts) >= 2:
                index.setdefault(f"{parts[0]} {parts[-1]}", []).append(photo)

    for key in index:
        index[key] = sorted(set(index[key]), key=lambda p: photo_sort_key(p, prefer))
    return index


def find_photo(person: Person, index: dict[str, list[Path]], prefer: str) -> Path | None:
    full_key = normalize(f"{person.surnames}, {person.name}")
    alt_full_key = normalize(f"{person.surnames} {person.name}")
    short_key = f"{first_word(person.surnames)} {first_word(person.name)}".strip()
    surnames = surname_words(person.surnames)
    names = name_words(person.name)

    for key in (full_key, alt_full_key, short_key):
        if key and key in index:
            return index[key][0]

    # Last-resort match: any surname + any part of a compound given name.
    # This handles files saved as first_name_surname or second_name_surname.
    if surnames and names:
        candidates = []
        for key, paths in index.items():
            tokens = set(key.split())
            if any(name in tokens for name in names) and any(surname in tokens for surname in surnames):
                candidates.extend(paths)
        if candidates:
            return sorted(set(candidates), key=lambda p: photo_sort_key(p, prefer))[0]

    return None


def should_remove_background(person: Person) -> bool:
    person_key = normalize(f"{person.surnames} {person.name}")
    return person_key not in BACKGROUND_REMOVAL_EXCEPTIONS


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def color_distance(left: tuple[int, int, int], right: tuple[int, int, int]) -> int:
    return max(abs(left[channel] - right[channel]) for channel in range(3))


def edge_background_color(image: Image.Image) -> tuple[int, int, int]:
    rgb = image.convert("RGB")
    width, height = rgb.size
    samples = [
        rgb.getpixel((0, 0)),
        rgb.getpixel((width - 1, 0)),
        rgb.getpixel((0, height - 1)),
        rgb.getpixel((width - 1, height - 1)),
    ]
    return tuple(sorted(channel)[len(channel) // 2] for channel in zip(*samples))


def make_edge_background_transparent(image: Image.Image, tolerance: int) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGBA")
    if image.getbbox() is None:
        return image

    alpha = image.getchannel("A")
    if alpha.getextrema()[0] < 255:
        return image

    rgb = image.convert("RGB")
    width, height = rgb.size
    background = edge_background_color(rgb)
    pixels = rgb.load()
    alpha_pixels = alpha.load()
    stack = []

    for x in range(width):
        stack.append((x, 0))
        stack.append((x, height - 1))
    for y in range(height):
        stack.append((0, y))
        stack.append((width - 1, y))

    while stack:
        x, y = stack.pop()
        if x < 0 or y < 0 or x >= width or y >= height:
            continue
        if alpha_pixels[x, y] == 0:
            continue
        if color_distance(pixels[x, y], background) > tolerance:
            continue

        alpha_pixels[x, y] = 0
        stack.extend(((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)))

    image.putalpha(alpha)
    return image


def crop_empty_edges(image: Image.Image) -> Image.Image:
    alpha = image.getchannel("A")
    bbox = alpha.getbbox()
    return image.crop(bbox) if bbox else image


@lru_cache(maxsize=1)
def rembg_cpu_session():
    from rembg.session_factory import new_session

    return new_session(providers=["CPUExecutionProvider"])


def remove_background_with_rembg(image: Image.Image) -> Image.Image:
    try:
        from rembg import remove
    except ImportError:
        return image

    try:
        original = image.convert("RGBA")
        mask_source = remove(original, session=rembg_cpu_session()).convert("RGBA")
        original.putalpha(mask_source.getchannel("A"))
        return original
    except Exception:
        return image


def detect_face_box(image: Image.Image) -> tuple[int, int, int, int] | None:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    rgb = image.convert("RGB")
    array = np.array(rgb)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        return None

    min_face_size = max(24, min(rgb.size) // 9)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(min_face_size, min_face_size),
    )
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
    return int(x), int(y), int(x + w), int(y + h)


def alpha_content_box(image: Image.Image) -> tuple[int, int, int, int] | None:
    if image.mode != "RGBA":
        return None
    alpha = image.getchannel("A")
    if alpha.getextrema()[0] == 255:
        return None
    return alpha.getbbox()


def compute_vertical_crop_top(
    face_top: int,
    face_bottom: int,
    new_h: int,
    content_box: tuple[int, int, int, int] | None = None,
) -> int:
    face_center_y = (face_top + face_bottom) // 2
    preferred_face_y = int(new_h * 0.32)
    top = face_center_y - preferred_face_y

    if content_box is not None:
        hair_top = content_box[1]
        max_top_for_hair = max(0, hair_top - int(new_h * 0.04))
        max_top_for_face = max(0, face_top - int(new_h * 0.12))
        upper_top = min(max_top_for_hair, max_top_for_face)
        lower_top_for_chin = face_bottom - int(new_h * 0.86)
        top = min(top, upper_top)
        if lower_top_for_chin <= upper_top:
            top = max(top, lower_top_for_chin)
        else:
            top = upper_top

    return max(0, top)


def crop_to_aspect(
    image: Image.Image,
    target_ratio: float,
    face_box: tuple[int, int, int, int] | None,
    content_box: tuple[int, int, int, int] | None,
) -> Image.Image:
    src_w, src_h = image.size
    src_ratio = src_w / src_h

    if src_ratio < target_ratio:
        new_h = max(1, int(src_w / target_ratio))
        if face_box:
            _, face_top, _, face_bottom = face_box
            top = compute_vertical_crop_top(face_top, face_bottom, new_h, content_box)
            top = max(0, min(top, src_h - new_h))
        else:
            top = max(0, (content_box[1] - int(new_h * 0.04)) if content_box else 0)
            top = min(top, src_h - new_h)
        return image.crop((0, top, src_w, top + new_h))

    if src_ratio > target_ratio:
        new_w = max(1, int(src_h * target_ratio))
        if face_box:
            face_left, _, face_right, _ = face_box
            face_center_x = (face_left + face_right) // 2
            left = face_center_x - new_w // 2
            left = max(0, min(left, src_w - new_w))
        else:
            left = max(0, (src_w - new_w) // 2)
        return image.crop((left, 0, left + new_w, src_h))

    return image


def normalize_portrait(image: Image.Image, use_opencv: bool, normalize_photos: bool) -> Image.Image:
    alpha = image.getchannel("A") if image.mode == "RGBA" else None
    if not normalize_photos:
        return image
    if not use_opencv:
        normalized = ImageOps.autocontrast(image.convert("RGB"), cutoff=1)
        if alpha is not None:
            normalized.putalpha(alpha)
        return normalized

    try:
        import cv2
        import numpy as np
    except ImportError:
        normalized = ImageOps.autocontrast(image.convert("RGB"), cutoff=1)
        if alpha is not None:
            normalized.putalpha(alpha)
        return normalized

    rgb = image.convert("RGB")
    array = np.array(rgb)
    lab = cv2.cvtColor(array, cv2.COLOR_RGB2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    normalized = cv2.merge((clahe.apply(lightness), a_channel, b_channel))
    result = cv2.cvtColor(normalized, cv2.COLOR_LAB2RGB)
    portrait = Image.fromarray(result)
    if alpha is not None:
        portrait.putalpha(alpha)
    return portrait


def crop_from_bottom_to_fill(
    image: Image.Image,
    target_size: tuple[int, int],
    background_tolerance: int,
    use_rembg: bool,
    use_edge_cleanup: bool,
    use_opencv: bool,
    normalize_photos: bool,
) -> Image.Image:
    target_w, target_h = target_size
    max_work_size = max(target_w, target_h) * 4
    image = ImageOps.exif_transpose(image)
    if max(image.size) > max_work_size:
        image.thumbnail((max_work_size, max_work_size), Image.Resampling.LANCZOS)

    if use_rembg:
        image = remove_background_with_rembg(image)
    if use_edge_cleanup:
        image = make_edge_background_transparent(image, background_tolerance)
    else:
        image = image.convert("RGBA")
    image = crop_empty_edges(image)
    target_ratio = target_w / target_h
    face_box = detect_face_box(image) if use_opencv else None
    content_box = alpha_content_box(image)
    image = crop_to_aspect(image, target_ratio, face_box, content_box)

    image = image.resize(target_size, Image.Resampling.LANCZOS)
    image = image.convert("RGBA")
    return normalize_portrait(image, use_opencv, normalize_photos)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int, max_lines: int, start_size: int, bold: bool = True) -> tuple[ImageFont.ImageFont, list[str]]:
    for size in range(start_size, 10, -1):
        font = load_font(size, bold=bold)
        lines = wrap_text(draw, text, font, max_width)
        if len(lines) <= max_lines and all(draw.textbbox((0, 0), line, font=font)[2] <= max_width for line in lines):
            return font, lines
    font = load_font(11, bold=bold)
    lines = wrap_text(draw, text, font, max_width)
    return font, lines[:max_lines]


def draw_centered_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.ImageFont,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    line_gap: int,
) -> None:
    x1, y1, x2, y2 = box
    line_boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    line_heights = [line_box[3] - line_box[1] for line_box in line_boxes]
    total_h = sum(line_heights) + line_gap * max(0, len(lines) - 1)
    text_y = y1 + max(0, (y2 - y1 - total_h) // 2)

    for line, line_box, line_h in zip(lines, line_boxes, line_heights):
        text_w = line_box[2] - line_box[0]
        draw.text((x1 + (x2 - x1 - text_w) // 2, text_y), line, fill=fill, font=font)
        text_y += line_h + line_gap


def choose_grid(count: int, area_w: int, area_h: int, photo_ratio: float, label_ratio: float, gap: int) -> tuple[int, int, int, int, int, int]:
    best = None
    for cols in range(1, count + 1):
        rows = math.ceil(count / cols)
        cell_w = (area_w - gap * (cols - 1)) // cols
        cell_h = (area_h - gap * (rows - 1)) // rows
        if cell_w <= 0 or cell_h <= 0:
            continue
        label_h = max(34, int(cell_h * label_ratio))
        photo_h = cell_h - label_h
        photo_w = min(cell_w, int(photo_h * photo_ratio))
        photo_h = int(photo_w / photo_ratio)
        if photo_w <= 0 or photo_h <= 0:
            continue
        score = photo_w * photo_h
        # Mildly favor balanced grids.
        balance_penalty = abs((cols / rows) - (area_w / area_h)) * 100
        candidate = (score - balance_penalty, cols, rows, cell_w, cell_h, photo_w, photo_h)
        if best is None or candidate > best:
            best = candidate
    if best is None:
        raise ValueError("No usable grid could be calculated")
    _, cols, rows, cell_w, cell_h, photo_w, photo_h = best
    return cols, rows, cell_w, cell_h, photo_w, photo_h


def build_background2_row_counts(count: int) -> list[int]:
    if count <= 0:
        return []
    row_counts = [22, 22, 22, 22, 20, 18, 16]
    total = sum(row_counts)
    if total < count:
        for idx in range(len(row_counts)):
            if total >= count:
                break
            row_counts[idx] += 1
            total += 1
    elif total > count:
        for idx in range(len(row_counts) - 1, -1, -1):
            if total <= count:
                break
            if row_counts[idx] > 1:
                row_counts[idx] -= 1
                total -= 1
    return row_counts[: max(1, min(len(row_counts), 7))]


def is_jose_tito(person: Person) -> bool:
    return normalize(f"{person.surnames} {person.name}") == "gutierrez de la rosa jose tito"


def name_font_scale_for_background(background_path: Path) -> float:
    return 1.6


def custom_layout_area_for_background(
    background: Image.Image,
    background_path: Path,
) -> LayoutArea | None:
    if normalize(background_path.stem) != "background2":
        return None

    width, height = background.size
    margin_left = int(width * 0.018)
    margin_right = int(width * 0.018)
    margin_top = int(height * 0.12)
    margin_bottom = int(height * 0.08)
    return LayoutArea(margin_left, margin_top, width - margin_left - margin_right, height - margin_top - margin_bottom)


def draw_person_card(
    canvas: Image.Image,
    person: Person,
    photo: Path | None,
    box: tuple[int, int, int, int],
    photo_size: tuple[int, int],
    background_tolerance: int,
    use_rembg: bool,
    use_opencv: bool,
    normalize_photos: bool,
    name_font_scale: float = 2.0,
) -> None:
    x, y, cell_w, cell_h = box
    photo_w, photo_h = photo_size
    draw = ImageDraw.Draw(canvas)
    photo_x = x + (cell_w - photo_w) // 2
    photo_y = y

    if photo is not None:
        remove_background = should_remove_background(person)
        portrait = crop_from_bottom_to_fill(
            Image.open(photo),
            photo_size,
            background_tolerance,
            use_rembg and remove_background,
            remove_background,
            use_opencv,
            normalize_photos,
        )
        canvas.paste(portrait, (photo_x, photo_y), portrait.getchannel("A"))

        if is_jose_tito(person):
            label_box = (
                photo_x + 4,
                photo_y + photo_h + 6,
                photo_x + photo_w - 4,
                photo_y + photo_h + int(photo_h * 0.18),
            )
            draw.rounded_rectangle(label_box, radius=6, fill=(255, 255, 255), outline=(220, 220, 220))
            font_size = max(20, int(photo_h * 0.085 * name_font_scale))
            font, lines = fit_font(draw, person.name, max(22, int(photo_w * 0.94)), 2, font_size, bold=True)
            draw_centered_lines(draw, lines, font, label_box, (20, 26, 38), max(2, int(photo_h * 0.01)))
            return
    else:
        placeholder_box = (photo_x, photo_y, photo_x + photo_w, photo_y + photo_h)
        draw.rounded_rectangle(placeholder_box, radius=10, fill=(248, 248, 244))
        missing_name = person.display_name
        missing_position = person.position.strip()
        name_font_size = max(18, int(photo_h * 0.08 * name_font_scale))
        position_font_size = max(11, int(photo_h * 0.045))
        name_font, name_lines = fit_font(draw, missing_name, max(24, int(photo_w * 0.94)), 3, name_font_size, bold=True)
        position_font, position_lines = fit_font(draw, missing_position, max(24, int(photo_w * 0.94)), 2, position_font_size, bold=False)

        line_gap = max(3, int(photo_h * 0.02))
        name_area = (photo_x + 12, photo_y + int(photo_h * 0.16), photo_x + photo_w - 12, photo_y + int(photo_h * 0.52))
        draw_centered_lines(draw, name_lines, name_font, name_area, (32, 38, 48), line_gap)

        if position_lines:
            position_area = (photo_x + 12, photo_y + int(photo_h * 0.55), photo_x + photo_w - 12, photo_y + photo_h - 12)
            draw_centered_lines(draw, position_lines, position_font, position_area, (78, 84, 96), max(2, line_gap - 1))
        return

    label_y = photo_y + photo_h
    label_h = cell_h - photo_h

    max_text_w = max(22, int(photo_w * 0.94))
    base_size = max(18, int(label_h * 0.44 * name_font_scale))
    font, lines = fit_font(draw, person.name, max_text_w, 2, base_size, bold=True)
    line_boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    line_heights = [box[3] - box[1] for box in line_boxes]
    total_h = sum(line_heights) + max(2, int(label_h * 0.08)) * max(0, len(lines) - 1)
    text_y = label_y + max(4, (label_h - total_h) // 2)

    for line, text_box, line_h in zip(lines, line_boxes, line_heights):
        text_w = text_box[2] - text_box[0]
        draw.text((photo_x + (photo_w - text_w) // 2, text_y), line, fill=(20, 26, 38), font=font)
        text_y += line_h + max(2, int(label_h * 0.08))


def write_missing_report(path: Path, missing: list[Person]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for person in missing:
            handle.write(f"{person.surnames};{person.name};{person.position}\n")


def target_print_pixels(width_mm: float, height_mm: float, min_dpi: int) -> tuple[int, int]:
    return (
        round(width_mm / MM_PER_INCH * min_dpi),
        round(height_mm / MM_PER_INCH * min_dpi),
    )


def prepare_print_background(background: Image.Image, args: argparse.Namespace) -> Image.Image:
    target_w, target_h = target_print_pixels(args.print_width_mm, args.print_height_mm, args.min_dpi)
    if background.width >= target_w and background.height >= target_h:
        return background
    scale = max(target_w / background.width, target_h / background.height)
    new_size = (round(background.width * scale), round(background.height * scale))
    return background.resize(new_size, Image.Resampling.LANCZOS)


def print_dpi_for_image(image: Image.Image, width_mm: float, height_mm: float) -> tuple[float, float]:
    return (
        image.width / (width_mm / MM_PER_INCH),
        image.height / (height_mm / MM_PER_INCH),
    )


def median_background_color(image: Image.Image) -> tuple[int, int, int]:
    rgb = image.convert("RGB")
    median_channels = []
    midpoint = (rgb.width * rgb.height) // 2
    for channel in rgb.split():
        running = 0
        for value, count in enumerate(channel.histogram()):
            running += count
            if running >= midpoint:
                median_channels.append(value)
                break
    return tuple(median_channels)


def smooth_busy(values: list[float], radius: int = 2) -> list[float]:
    if not values:
        return []
    smoothed = []
    for idx in range(len(values)):
        start = max(0, idx - radius)
        end = min(len(values), idx + radius + 1)
        smoothed.append(max(values[start:end]))
    return smoothed


def first_busy_index(values: list[float], threshold: float, start: int, stop: int) -> int | None:
    for idx in range(max(0, start), min(len(values), stop)):
        if values[idx] >= threshold:
            return idx
    return None


def last_busy_index(values: list[float], threshold: float, start: int, stop: int) -> int | None:
    for idx in range(min(len(values), stop) - 1, max(0, start) - 1, -1):
        if values[idx] >= threshold:
            return idx
    return None


def automatic_layout_area(background: Image.Image, args: argparse.Namespace) -> LayoutArea:
    width, height = background.size
    if args.layout == "manual":
        margin_left = int(width * args.margin_x)
        margin_right = int(width * args.margin_x)
        margin_top = int(height * args.margin_top)
        margin_bottom = int(height * args.margin_bottom)
        return LayoutArea(
            margin_left,
            margin_top,
            width - margin_left - margin_right,
            height - margin_top - margin_bottom,
        )

    analysis_w = min(420, width)
    analysis_h = max(1, round(height * analysis_w / width))
    analysis = background.resize((analysis_w, analysis_h), Image.Resampling.BILINEAR).convert("RGB")
    base_color = median_background_color(analysis)
    pixels = analysis.load()
    busy = [[False] * analysis_w for _ in range(analysis_h)]

    for y in range(analysis_h):
        for x in range(analysis_w):
            is_busy = color_distance(pixels[x, y], base_color) >= args.auto_background_threshold
            busy[y][x] = is_busy

    def row_busy_fraction(x1: int, x2: int) -> list[float]:
        x1 = max(0, min(x1, analysis_w - 1))
        x2 = max(x1 + 1, min(x2, analysis_w))
        return [sum(1 for x in range(x1, x2) if busy[y][x]) / (x2 - x1) for y in range(analysis_h)]

    top_row_busy = smooth_busy(
        row_busy_fraction(int(analysis_w * 0.12), int(analysis_w * 0.88)),
        radius=max(1, analysis_h // 120),
    )
    bottom_row_busy = smooth_busy(
        row_busy_fraction(int(analysis_w * 0.03), int(analysis_w * 0.97)),
        radius=max(1, analysis_h // 120),
    )
    top_search_stop = max(1, int(analysis_h * args.auto_top_search))
    bottom_search_start = min(analysis_h - 1, int(analysis_h * args.auto_bottom_search_start))
    top_busy = last_busy_index(top_row_busy, args.auto_row_busy, 0, top_search_stop)
    bottom_busy = first_busy_index(bottom_row_busy, args.auto_row_busy, bottom_search_start, analysis_h)

    padding_x = max(8, int(width * args.auto_padding_x))
    padding_y = max(8, int(height * args.auto_padding_y))
    area_y = int((top_busy + 1) * height / analysis_h) + padding_y if top_busy is not None else int(height * args.margin_top)
    area_bottom = int(bottom_busy * height / analysis_h) - padding_y if bottom_busy is not None else height - int(height * args.margin_bottom)

    min_area_h = int(height * args.auto_min_height)
    if args.auto_min_height > 0 and area_bottom - area_y < min_area_h:
        fallback_top = int(height * args.margin_top)
        fallback_bottom = height - int(height * args.margin_bottom)
        area_y = min(area_y, fallback_top)
        area_bottom = max(area_bottom, fallback_bottom)

    area_y = max(0, min(area_y, height - 1))
    area_bottom = max(area_y + 1, min(area_bottom, height))

    y1 = max(0, int(area_y * analysis_h / height))
    y2 = min(analysis_h, max(y1 + 1, int(area_bottom * analysis_h / height)))
    busy_cols = []
    for x in range(analysis_w):
        col_count = sum(1 for y in range(y1, y2) if busy[y][x])
        busy_cols.append(col_count / (y2 - y1))
    col_busy = smooth_busy(busy_cols, radius=max(1, analysis_w // 240))

    left_search_stop = max(1, int(analysis_w * args.auto_side_search))
    right_search_start = min(analysis_w - 1, int(analysis_w * (1 - args.auto_side_search)))
    left_busy = last_busy_index(col_busy, args.auto_col_busy, 0, left_search_stop)
    right_busy = first_busy_index(col_busy, args.auto_col_busy, right_search_start, analysis_w)

    area_x = int((left_busy + 1) * width / analysis_w) + padding_x if left_busy is not None else int(width * args.margin_x)
    area_right = int(right_busy * width / analysis_w) - padding_x if right_busy is not None else width - int(width * args.margin_x)

    min_area_w = int(width * args.auto_min_width)
    if args.auto_min_width > 0 and area_right - area_x < min_area_w:
        fallback_left = int(width * args.margin_x)
        fallback_right = width - int(width * args.margin_x)
        area_x = min(area_x, fallback_left)
        area_right = max(area_right, fallback_right)

    area_x = max(0, min(area_x, width - 1))
    area_right = max(area_x + 1, min(area_right, width))
    return LayoutArea(area_x, area_y, area_right - area_x, area_bottom - area_y)


def build_generation_context(args: argparse.Namespace) -> GenerationContext:
    csv_path = Path(args.csv)
    photo_root = Path(args.photos)

    people = read_people(csv_path)
    photo_index = build_photo_index(photo_root, args.prefer)
    matches = [Match(person, find_photo(person, photo_index, args.prefer)) for person in people]
    present = [match for match in matches if match.photo is not None]
    missing = [match.person for match in matches if match.photo is None]
    use_rembg = args.remove_background in {"auto", "rembg"}
    use_opencv = args.face_crop in {"auto", "opencv"}
    return GenerationContext(
        matches=matches,
        present=present,
        missing=missing,
        use_rembg=use_rembg,
        use_opencv=use_opencv,
    )


def background_files(args: argparse.Namespace) -> list[Path]:
    backgrounds_dir = Path(args.backgrounds_dir)
    if backgrounds_dir.exists():
        backgrounds = sorted(
            path
            for path in backgrounds_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if backgrounds:
            return backgrounds
    return [Path(args.background)]


def output_path_for_background(background_path: Path, args: argparse.Namespace, multiple: bool) -> Path:
    output_path = Path(args.output)
    if not multiple:
        return output_path

    output_dir = Path(args.output_dir)
    suffix = output_path.suffix or ".png"
    return output_dir / f"{output_path.stem}_{background_path.stem}{suffix}"


def generate_single_orla(
    args: argparse.Namespace,
    context: GenerationContext,
    background_path: Path,
    output_path: Path,
) -> tuple[tuple[float, float], LayoutArea]:
    background = Image.open(background_path).convert("RGB")
    background = prepare_print_background(background, args)
    width, height = background.size
    custom_layout = custom_layout_area_for_background(background, background_path)
    layout_area = custom_layout if custom_layout is not None else automatic_layout_area(background, args)
    area_x = layout_area.x
    area_y = layout_area.y
    area_w = layout_area.width
    area_h = layout_area.height
    gap = max(14, int(min(width, height) * args.gap) + 6)

    if custom_layout is not None:
        row_counts = build_background2_row_counts(len(context.matches))
        row_h = max(62, int((area_h - gap * (len(row_counts) - 1)) / len(row_counts)))
        label_h = max(22, int(row_h * args.label_ratio))
        base_photo_h = max(22, int((row_h - label_h) * 0.66))
        placed = 0
        start_x = area_x
        start_y = area_y - int(height * 0.01)

        for row_idx, row_count in enumerate(row_counts):
            if row_count <= 0:
                continue
            available_w = max(1, area_w - gap * max(0, row_count - 1))
            photo_w = max(24, min(int(available_w / row_count) + 6, int(base_photo_h * args.photo_ratio) + 6))
            photo_h = max(24, int(photo_w / args.photo_ratio))
            if photo_h > base_photo_h:
                photo_h = base_photo_h
                photo_w = max(24, int(photo_h * args.photo_ratio))
            row_w = row_count * photo_w + max(0, row_count - 1) * gap
            row_x = start_x + (area_w - row_w) // 2
            y = start_y + row_idx * (row_h + gap)

            for col_idx in range(row_count):
                if placed >= len(context.matches):
                    break
                match = context.matches[placed]
                x = row_x + col_idx * (photo_w + gap)
                draw_person_card(
                    background,
                    match.person,
                    match.photo,
                    (x, y, photo_w, row_h),
                    (photo_w, photo_h),
                    args.background_tolerance,
                    context.use_rembg,
                    context.use_opencv,
                    args.normalize_photos,
                    name_font_scale_for_background(background_path),
                )
                placed += 1
    else:
        cols, rows, cell_w, cell_h, photo_w, photo_h = choose_grid(
            len(context.matches),
            area_w,
            area_h,
            photo_ratio=args.photo_ratio,
            label_ratio=args.label_ratio,
            gap=gap,
        )

        used_w = cols * cell_w + (cols - 1) * gap
        used_h = rows * cell_h + (rows - 1) * gap
        start_x = area_x + (area_w - used_w) // 2
        start_y = area_y + (area_h - used_h) // 2

        for idx, match in enumerate(context.matches):
            row = idx // cols
            col = idx % cols
            items_in_row = cols if row < rows - 1 else len(context.matches) - row * cols
            row_w = items_in_row * cell_w + max(0, items_in_row - 1) * gap
            row_x = start_x + (used_w - row_w) // 2
            x = row_x + col * (cell_w + gap)
            y = start_y + row * (cell_h + gap)
            draw_person_card(
                background,
                match.person,
                match.photo,
                (x, y, cell_w, cell_h),
                (photo_w, photo_h),
                args.background_tolerance,
                context.use_rembg,
                context.use_opencv,
                args.normalize_photos,
                name_font_scale_for_background(background_path),
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print_dpi = print_dpi_for_image(background, args.print_width_mm, args.print_height_mm)
    background.save(output_path, quality=95, dpi=print_dpi)
    return print_dpi, layout_area


def generate_orla(args: argparse.Namespace) -> None:
    context = build_generation_context(args)
    backgrounds = background_files(args)
    multiple = len(backgrounds) > 1
    generated: list[tuple[Path, tuple[float, float], LayoutArea]] = []

    for background_path in backgrounds:
        output_path = output_path_for_background(background_path, args, multiple)
        print_dpi, layout_area = generate_single_orla(args, context, background_path, output_path)
        generated.append((output_path, print_dpi, layout_area))

    write_missing_report(Path(args.missing_report), context.missing)

    for output_path, _, layout_area in generated:
        print(
            f"Orla generated: {output_path} "
            f"(layout: x={layout_area.x}, y={layout_area.y}, "
            f"w={layout_area.width}, h={layout_area.height})"
        )
    print(f"Backgrounds used: {len(backgrounds)}")
    print(f"CSV entries: {len(context.matches)}")
    print(f"Photos placed: {len(context.present)}")
    print(f"Missing photos: {len(context.missing)}")
    print(f"Missing report: {args.missing_report}")
    print(f"Print size: {args.print_width_mm:g} x {args.print_height_mm:g} mm")
    if generated:
        print_dpi = generated[0][1]
        print(f"Print resolution: {print_dpi[0]:.0f} x {print_dpi[1]:.0f} dpi")
    print(f"Background removal: {args.remove_background}")
    print(f"Face crop: {args.face_crop}")
    print(f"Photo color normalization: {'on' if args.normalize_photos else 'off'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a staff orla from a CSV, a background and a photo folder.")
    parser.add_argument("--csv", default="lista_personal.csv", help="CSV file with Apellidos;Nombre;Especialidad / Puesto")
    parser.add_argument("--photos", default="Fotos", help="Root folder containing staff photos")
    parser.add_argument("--background", default="background.png", help="Background image for the orla")
    parser.add_argument("--backgrounds-dir", default="Backgrounds", help="Folder with background images. When it contains images, one orla is generated per background")
    parser.add_argument("--output", default="orla_generada.png", help="Output image path")
    parser.add_argument("--output-dir", default="Orlas", help="Folder used when generating one output per background")
    parser.add_argument("--missing-report", default="fotos_no_encontradas.txt", help="Report with CSV entries without photo")
    parser.add_argument("--prefer", default="2026", help="Prefer photos whose path contains this text")
    parser.add_argument("--margin-x", type=float, default=0.03, help="Horizontal margin as a fraction of background width")
    parser.add_argument("--margin-top", type=float, default=0.115, help="Top margin as a fraction of background height")
    parser.add_argument("--margin-bottom", type=float, default=0.06, help="Bottom margin as a fraction of background height")
    parser.add_argument("--gap", type=float, default=0.007, help="Gap between cells as a fraction of the smallest background side")
    parser.add_argument("--layout", choices=("auto", "manual"), default="auto", help="Automatically fit the staff grid to the clean area of each background, or use manual margins")
    parser.add_argument("--auto-background-threshold", type=int, default=20, help="Color difference used to detect decorations/text in automatic layout")
    parser.add_argument("--auto-row-busy", type=float, default=0.003, help="Minimum busy row fraction used to reserve top/bottom decorated areas")
    parser.add_argument("--auto-col-busy", type=float, default=0.08, help="Minimum busy column fraction used to reserve side decorated areas")
    parser.add_argument("--auto-padding-x", type=float, default=0.018, help="Extra horizontal padding after detected background decorations")
    parser.add_argument("--auto-padding-y", type=float, default=0.018, help="Extra vertical padding after detected background decorations")
    parser.add_argument("--auto-top-search", type=float, default=0.42, help="Top fraction of the background searched for header decoration")
    parser.add_argument("--auto-bottom-search-start", type=float, default=0.45, help="Height fraction where footer decoration search starts")
    parser.add_argument("--auto-side-search", type=float, default=0.18, help="Side fraction of the selected layout area searched for borders/decorations")
    parser.add_argument("--auto-min-width", type=float, default=0, help="Minimum automatic layout width before falling back toward manual margins")
    parser.add_argument("--auto-min-height", type=float, default=0, help="Minimum automatic layout height before falling back toward manual margins")
    parser.add_argument("--photo-ratio", type=float, default=0.75, help="Photo width/height ratio. 0.75 means 3:4")
    parser.add_argument("--label-ratio", type=float, default=0.16, help="Part of each cell reserved for the name label")
    parser.add_argument("--background-tolerance", type=int, default=24, help="Tolerance used to make plain edge backgrounds transparent")
    parser.add_argument("--remove-background", choices=("auto", "rembg", "edge"), default="auto", help="Use rembg when available, force rembg, or only use edge-color cleanup")
    parser.add_argument("--face-crop", choices=("auto", "opencv", "off"), default="auto", help="Use OpenCV face detection to keep faces inside the portrait crop")
    parser.add_argument("--normalize-photos", action="store_true", help="Apply OpenCV light/contrast normalization. Disabled by default to preserve photo style")
    parser.add_argument("--print-width-mm", type=float, default=420, help="Printed width in millimeters. A3 landscape is 420")
    parser.add_argument("--print-height-mm", type=float, default=297, help="Printed height in millimeters. A3 landscape is 297")
    parser.add_argument("--min-dpi", type=int, default=300, help="Minimum print resolution. Backgrounds below this are upscaled")
    return parser.parse_args()


if __name__ == "__main__":
    generate_orla(parse_args())
