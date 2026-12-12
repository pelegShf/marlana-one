"""Unified MARLana One warm-ivory drafting-paper theme for all rollout videos.

Matches the MARLana One website palette (#fffdf0 ivory paper, #eeeee2 grid,
#080808 ink, #326868 deep teal, #754d27 umber, #bf3928 vermilion, #638e83 sage)
across MPE2, VMAS, and MaMuJoCo environments.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# MARLana One warm-ivory engineering paper palette (1:1 with web/index.html)
BG_PAPER = (255, 253, 240)       # #fffdf0
GRID_MINOR = (238, 236, 224)     # #eeece0
GRID_MAJOR = (214, 212, 198)     # #d6d4c6
BOUND_RULE = (188, 186, 172)     # #bcbcac
INK = (8, 8, 8)                  # #080808
HUD_BG = (255, 253, 240, 230)    # #fffdf0 translucent
HUD_BORDER = (8, 8, 8, 220)
HUD_ACCENT = (99, 142, 131)      # #638e83 sage

# Exact series palette from the Sample Efficiency chart
AGENT_PALETTE = [
    (50, 104, 104),   # #326868 deep teal
    (117, 77, 39),    # #754d27 warm umber
    (60, 90, 130),    # #3c5a82 slate blue
    (107, 76, 122),   # #6b4c7a muted plum
    (79, 109, 58),    # #4f6d3a olive
    (191, 57, 40),    # #bf3928 vermilion
]

GOAL_COLOR = (50, 118, 96)       # deep sage
PACKAGE_COLOR = (191, 57, 40)    # #bf3928 vermilion
LANDMARK_COLOR = (191, 57, 40)   # #bf3928 vermilion
BEAM_COLOR = (24, 26, 24)        # sharp ink beam
FLOOR_COLOR = (235, 232, 218)    # warm paper slab
FLOOR_LINE = (165, 162, 148)


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def apply_mujoco_theme(model: Any) -> None:
    """Restyle MuJoCo skybox, floor grid, and geom textures to MARLana One warm ivory."""
    try:
        for i in range(int(model.ntex)):
            name = model.tex(i).name
            adr = int(model.tex_adr[i])
            w = int(model.tex_width[i])
            h = int(model.tex_height[i])
            c = int(model.tex_nchannel[i])
            if c != 3:
                continue
            size = w * h * c
            tex = model.tex_data[adr : adr + size].reshape(h, w, 3)

            if name == "" or "sky" in name.lower():
                # Soft warm-ivory studio skybox
                grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
                top = np.array([249, 246, 232], dtype=np.float32)
                bot = np.array([236, 233, 218], dtype=np.float32)
                tex[:] = np.clip(top * (1.0 - grad) + bot * grad, 0, 255).astype(np.uint8)
            elif "plane" in name.lower():
                # Warm drafting-paper floor with crisp subtle gridlines
                tex[:] = [242, 239, 224]
                tex[0:2, :, :] = [208, 204, 188]
                tex[:, 0:2, :] = [208, 204, 188]
                tex[h // 2 : h // 2 + 1, :, :] = [224, 220, 204]
                tex[:, w // 2 : w // 2 + 1, :] = [224, 220, 204]
            elif "geom" in name.lower():
                # Crisp deep teal + charcoal industrial robot finish
                tex[:] = [50, 104, 104]
        # Reduce harsh floor reflectance so grid stays crisp like paper
        for i in range(int(model.nmat)):
            if "plane" in model.mat(i).name.lower():
                model.mat_reflectance[i] = 0.04
    except Exception:
        pass


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, ...],
    width: int = 2,
    dash: int = 10,
    gap: int = 8,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-3:
        return
    dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line(
            [(x0 + dx * pos, y0 + dy * pos), (x0 + dx * end, y0 + dy * end)],
            fill=color,
            width=width,
        )
        pos += dash + gap


def _draw_reticle(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[int, int, int],
    label: str | None = None,
    font: ImageFont.ImageFont | None = None,
) -> None:
    draw.ellipse(
        [cx - radius, cy - radius, cx + radius, cy + radius],
        outline=color,
        width=3,
    )
    ir = max(4.0, radius * 0.25)
    draw.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], fill=color)
    tick = radius * 0.45
    draw.line([(cx - radius - tick, cy), (cx - radius + 4, cy)], fill=color, width=2)
    draw.line([(cx + radius - 4, cy), (cx + radius + tick, cy)], fill=color, width=2)
    draw.line([(cx, cy - radius - tick), (cx, cy - radius + 4)], fill=color, width=2)
    draw.line([(cx, cy + radius - 4), (cx, cy + radius + tick)], fill=color, width=2)
    if label and font is not None:
        draw.text((cx + radius + 8, cy - radius - 4), label, fill=color, font=font)


def _draw_rotated_rect(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    half_l: float,
    half_w: float,
    rot: float,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
) -> None:
    cos_r, sin_r = math.cos(rot), math.sin(rot)
    corners_local = [
        (-half_l, -half_w),
        (half_l, -half_w),
        (half_l, half_w),
        (-half_l, half_w),
    ]
    pts = [
        (cx + lx * cos_r - ly * sin_r, cy - (lx * sin_r + ly * cos_r))
        for lx, ly in corners_local
    ]
    draw.polygon(pts, fill=fill, outline=outline)


def add_hud_overlay(
    frame: np.ndarray,
    *,
    task_id: str,
    step: int,
    max_steps: int,
    cum_return: float,
) -> np.ndarray:
    """Stamp a crisp warm-ivory MARLana One telemetry tag onto any RGB frame."""
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(11)

    text = f"{task_id.upper()}  |  STEP {step:04d}/{max_steps}  |  RET {cum_return:+7.1f}"
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 9, 5
    x0, y0 = 10, 10
    draw.rectangle(
        [x0, y0, x0 + tw + pad_x * 2 + 10, y0 + th + pad_y * 2],
        fill=HUD_BG,
        outline=HUD_BORDER,
        width=1,
    )
    draw.ellipse([x0 + 7, y0 + pad_y + 3, x0 + 12, y0 + pad_y + 8], fill=HUD_ACCENT)
    draw.text((x0 + pad_x + 9, y0 + pad_y - 1), text, fill=INK, font=font)

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


class Instrument2DRenderer:
    """2x-supersampled warm-ivory drafting-paper 2D renderer with motion trails."""

    def __init__(self, width: int = 640, height: int = 368, trail_len: int = 16) -> None:
        self.width = width
        self.height = height
        self.ss = 2
        self.w2 = width * self.ss
        self.h2 = height * self.ss
        self.trail_len = trail_len
        self._trails: dict[str, deque[tuple[float, float]]] = {}
        self._font_sm = _load_font(18)

    def reset(self) -> None:
        self._trails.clear()

    def _new_canvas(self) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        img = Image.new("RGB", (self.w2, self.h2), BG_PAPER)
        draw = ImageDraw.Draw(img)
        step_px = 64
        for x in range(0, self.w2, step_px):
            draw.line([(x, 0), (x, self.h2)], fill=GRID_MINOR, width=1)
        for y in range(0, self.h2, step_px):
            draw.line([(0, y), (self.w2, y)], fill=GRID_MINOR, width=1)
        draw.line([(self.w2 // 2, 0), (self.w2 // 2, self.h2)], fill=GRID_MAJOR, width=2)
        draw.line([(0, self.h2 // 2), (self.w2, self.h2 // 2)], fill=GRID_MAJOR, width=2)
        return img, draw

    def _finish(self, img: Image.Image) -> np.ndarray:
        small = img.resize((self.width, self.height), Image.Resampling.LANCZOS)
        return np.asarray(small, dtype=np.uint8)

    def render_mpe(
        self,
        world: Any,
        *,
        task_id: str,
        step: int,
        max_steps: int,
        cum_return: float,
    ) -> np.ndarray:
        img, draw = self._new_canvas()

        # Fixed, steady world scale (no per-frame zoom jitter!)
        # MPE landmarks spawn in [-1, 1]; viewport shows y in [-1.55, 1.55], x in [-2.7, 2.7]
        world_half_y = 1.55
        scale = (self.h2 * 0.48) / world_half_y
        cx, cy = self.w2 / 2.0, self.h2 / 2.0

        def to_px(p: np.ndarray) -> tuple[float, float]:
            return (cx + float(p[0]) * scale, cy - float(p[1]) * scale)

        # Draw crisp [-1, 1] arena reference square
        bx0, by0 = to_px(np.array([-1.0, 1.0]))
        bx1, by1 = to_px(np.array([1.0, -1.0]))
        draw.rectangle([bx0, by0, bx1, by1], outline=BOUND_RULE, width=2)

        # Draw landmarks
        lm_px = []
        for i, lm in enumerate(world.landmarks):
            px, py = to_px(lm.state.p_pos)
            lm_px.append((px, py))
            rad = max(14.0, float(getattr(lm, "size", 0.05)) * scale * 1.1)
            _draw_reticle(draw, px, py, rad, LANDMARK_COLOR, label=f"L{i}", font=self._font_sm)

        # Draw subtle dashed lines from each agent to its nearest landmark
        for ag in world.agents:
            ap = to_px(ag.state.p_pos)
            if lm_px:
                nearest = min(lm_px, key=lambda lp: (lp[0] - ap[0]) ** 2 + (lp[1] - ap[1]) ** 2)
                _draw_dashed_line(draw, ap, nearest, color=(190, 188, 174), width=2, dash=10, gap=10)

        # Draw trails & agents
        for i, ag in enumerate(world.agents):
            color = AGENT_PALETTE[i % len(AGENT_PALETTE)]
            key = f"ag_{i}"
            trail = self._trails.setdefault(key, deque(maxlen=self.trail_len))
            pt = to_px(ag.state.p_pos)
            trail.append(pt)

            pts = list(trail)
            for j in range(1, len(pts)):
                alpha = j / len(pts)
                c = tuple(int(BG_PAPER[k] + (color[k] - BG_PAPER[k]) * alpha * 0.65) for k in range(3))
                draw.line([pts[j - 1], pts[j]], fill=c, width=max(2, int(6 * alpha)))

            # Clamp indicator inside viewport edge if agent wanders far out
            px, py = pt
            margin = 26.0
            clamped_x = max(margin, min(self.w2 - margin, px))
            clamped_y = max(margin + 36.0, min(self.h2 - margin, py))
            rad = max(18.0, float(getattr(ag, "size", 0.15)) * scale * 0.72)

            draw.ellipse(
                [clamped_x - rad, clamped_y - rad, clamped_x + rad, clamped_y + rad],
                fill=color,
                outline=INK,
                width=3,
            )

            vel = np.asarray(ag.state.p_vel, dtype=np.float64)
            if np.linalg.norm(vel) > 0.05:
                vx = clamped_x + float(vel[0]) * scale * 0.22
                vy = clamped_y - float(vel[1]) * scale * 0.22
                draw.line([(clamped_x, clamped_y), (vx, vy)], fill=INK, width=3)

            draw.text((clamped_x - 10, clamped_y - 10), f"A{i}", fill=BG_PAPER, font=self._font_sm)

        frame = self._finish(img)
        return add_hud_overlay(frame, task_id=task_id, step=step, max_steps=max_steps, cum_return=cum_return)

    def render_vmas(
        self,
        world: Any,
        *,
        task_id: str,
        step: int,
        max_steps: int,
        cum_return: float,
    ) -> np.ndarray:
        img, draw = self._new_canvas()

        y_semi = float(getattr(world, "y_semidim", None) or 1.2)
        scale = (self.h2 * 0.41) / max(y_semi, 1.0)
        cx, cy = self.w2 / 2.0, self.h2 * 0.52

        def to_px(p: np.ndarray) -> tuple[float, float]:
            return (cx + float(p[0]) * scale, cy - float(p[1]) * scale)

        # 1. Floor / boxes / balance beam
        for ent in world.landmarks:
            shape = getattr(ent, "shape", None)
            sname = type(shape).__name__ if shape is not None else "Sphere"
            pos = ent.state.pos[0].detach().cpu().numpy()
            px, py = to_px(pos)
            rot = float(ent.state.rot[0].item()) if hasattr(ent.state, "rot") else 0.0

            if sname == "Box":
                half_l = max(8.0, float(getattr(shape, "length", 0.4)) * scale * 0.5)
                half_w = max(8.0, float(getattr(shape, "width", 0.2)) * scale * 0.5)
                is_floor = getattr(ent, "name", "") == "floor"
                fill = FLOOR_COLOR if is_floor else PACKAGE_COLOR
                outline = FLOOR_LINE if is_floor else INK
                _draw_rotated_rect(draw, px, py, half_l, half_w, rot, fill=fill, outline=outline)
            elif sname == "Line":
                half_l = max(12.0, float(getattr(shape, "length", 0.8)) * scale * 0.5)
                half_w = 5.5
                _draw_rotated_rect(draw, px, py, half_l, half_w, rot, fill=BEAM_COLOR, outline=INK)

        # 2. Goals & spherical packages
        for ent in world.landmarks:
            shape = getattr(ent, "shape", None)
            sname = type(shape).__name__ if shape is not None else "Sphere"
            if sname in ("Box", "Line"):
                continue
            pos = ent.state.pos[0].detach().cpu().numpy()
            px, py = to_px(pos)
            rad = max(14.0, float(getattr(shape, "radius", 0.05)) * scale)
            name = getattr(ent, "name", "")
            if "goal" in name.lower():
                _draw_reticle(draw, px, py, rad * 1.15, GOAL_COLOR, label="GOAL", font=self._font_sm)
            else:
                trail = self._trails.setdefault(f"lm_{name}", deque(maxlen=self.trail_len))
                trail.append((px, py))
                pts = list(trail)
                for j in range(1, len(pts)):
                    alpha = j / len(pts)
                    c = tuple(int(BG_PAPER[k] + (PACKAGE_COLOR[k] - BG_PAPER[k]) * alpha * 0.6) for k in range(3))
                    draw.line([pts[j - 1], pts[j]], fill=c, width=max(2, int(5 * alpha)))
                draw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=PACKAGE_COLOR, outline=INK, width=3)

        # 3. Agents with trails & IDs
        for i, ag in enumerate(world.agents):
            color = AGENT_PALETTE[i % len(AGENT_PALETTE)]
            pos = ag.state.pos[0].detach().cpu().numpy()
            px, py = to_px(pos)
            trail = self._trails.setdefault(f"ag_{i}", deque(maxlen=self.trail_len))
            trail.append((px, py))
            pts = list(trail)
            for j in range(1, len(pts)):
                alpha = j / len(pts)
                c = tuple(int(BG_PAPER[k] + (color[k] - BG_PAPER[k]) * alpha * 0.65) for k in range(3))
                draw.line([pts[j - 1], pts[j]], fill=c, width=max(2, int(5 * alpha)))

            shape = getattr(ag, "shape", None)
            rad = max(14.0, float(getattr(shape, "radius", 0.035)) * scale * 1.25)
            draw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=color, outline=INK, width=3)
            draw.text((px - 10, py + rad + 5), f"A{i}", fill=INK, font=self._font_sm)

        frame = self._finish(img)
        return add_hud_overlay(frame, task_id=task_id, step=step, max_steps=max_steps, cum_return=cum_return)

    def render_lbf(
        self,
        field: np.ndarray,
        players: list[Any],
        *,
        last_actions: list[int] | None = None,
        task_id: str,
        step: int,
        max_steps: int,
        cum_return: float,
    ) -> np.ndarray:
        """Render Level-Based Foraging grid in the MARLana One warm-ivory instrument theme."""
        img, draw = self._new_canvas()
        rows, cols = field.shape

        # Centered square tactical grid with generous margin for HUD
        margin_top = 82
        margin_bot = 36
        grid_px = min(self.w2 - 120, self.h2 - margin_top - margin_bot)
        cell = grid_px / max(rows, cols)
        gx0 = (self.w2 - cell * cols) * 0.5
        gy0 = margin_top + (self.h2 - margin_top - margin_bot - cell * rows) * 0.5
        gx1 = gx0 + cell * cols
        gy1 = gy0 + cell * rows

        # Crisp paper grid surface
        draw.rectangle([gx0, gy0, gx1, gy1], fill=(255, 254, 246), outline=INK, width=3)
        for r in range(1, rows):
            y = gy0 + r * cell
            draw.line([(gx0, y), (gx1, y)], fill=GRID_MAJOR, width=2)
        for c in range(1, cols):
            x = gx0 + c * cell
            draw.line([(x, gy0), (x, gy1)], fill=GRID_MAJOR, width=2)

        def cell_center(r: int, c: int) -> tuple[float, float]:
            return gx0 + (c + 0.5) * cell, gy0 + (r + 0.5) * cell

        # Food targets (vermilion diamonds with level badge)
        for r in range(rows):
            for c in range(cols):
                lvl = int(field[r, c])
                if lvl <= 0:
                    continue
                cx, cy = cell_center(r, c)
                rad = cell * 0.32
                pts = [(cx, cy - rad), (cx + rad, cy), (cx, cy + rad), (cx - rad, cy)]
                draw.polygon(pts, fill=GOAL_COLOR, outline=INK)
                draw.line(pts + [pts[0]], fill=INK, width=3)
                draw.text((cx - 10, cy - 8), f"L{lvl}", fill=(255, 253, 240), font=self._font_sm)

        # Agents with motion trails, level badges, and load-action ring
        for i, p in enumerate(players):
            color = AGENT_PALETTE[i % len(AGENT_PALETTE)]
            pr, pc = int(p.position[0]), int(p.position[1])
            px, py = cell_center(pr, pc)
            trail = self._trails.setdefault(f"lbf_ag_{i}", deque(maxlen=14))
            trail.append((px, py))
            tpts = list(trail)
            for j in range(1, len(tpts)):
                alpha = j / len(tpts)
                tc = tuple(int(BG_PAPER[k] + (color[k] - BG_PAPER[k]) * alpha * 0.6) for k in range(3))
                draw.line([tpts[j - 1], tpts[j]], fill=tc, width=max(2, int(6 * alpha)))

            rad = cell * 0.34
            # Highlight ring when executing LOAD (action == 5)
            if last_actions is not None and i < len(last_actions) and int(last_actions[i]) == 5:
                draw.ellipse(
                    [px - rad - 9, py - rad - 9, px + rad + 9, py + rad + 9],
                    outline=GOAL_COLOR,
                    width=4,
                )
            draw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=color, outline=INK, width=3)
            draw.text((px - 10, py - 14), f"A{i}", fill=(255, 253, 240), font=self._font_sm)
            draw.text((px - 10, py + 1), f"L{int(p.level)}", fill=(255, 253, 240), font=self._font_sm)

        frame = self._finish(img)
        return add_hud_overlay(frame, task_id=task_id, step=step, max_steps=max_steps, cum_return=cum_return)
