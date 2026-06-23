"""Generate the app icon (blue rounded square + white waveform) as icon.ico and icon.png."""
from PIL import Image, ImageDraw

SIZE = 1024
BG_TOP = (38, 166, 240)      # azure
BG_BOTTOM = (24, 119, 219)   # deeper blue
WHITE = (255, 255, 255)


def rounded_rect_mask(size, radius):
    mask = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    return mask


def vertical_gradient(size, top, bottom):
    grad = Image.new("RGB", (size, size), top)
    d = ImageDraw.Draw(grad)
    for y in range(size):
        t = y / (size - 1)
        r = int(top[0] + (bottom[0] - top[0]) * t)
        g = int(top[1] + (bottom[1] - top[1]) * t)
        b = int(top[2] + (bottom[2] - top[2]) * t)
        d.line([(0, y), (size, y)], fill=(r, g, b))
    return grad


def build():
    base = vertical_gradient(SIZE, BG_TOP, BG_BOTTOM).convert("RGBA")
    mask = rounded_rect_mask(SIZE, radius=int(SIZE * 0.22))
    icon = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    icon.paste(base, (0, 0), mask)

    d = ImageDraw.Draw(icon)
    # White waveform bars (centered, symmetric heights)
    heights = [0.20, 0.40, 0.62, 0.85, 0.62, 0.40, 0.20]
    n = len(heights)
    bar_w = int(SIZE * 0.072)
    gap = int(SIZE * 0.045)
    total_w = n * bar_w + (n - 1) * gap
    x = (SIZE - total_w) // 2
    cy = SIZE // 2
    for h in heights:
        bar_h = int(SIZE * 0.5 * h)
        d.rounded_rectangle(
            [x, cy - bar_h, x + bar_w, cy + bar_h],
            radius=bar_w // 2, fill=WHITE
        )
        x += bar_w + gap

    icon.save("icon.png")
    sizes = [(s, s) for s in (16, 24, 32, 48, 64, 128, 256)]
    icon.save("icon.ico", sizes=sizes)
    print("Wrote icon.ico and icon.png")


if __name__ == "__main__":
    build()
