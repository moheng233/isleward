from argparse import ArgumentParser
from math import ceil, exp
from pathlib import Path
from random import Random
from struct import pack
from zlib import compress, crc32

SIZE = 512
SIDE = 2 * SIZE


def shade(rgb, delta):
    return tuple(round(channel + delta) for channel in rgb)


def chunk(tag, data):
    return pack(">I", len(data)) + tag + data + pack(">I", crc32(tag + data))


class Tile:
    def __init__(self, base):
        self.rows = [bytearray(bytes(base) * SIDE) for _ in range(SIDE)]

    def polygon(self, color, points):
        edges = [(2 * x, 2 * y) for x, y in points]
        hits = {}
        for (x, y), (u, v) in zip(edges, edges[1:] + edges[:1]):
            for i in range(ceil(min(y, v) - 0.5), ceil(max(y, v) - 0.5)):
                p = x + (u - x) * (i + 0.5 - y) / (v - y)
                hits.setdefault(i, []).append(ceil(p - 0.5))

        # Wrap spans, not vertices, so a brush stroke can cross a tile edge.
        rgb = bytes(color)
        for i, xs in hits.items():
            row = self.rows[i % SIDE]
            xs.sort()
            for start, end in zip(xs[::2], xs[1::2]):
                a = start % SIDE
                b = a + end - start
                stop = min(b, SIDE)
                row[3*a:3*stop] = rgb * (stop - a)
                if b > SIDE:
                    row[:3*(b-SIDE)] = rgb * (b - SIDE)

    def rect(self, color, x, y, w, h):
        self.polygon(color, [(x, y), (x+w, y), (x+w, y+h), (x, y+h)])

    def stroke(self, color, x, y, w, h, bend):
        self.polygon(color, [
            (x, y), (x+0.18*w, y+0.6*bend+0.15*h), (x+0.42*w, y+bend),
            (x+w, y+0.22*bend), (x+0.68*w, y+0.68*bend+0.55*h),
            (x+0.43*w, y+bend+h), (x+0.2*w, y+0.6*bend+0.6*h),
        ])

    def save(self, path):
        linear = [v/12.92 if v <= 0.04045 else ((v+0.055)/1.055)**2.4
                  for v in (i/255 for i in range(256))]
        total = [0.0] * 3
        body = bytearray()
        for a, b in zip(self.rows[::2], self.rows[1::2]):
            assert len(a) == len(b) == 3 * SIDE
            body.append(0)
            for i in range(0, len(a), 6):
                for k in range(3):
                    j = i + k
                    value = (a[j] + a[j+3] + b[j] + b[j+3] + 2) // 4
                    body.append(value)
                    total[k] += linear[value]
        header = pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"sRGB", b"\0")
        path.write_bytes(png + chunk(b"IDAT", compress(body, 9)) + chunk(b"IEND", b""))
        print(path.name, "linear RGB:", [round(s / SIZE**2, 4) for s in total])


class LongGrain(Tile):
    def polygon(self, color, points):
        super().polygon(color, [(v, u) for u, v in points])

    def ribbon(self, color, points, offset, height):
        front = [(u, v + offset) for u, v in points]
        back = [(u, v + height * min(i/2, (len(front)-i-1)/3, 1))
                for i, (u, v) in enumerate(front)]
        self.polygon(color, front + back[::-1])


def oak():
    rng = Random(433)
    base = (166, 94, 55)
    tile = LongGrain(base)
    knots = [(118, 86, 0.77), (428, 219, 0.52), (210, 380, 1.2)]
    for j in range(34):
        y = j * SIZE / 34 + rng.uniform(-3, 3)
        x = rng.randrange(SIZE)
        width = rng.randrange(250, 486)
        points = []
        for i in range(17):
            u = x + i*width/16
            v = y + rng.uniform(-1.75, 1.75)
            for a, b, scale in knots:
                dx = ((u-a+256) % SIZE - 256) / (64*scale)
                dy = ((y-b+256) % SIZE - 256) / (35*scale)
                v += (17 if dy > 0 else -17) * scale * exp(-dx*dx-dy*dy)
            points.append((u, v))
        tile.ribbon(shade(base, rng.choice([6, -7, 9, -8])), points, 0, rng.uniform(4, 10))
        dark = shade(base, rng.choice([-19, -15, 18]))
        start = rng.randrange(4)
        tile.ribbon(dark, points[start:start+rng.randrange(5, 12)], -1.5, 2.5)
        glint = shade(base, rng.choice([12, -14]))
        start = rng.randrange(6, 11)
        tile.ribbon(glint, points[start:start+6], 12, 1.75)
    knot = [(-48, -2), (-26, 1), (-15, 7), (3, 8), (27, 2), (53, 1), (11, -2), (-7, -7), (-21, -5)]
    for (x, y, s), flip in zip(knots, [1, 1, -1]):
        tile.stroke(shade(base, -14), x-78*s, y+2*flip, 155*s, 3*flip, 11*s*flip)
        tile.stroke(shade(base, 13), x-51*s, y, 125*s, 3*flip, -11*s*flip)
        tile.polygon(shade(base, -24), [(x+s*u, y+s*flip*v) for u, v in knot])
        tile.stroke(shade(base, -7), x-25*s, y-2, 34*s, 3.5, 2.5)
    return tile


def timber():
    rng = Random(883)
    tile = Tile((139, 77, 43))
    joints = [3, 11, 6, 15, 8, 1, 10, 5]
    tones = [0, 9, -7, 1, -5, 7, -8, 4]
    for row, joint in enumerate(joints):
        x, y = joint*32, 64*row + 32
        base = shade((217, 159, 87), tones[row])
        tile.rect(base, x+1, y+1.25, 510, 61.5)
        tile.rect(shade(base, -28), x+1, y+1.25, 510, 2.25)
        tile.rect(shade(base, 27), x+1, y+59, 510, 3.75)
        tile.rect(shade(base, -22), x+1, y+2, 1.5, 60)
        tile.rect(shade(base, 14), x-3.5, y+2, 2.5, 60)
        for i in range(6):
            u = x + rng.randrange(18, 321)
            grain = shade(base, rng.choice([-16, -11, 12, 16]))
            tile.stroke(grain, u, y+6+9*i, rng.randrange(66, 171), rng.uniform(3, 6), rng.uniform(-3, 3))
            tile.stroke(shade(base, rng.choice([-12, 9])), u+31, y+11+9*i, rng.randrange(30, 92), 1.5, 0)
        for dx in [-13, 13]:
            for dy in [16, 48]:
                tile.rect(shade(base, 25), x+dx-2, y+dy-3, 4, 5)
                tile.rect(shade(base, -46), x+dx-2, y+dy-1.5, 4, 3.5)
    return tile


def steel():
    tile = Tile((42, 61, 83))
    corner = [(4.5, 10), (4.5, 26), (26, 4.5), (10, 4.5)]
    for i, tone in enumerate([0, -4, 5, -2]):
        x, y = 128 + (i % 2)*256, (i // 2)*256
        base = shade((75, 109, 139), tone)
        for inset, cut, delta in [(1.25, 6, -14), (2.75, 5, 27), (4.5, 5, 0)]:
            a, b = inset, 256 - inset
            outline = [(a, a+cut), (a+cut, a), (b-cut, a), (b, a+cut),
                       (b, b-cut), (b-cut, b), (a+cut, b), (a, b-cut)]
            tile.polygon(shade(base, delta), [(x+u, y+v) for u, v in outline])
        tile.rect(shade(base, 32), x+12, y+251.5, 232, 2)
        tile.rect(shade(base, -15), x+11, y+3, 234, 1.5)
        for u, sx in [(x, 1), (x+256, -1)]:
            for v, sy in [(y, 1), (y+256, -1)]:
                tile.polygon(shade(base, -10), [(u+sx*a, v+sy*b) for a, b in corner])
                cx, cy = u + sx*14, v + sy*14
                tile.rect(shade(base, 26), cx-3, cy-4, 6, 6)
                tile.rect(shade(base, -44), cx-3, cy-2.5, 6, 5.5)
    return tile


def facets(tile, rng, base, nx, ny, spread):
    w, h = SIZE/nx, SIZE/ny
    nodes = [[(rng.uniform(-0.38, 0.38)*w, rng.uniform(-0.35, 0.35)*h)
              for _ in range(nx)] for _ in range(ny)]

    def point(i, j):
        u, v = nodes[j % ny][i % nx]
        return i*w + u, j*h + v

    for j in range(ny):
        for i in range(nx):
            a, b, c, d = point(i, j), point(i+1, j), point(i+1, j+1), point(i, j+1)
            mid = rng.randint(-spread, spread)
            if rng.random() < 0.5:
                a, b, c, d = b, c, d, a
            tile.polygon(shade(base, mid), [a, b, c])
            tile.polygon(shade(base, mid + rng.randint(-spread//2, spread//2)), [c, d, a])


def chips(tile, rng, base, count, size):
    for _ in range(count):
        x, y = rng.randrange(SIZE), rng.randrange(SIZE)
        for _ in range(rng.randint(1, 3)):
            w = size * rng.uniform(0.23, 1.15)
            h = w * rng.uniform(0.4, 0.75)
            tone = rng.choice([-24, -13, 17, 22])
            a, b, c = (x+0.18*w, y+0.73*h), (x+0.68*w, y+h), (x+w, y+0.3*h)
            tile.polygon(shade(base, tone), [(x, y), a, b, c, (x+0.72*w, y-0.1*h)])
            if w > 8:
                tile.polygon(shade(base, tone+10), [a, b, c, (x+0.56*w, y+0.53*h)])
            x += w + rng.uniform(2, 9)
            y += rng.uniform(-11, 12)


def rock():
    rng = Random(777)
    base = (123, 133, 145)
    tile = Tile(base)
    facets(tile, rng, base, 5, 8, 9)
    for _ in range(17):
        x, y = rng.randrange(SIZE), rng.randrange(SIZE)
        w = rng.uniform(31, 135)
        h = w * rng.uniform(0.14, 0.4)
        dx = w * rng.choice([1, -1])
        a, b = rng.uniform(0.11, 0.43), rng.uniform(0.41, 1.3)
        tile.polygon(shade(base, -12), [
            (x, y), (x+a*dx, y+0.8*h), (x+0.81*dx, y+h), (x+dx, y+b*h), (x+0.69*dx, y-0.12*h),
        ])
        tile.polygon(shade(base, 10), [(x+a*dx, y+0.79*h), (x+0.47*dx, y+1.08*h), (x+0.81*dx, y+h)])
    chips(tile, rng, base, 23, 15)
    return tile


def soil():
    rng = Random(409)
    base = (157, 104, 78)
    tile = Tile(base)
    facets(tile, rng, base, 9, 19, 5)
    chips(tile, rng, base, 158, 13)
    return tile


def grass():
    rng = Random(61)
    tile = Tile((121, 177, 80))
    for _ in range(76):
        color = rng.choice([(113, 173, 82), (128, 181, 80), (118, 174, 79), (128, 179, 77)])
        x, y = rng.randrange(SIZE), rng.randrange(SIZE)
        for _ in range(rng.randint(2, 6)):
            w = rng.uniform(22, 78)
            h = w * rng.uniform(0.34, 0.82)
            tile.polygon(color, [
                (x, y), (x-0.2*w, y+0.45*h), (x+0.3*w, y+h),
                (x+0.85*w, y+0.84*h), (x+w, y+0.24*h), (x+0.48*w, y-0.14*h),
            ])
            x += rng.uniform(-20, 34)
            y += rng.uniform(-20, 32)
    for _ in range(88):
        x, y = rng.randrange(SIZE), rng.randrange(SIZE)
        direction = rng.choice([-1, 1])
        bright = rng.choice([(151, 194, 89), (108, 164, 78), (146, 190, 80), (166, 202, 87)])
        for _ in range(rng.randint(2, 4)):
            w = rng.uniform(4, 11)
            h = w * rng.uniform(0.75, 1.3)
            dx = direction * w
            color = rng.choice([(94, 159, 76), bright, bright])
            tile.polygon(color, [(x, y), (x+0.16*dx, y+0.58*h), (x+dx, y+h), (x+0.51*dx, y+0.13*h)])
            x += direction * rng.uniform(4, 9)
            y += rng.uniform(-4, 3)
    return tile


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    materials = {"oak-solid": oak, "timber-panel": timber, "steel-panel": steel,
                 "rock": rock, "soil": soil, "grass": grass}
    for name, paint in materials.items():
        paint().save(output / f"{name}.png")
