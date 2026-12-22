"""The icon of the app, drawn here: a plug whose cable is a pulse. The repository holds no pictures.

    python -m medgemma_tools.icon icon.icns         or .ico, .png: the ending says which system it is for
"""
import sys

SIZE = 1024
TOP, BOTTOM = (18, 140, 126), (8, 74, 99)                        # of the ground, from green to blue


def draw(size=SIZE):
    """the icon as a PIL image: white on a ground with round corners, clear around it as the icons of a Mac are"""
    from PIL import Image, ImageDraw
    n, scale = SIZE * 2, 2                                       # drawn twice as large: the edges come out smooth
    box = lambda *xy: [scale * v for v in xy]  # noqa: E731
    ramp = Image.linear_gradient('L').resize((n, n))
    ground = Image.composite(Image.new('RGB', (n, n), BOTTOM), Image.new('RGB', (n, n), TOP), ramp)
    corners = Image.new('L', (n, n), 0)
    ImageDraw.Draw(corners).rounded_rectangle(box(100, 100, 924, 924), scale * 186, fill=255)
    icon = Image.new('RGBA', (n, n), (0, 0, 0, 0))
    icon.paste(ground, (0, 0), corners)
    pen, white = ImageDraw.Draw(icon), (255, 255, 255, 255)
    for x in (404, 564):                                         # the prongs
        pen.rounded_rectangle(box(x, 214, x + 56, 390), scale * 28, fill=white)
    pen.rounded_rectangle(box(344, 340, 680, 541), scale * 36, fill=white, corners=(True, True, False, False))       # the plug: straight above, round below
    pen.pieslice(box(344, 372, 680, 708), 0, 180, fill=white)
    cable, left, right = [(512, 690), (512, 776)], [(512, 776), (400, 776), (356, 690), (300, 846), (262, 776), (176, 776)], [(512, 776), (848, 776)]
    for path in (cable, left, right):
        pen.line([scale * v for point in path for v in point], fill=white, width=scale * 34, joint='curve')
        for x, y in path:                                        # round ends and corners
            pen.ellipse(box(x - 17, y - 17, x + 17, y + 17), fill=white)
    return icon.resize((size, size), Image.LANCZOS)


def save(path):
    """an icon file with all the sizes its system asks for"""
    icon = draw()
    if str(path).endswith('.ico'):
        icon.save(path, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    else:
        icon.save(path)                                          # .icns: Pillow makes the smaller ones
    return path


if __name__ == '__main__':
    print(save(sys.argv[1]))
