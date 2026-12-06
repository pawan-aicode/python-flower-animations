# Python Flower Animations

Two flower bouquets grown entirely from mathematics in Python. No images, no 3D models. Every petal, stem and leaf is a formula.

## Python Lily Flower

[![Lily animation preview](preview-lily.gif)](python-lily-flower.mp4)

Oriental lilies with ivory petals, violet hearts and procedural speckles. Tepals are parametric 3D surfaces, stems are Catmull-Rom splines swept into tapered tubes, leaves are folded lanceolate sheets and buds are lobed lathe surfaces.

Video: `python-lily-flower.mp4`

## Python Rose Flower

[![Rose animation preview](preview-rose.gif)](python-rose-flower.mp4)

Roses built from layered whorls of cupped parametric petals around a spiral heart. Outer petals open and roll back, inner petals stay tight like a real rose.

Video: `python-rose-flower.mp4`

## How the animation works

Both animations grow in stages. Stems and leaves first, then wireframe lining, then colouring fills in, then lighting and shine, and the final reveal. A small lighting model combines diffuse, fill, subsurface glow and specular shine. Glowing roses and drifting dust fill the background.

## Run it

```bash
pip install -r requirements.txt
python lily.py
python rose.py
```

Each script renders its animation at 1080x1920, 30 fps, 13 seconds.
