#!/usr/bin/env python3
"""Generate the flying_field world: grass ground model, runway, trees, buildings, pylons.

Writes models/flying_field_ground (texture, mesh, model files) and worlds/flying_field.sdf.
Deterministic (fixed seeds). Run from anywhere with the repository root as argument:

    python3 tools/make_flying_field.py .
"""
import math, os, struct, sys, zlib
import numpy as np

GZ = sys.argv[1]
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- grass texture (tileable)
def periodic_noise(n, falloff, seed):
    r = np.random.default_rng(seed)
    spectrum = np.fft.fft2(r.normal(size=(n, n)))
    f = np.fft.fftfreq(n)
    k = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2); k[0, 0] = 1.0
    field = np.real(np.fft.ifft2(spectrum / k ** falloff))
    return (field - field.mean()) / field.std()

N = 512
coarse = periodic_noise(N, 1.6, 1)       # patches
fine = periodic_noise(N, 0.6, 2)         # blades
specks = periodic_noise(N, 0.2, 3)
medium = periodic_noise(N, 1.0, 4)
t = np.clip(0.5 + 0.06 * coarse + 0.09 * medium + 0.13 * fine, 0, 1)[..., None]
dark, light = np.array([0.16, 0.30, 0.09]), np.array([0.38, 0.52, 0.18])
img = dark + t * (light - dark)
dry = np.clip((medium - 1.6) * 0.4, 0, 0.2)[..., None]            # a few dry spots
img = img * (1 - dry) + np.array([0.50, 0.46, 0.26]) * dry
img = img * (1 + 0.08 * np.clip(specks, -2, 2)[..., None])
rgb = (np.clip(img, 0, 1) * 255).astype(np.uint8)

def write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = b''.join(b'\x00' + rgb[y].tobytes() for y in range(h))
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b''))

ground = os.path.join(GZ, 'models', 'flying_field_ground')
os.makedirs(os.path.join(ground, 'meshes'), exist_ok=True)
os.makedirs(os.path.join(ground, 'materials', 'textures'), exist_ok=True)
write_png(os.path.join(ground, 'materials', 'textures', 'grass.png'), rgb)

# ---------------------------------------------------------------- ground mesh, 2 km, one texture repeat every 20 m
size, repeat = 2000.0, 2000.0 / 20.0
h = size / 2
with open(os.path.join(ground, 'meshes', 'ground.obj'), 'w') as f:
    f.write('# flying_field ground: 2 km square, texture repeated every 20 m\n')
    for x, y in ((-h, -h), (h, -h), (h, h), (-h, h)):
        f.write(f'v {x} {y} 0\n')
    for u, v in ((0, 0), (repeat, 0), (repeat, repeat), (0, repeat)):
        f.write(f'vt {u} {v}\n')
    f.write('vn 0 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n')

with open(os.path.join(ground, 'model.config'), 'w') as f:
    f.write("""<?xml version="1.0"?>
<model>
  <name>flying_field_ground</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author>
    <name>PX4 Development Team</name>
  </author>
  <description>2 km grass ground with a tiled texture. Collision is an infinite plane.</description>
</model>
""")
with open(os.path.join(ground, 'model.sdf'), 'w') as f:
    f.write("""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="flying_field_ground">
    <static>true</static>
    <link name="link">
      <collision name="collision">
        <geometry>
          <plane>
            <normal>0 0 1</normal>
            <size>1 1</size>
          </plane>
        </geometry>
        <surface>
          <friction>
            <ode/>
          </friction>
          <bounce/>
          <contact/>
        </surface>
      </collision>
      <visual name="grass">
        <cast_shadows>false</cast_shadows>
        <geometry>
          <mesh>
            <uri>model://flying_field_ground/meshes/ground.obj</uri>
          </mesh>
        </geometry>
        <material>
          <diffuse>1 1 1 1</diffuse>
          <specular>0.05 0.05 0.05 1</specular>
          <pbr>
            <metal>
              <albedo_map>model://flying_field_ground/materials/textures/grass.png</albedo_map>
              <roughness>0.95</roughness>
              <metalness>0</metalness>
            </metal>
          </pbr>
        </material>
      </visual>
    </link>
  </model>
</sdf>
""")

# ---------------------------------------------------------------- world objects
def mat(r, g, b, rough=0.8):
    return (f'<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>'
            f'<specular>0.05 0.05 0.05 1</specular><pbr><metal><roughness>{rough}</roughness>'
            f'<metalness>0</metalness></metal></pbr></material>')

def visual(name, pose, geometry, material, shadows=True):
    return (f'<visual name="{name}"><pose>{pose}</pose><cast_shadows>{"true" if shadows else "false"}</cast_shadows>'
            f'<geometry>{geometry}</geometry>{material}</visual>')

def collision(name, pose, geometry):
    return f'<collision name="{name}_collision"><pose>{pose}</pose><geometry>{geometry}</geometry></collision>'

def box(x, y, z): return f'<box><size>{x:.3f} {y:.3f} {z:.3f}</size></box>'
def cyl(r, l): return f'<cylinder><radius>{r:.3f}</radius><length>{l:.3f}</length></cylinder>'
def cone(r, l): return f'<cone><radius>{r:.3f}</radius><length>{l:.3f}</length></cone>'
def sphere(r): return f'<sphere><radius>{r:.3f}</radius></sphere>'

def model(name, pose, parts):
    return (f'    <model name="{name}">\n      <static>true</static>\n      <pose>{pose}</pose>\n'
            f'      <link name="link">\n        ' + '\n        '.join(parts) + '\n      </link>\n    </model>\n')

models = []

# runway along x (east): visual only, just above the grass, the aircraft rolls on the ground plane
RUNWAY_X, RUNWAY_LEN, RUNWAY_W = 40.0, 220.0, 16.0
parts = [visual('asphalt', '0 0 0.004 0 0 0', box(RUNWAY_LEN, RUNWAY_W, 0.002), mat(0.17, 0.17, 0.18, 0.9), False)]
for i, x in enumerate(np.arange(-RUNWAY_LEN / 2 + 14, RUNWAY_LEN / 2 - 10, 12.0)):
    parts.append(visual(f'centerline_{i}', f'{x:.1f} 0 0.006 0 0 0', box(6.0, 0.4, 0.002), mat(0.92, 0.92, 0.9), False))
for end in (-1, 1):
    for j, y in enumerate(np.linspace(-5.6, 5.6, 8)):
        parts.append(visual(f'threshold_{end + 1}_{j}', f'{end * (RUNWAY_LEN / 2 - 4):.1f} {y:.2f} 0.006 0 0 0',
                            box(6.0, 0.8, 0.002), mat(0.92, 0.92, 0.9), False))
models.append(model('runway', f'{RUNWAY_X} 0 0 0 0 0', parts))

# buildings north of the runway, out of the mission area
def hangar(name, x, y, yaw, w, d, hgt, color):
    roof_r = d / 2
    return model(name, f'{x} {y} 0 0 0 {yaw}', [
        visual('walls', f'0 0 {hgt / 2} 0 0 0', box(w, d, hgt), mat(*color)),
        visual('roof', f'0 0 {hgt} 0 1.5708 0', cyl(roof_r, w), mat(0.55, 0.56, 0.58, 0.5)),
        visual('door', f'0 {-d / 2 - 0.01} {hgt * 0.4} 0 0 0', box(w * 0.7, 0.02, hgt * 0.8), mat(0.25, 0.27, 0.3)),
        collision('walls', f'0 0 {hgt / 2} 0 0 0', box(w, d, hgt)),
        collision('roof', f'0 0 {hgt} 0 1.5708 0', cyl(roof_r, w))])

models.append(hangar('hangar_1', -45, 55, 0, 24, 16, 6, (0.62, 0.64, 0.66)))
models.append(hangar('hangar_2', -15, 58, 0, 18, 12, 5, (0.55, 0.22, 0.18)))
models.append(model('tower', '15 50 0 0 0 0.3', [
    visual('base', '0 0 5 0 0 0', box(4, 4, 10), mat(0.85, 0.84, 0.8)),
    visual('cab', '0 0 11.25 0 0 0', box(5, 5, 2.5), mat(0.35, 0.55, 0.7, 0.2)),
    visual('roof', '0 0 12.6 0 0 0', box(5.6, 5.6, 0.25), mat(0.3, 0.3, 0.32)),
    collision('body', '0 0 6.3 0 0 0', box(5, 5, 12.6))]))
for i, (x, y, yaw, w, d, color) in enumerate([(-90, 70, 0.2, 10, 8, (0.8, 0.76, 0.62)),
                                             (-105, 52, -0.1, 8, 8, (0.74, 0.7, 0.66)),
                                             (60, 62, 0.05, 12, 7, (0.7, 0.32, 0.25))]):
    models.append(model(f'house_{i}', f'{x} {y} 0 0 0 {yaw}', [
        visual('walls', '0 0 1.75 0 0 0', box(w, d, 3.5), mat(*color)),
        visual('roof', f'0 0 3.5 0.7854 0 0', box(w + 0.6, d * 0.72, d * 0.72), mat(0.4, 0.2, 0.16)),
        collision('walls', '0 0 2.5 0 0 0', box(w, d, 5.0))]))

# windsock next to the runway
models.append(model('windsock', '20 14 0 0 0 0', [
    visual('pole', '0 0 3 0 0 0', cyl(0.05, 6), mat(0.8, 0.8, 0.8)),
    visual('sock', '0.9 0 5.8 0 -1.5708 0', cone(0.35, 1.8), mat(0.95, 0.4, 0.08, 0.6)),
    collision('pole', '0 0 3 0 0 0', cyl(0.05, 6))]))

# race pylons on a 240 x 160 m course around the field
for i, (x, y) in enumerate([(160, 80), (160, -80), (-80, -80), (-80, -150)]):
    models.append(model(f'pylon_{i}', f'{x} {y} 0 0 0 0', [
        visual('lower', '0 0 3 0 0 0', cyl(0.6, 6), mat(0.95, 0.35, 0.05, 0.5)),
        visual('band', '0 0 6.5 0 0 0', cyl(0.6, 1), mat(0.95, 0.95, 0.95, 0.5)),
        visual('upper', '0 0 8 0 0 0', cyl(0.6, 2), mat(0.95, 0.35, 0.05, 0.5)),
        collision('body', '0 0 4.5 0 0 0', cyl(0.6, 9))]))

# trees: a ring from 140 m out, a forest to the north-west, none on the runway extension
def clear(x, y):
    on_runway_line = abs(y) < 40 and -150 < x < 260
    near_buildings = -120 < x < 80 and 35 < y < 90
    return not on_runway_line and not near_buildings

trees = []
while len(trees) < 120:
    r, a = rng.uniform(140, 480), rng.uniform(0, 2 * math.pi)
    x, y = r * math.cos(a), r * math.sin(a)
    if clear(x, y):
        trees.append((x, y))
while len(trees) < 190:
    x, y = rng.normal(-260, 45), rng.normal(230, 45)
    if clear(x, y):
        trees.append((x, y))

for i, (x, y) in enumerate(trees):
    s = rng.uniform(0.75, 1.35)
    tint = rng.uniform(-0.04, 0.04)
    if rng.random() < 0.55:  # conifer
        h, r = 8.0 * s, 2.2 * s
        parts = [visual('trunk', f'0 0 {s:.2f} 0 0 0', cyl(0.22 * s, 2 * s), mat(0.33, 0.22, 0.13)),
                 visual('crown', f'0 0 {1.5 * s + h / 2:.2f} 0 0 0', cone(r, h), mat(0.09 + tint, 0.26 + tint, 0.11)),
                 collision('body', f'0 0 {(1.5 * s + h) / 2:.2f} 0 0 0', cyl(r * 0.6, 1.5 * s + h))]
    else:  # broadleaf
        r = 2.6 * s
        parts = [visual('trunk', f'0 0 {1.6 * s:.2f} 0 0 0', cyl(0.28 * s, 3.2 * s), mat(0.36, 0.25, 0.15)),
                 visual('crown', f'0 0 {3.2 * s + r * 0.8:.2f} 0 0 0', sphere(r), mat(0.2 + tint, 0.38 + tint, 0.13)),
                 collision('body', f'0 0 {(3.2 * s + 1.8 * r) / 2:.2f} 0 0 0', cyl(r * 0.8, 3.2 * s + 1.8 * r))]
    models.append(model(f'tree_{i}', f'{x:.1f} {y:.1f} 0 0 0 {rng.uniform(0, 6.28):.2f}', parts))

world = f"""<?xml version="1.0" encoding="UTF-8"?>
<!--
  Flying field: grass airfield with a runway along east (x), hangars, a tower and houses to the north,
  a windsock, four race pylons, and trees from 140 m out. The runway is visual only, vehicles roll on the
  ground plane. Generated; the area within about 120 m of the origin is kept clear for missions.
-->
<sdf version="1.11">
  <world name="flying_field">
    <physics type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <scene>
      <grid>false</grid>
      <ambient>0.5 0.5 0.55 1</ambient>
      <background>0.62 0.75 0.9 1</background>
      <shadows>true</shadows>
      <sky></sky>
    </scene>
    <include>
      <uri>model://flying_field_ground</uri>
    </include>
{''.join(models)}    <light name="sun" type="directional">
      <pose>0 0 500 0 0 0</pose>
      <cast_shadows>true</cast_shadows>
      <intensity>1.2</intensity>
      <direction>-0.45 0.35 -0.82</direction>
      <diffuse>0.98 0.95 0.88 1</diffuse>
      <specular>0.3 0.3 0.3 1</specular>
    </light>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971057728974</latitude_deg>
      <longitude_deg>8.546163739800146</longitude_deg>
      <elevation>488</elevation>
    </spherical_coordinates>
  </world>
</sdf>
"""
with open(os.path.join(GZ, 'worlds', 'flying_field.sdf'), 'w') as f:
    f.write(world)
print(f'{len(trees)} trees, {len(models)} models, texture {rgb.shape}')
