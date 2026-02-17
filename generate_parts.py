from build123d import *
from build123d import export_stl  # explicit import for STL export
import random
import os

# Create folder for STL files
os.makedirs("synthetic_parts", exist_ok=True)

# Generate 100 varied parts
for i in range(100):
    print(f"Generating part {i+1:3d}/100...", end=" ")

    # Random plate dimensions
    length = random.uniform(60, 160)
    width = random.uniform(50, 120)
    thickness = random.uniform(8, 25)

    with BuildPart() as part:
        # Base plate
        Box(length, width, thickness, align=(Align.CENTER, Align.CENTER, Align.CENTER))

        # Random number of holes (1 to 5)
        num_holes = random.randint(1, 5)
        for _ in range(num_holes):
            cx = random.uniform(-length * 0.45, length * 0.45)
            cy = random.uniform(-width * 0.45, width * 0.45)
            radius = random.uniform(4, 15)

            # 30% chance of blind hole (not through)
            if random.random() < 0.3:
                # Blind hole
                Cylinder(radius=radius, height=thickness * random.uniform(0.5, 0.9), mode=Mode.SUBTRACT)
            else:
                # Through hole
                Cylinder(radius=radius, height=thickness + 10, mode=Mode.SUBTRACT)

            # 20% chance to add a boss/extrusion (makes shape non-flat)
            if random.random() < 0.2:
                with Locations((cx + random.uniform(-10, 10), cy + random.uniform(-10, 10), thickness/2)):
                    Box(random.uniform(15, 40), random.uniform(15, 40), random.uniform(10, 30), mode=Mode.ADD)

    # Export STL
    stl_path = f"synthetic_parts/part_{i:03d}.stl"
    export_stl(part.part, stl_path)
    print(f"Saved → {stl_path}")

print("\nAll 100 parts generated successfully! Check the 'synthetic_parts' folder.")