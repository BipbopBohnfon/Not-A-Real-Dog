import os
import argparse
from PIL import Image

VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

def resize_and_crop(image_path, output_path, target_size):
    try:
        with Image.open(image_path) as img:
            img = img.convert('RGB')

            width, height = img.size
            aspect = width / height

            if width < height:
                new_width = target_size
                new_height = int(target_size / aspect)
            else:
                new_height = target_size
                new_width = int(target_size * aspect)

            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

            left = (new_width - target_size) / 2
            top = (new_height - target_size) / 2
            right = (new_width + target_size) / 2
            bottom = (new_height + target_size) / 2

            img = img.crop((left, top, right, bottom))

            img.save(output_path, quality=95)
            return True

    except Exception as e:
        print(f"Error processing {os.path.basename(image_path)}: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Batch resize and crop images for AI training.")
    parser.add_argument("input_dir", help="Path to the folder containing raw images")
    parser.add_argument("-o", "--output", required=True, help="Path to the output folder")
    parser.add_argument("--size", type=int, default=256, help="Target resolution (default: 256)")

    args = parser.parse_args()

    if not os.path.exists(args.output):
        os.makedirs(args.output)

    files = [f for f in os.listdir(args.input_dir) if f.lower().endswith(VALID_EXTENSIONS)]

    for filename in files:
        input_path = os.path.join(args.input_dir, filename)
        output_path = os.path.join(args.output, filename)
        resize_and_crop(input_path, output_path, args.size)


if __name__ == "__main__":
    main()
