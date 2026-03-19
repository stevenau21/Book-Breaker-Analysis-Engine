from PIL import Image
import os

def convert_png_to_ico(png_path, ico_path):
    if not os.path.exists(png_path):
        print(f"Error: {png_path} not found.")
        return
    
    img = Image.open(png_path)
    # Windows icons usually support multiple sizes, but 256x256 is good for high-res
    icon_sizes = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    img.save(ico_path, sizes=icon_sizes)
    print(f"Successfully converted {png_path} to {ico_path}")

if __name__ == "__main__":
    base_dir = r"c:\Users\steve\Documents\Python School\2_Operational_Support\Book_Breaker_and_Analysis_Engine\Libgen"
    convert_png_to_ico(os.path.join(base_dir, "icon.png"), os.path.join(base_dir, "icon.ico"))
