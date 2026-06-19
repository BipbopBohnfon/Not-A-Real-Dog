import os
import sys
import random
import pathlib

def rename_files_in_folder(target_folder):
    files = [f for f in os.listdir(target_folder)
             if os.path.isfile(os.path.join(target_folder, f)) and not f.startswith('.')]

    for filename in files:
        old_file_path = os.path.join(target_folder, filename)
        file_extension = pathlib.Path(filename).suffix

        while True:
            rand_num = random.randint(1, 999999999)
            new_filename = f"{rand_num:09}{file_extension}"
            new_file_path = os.path.join(target_folder, new_filename)

        try:
            os.rename(old_file_path, new_file_path)

if __name__ == "__main__":
    else:
        rename_files_in_folder(sys.argv[1])
