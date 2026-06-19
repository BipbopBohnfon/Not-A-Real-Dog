import os
import argparse

def get_clean_name(filename):
    shell_metachars = [
        ' ', '\t', '\n',
        '|', '&', ';',
        '(', ')', '<', '>',
        '`', '"', "'", '\\',
        '$', '!', '#',
        '*', '?', '[', ']',
        '{', '}',
        '~', '^',
        ':',
    ]

    chars_to_remove = shell_metachars + ['-']
    new_name = filename
    for char in chars_to_remove:
        new_name = new_name.replace(char, "")
    return new_name

def process_directory(directory):
    for filename in files:
        if filename == os.path.basename(__file__):
            continue

        clean_name = get_clean_name(filename)

        old_path = os.path.join(directory, filename)
        new_path = os.path.join(directory, clean_name)
        os.rename(old_path, new_path)

if __name__ == "__main__":
    parser.add_argument("directory", help="Directory containing files to rename")
    args = parser.parse_args()
    process_directory(args.directory)
