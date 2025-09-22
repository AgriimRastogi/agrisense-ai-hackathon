import os

repo_path = r"C:\Users\basub\OneDrive\Desktop\agrisense-ai-hackathon"  # path to your cloned repo

for root, dirs, files in os.walk(repo_path):
    print("Folder:", root)
    for file in files:
        print("  File:", file)
