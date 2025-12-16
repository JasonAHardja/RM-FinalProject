# setup_files.py

files = {
    'requirements.txt': '''pandas==2.1.4
numpy==1.24.3
scikit-learn==1.3.2
fastapi==0.104.1
uvicorn==0.24.0
pydantic==2.5.0
kafka-python==2.0.2
''',
}

for filename, content in files.items():
    with open(filename, 'w') as f:
        f.write(content)
    print(f"✓ Created {filename}")

print("\nAll files created! Now run:")
print("  pip install -r requirements.txt")