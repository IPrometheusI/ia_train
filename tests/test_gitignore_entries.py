from pathlib import Path


def test_gitignore_has_generated_artifacts():
    content = Path('.gitignore').read_text(encoding='utf-8')
    for entry in [
        'features.npy',
        'labels.npy',
        'model.joblib',
        'report.txt',
        'confusion_matrix.csv',
        'metadata.json',
    ]:
        assert entry in content

