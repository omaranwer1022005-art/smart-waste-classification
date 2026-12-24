import pandas as pd
import pytest
from src.data.split_dataset import validate_splits

def test_validate_splits_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError): validate_splits(tmp_path/"missing.csv")
