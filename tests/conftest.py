import os, sys, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
DATA = os.environ.get("OPENLAB_DATA", "data/raw/20250506_openLAB_tests/Data")

@pytest.fixture(scope="session")
def data_dir():
    if not os.path.isdir(DATA): pytest.skip(f"real data not found at {DATA} (run scripts/download_data.py or set OPENLAB_DATA)")
    return DATA

@pytest.fixture(scope="session")
def pipeline(data_dir):
    from openlab_ml import core
    df = core.prepare(data_dir); D, files = core.split_files(df)
    wt = core.loading_windows(D, files); k_ref, comp = core.references(D, files, wt)
    return dict(df=df, D=D, files=files, wt=wt, k_ref=k_ref, comp=comp)
