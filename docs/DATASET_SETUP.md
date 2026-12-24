# Dataset setup

The image dataset is not bundled because it contains thousands of image files. Download/extract the RealWaste dataset locally and place the nine class folders under `data/raw/RealWaste/`: `Cardboard`, `Food Organics`, `Glass`, `Metal`, `Miscellaneous Trash`, `Paper`, `Plastic`, `Textile Trash`, and `Vegetation`.

The supplied `dataset_splits.csv` was generated in Colab and contains old absolute `/content/drive/...` paths. The dataset loader rebases missing paths onto `data/raw/RealWaste` using the image filename. Keep the class folder names and filenames unchanged.

Expected example: `data/raw/RealWaste/Cardboard/Cardboard_45.jpg`.
