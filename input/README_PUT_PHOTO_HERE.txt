Put your untouched phone photo in input/raw/ (any name, .jpg/.jpeg/.png/.heic).
input/raw/ is git-ignored, so the camera file and its EXIF/GPS data are never pushed.
prepare_image.py writes a metadata-free copy here as image_original.jpg.
Then run:  python src/run_all.py
