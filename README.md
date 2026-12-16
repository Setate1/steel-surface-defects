# Surface Defects

A standalone Pattern Recognition project page. The live demo runs the trained classifier on a steel image and shows the predicted defect, the distance to each of the six classes, and the two segmentation views the features are measured on.

## Open it offline

1. Extract the entire ZIP. Do not open the page from inside the archive viewer.
2. Double-click `index.html` in the extracted folder. Use a current Chrome or Edge browser.
3. Click **Try the live demo** and pick a JPG, PNG, WebP, or BMP photo. You can also drag it onto the upload area. Use a cropped close-up with a single visible defect.

No server, Python installation, internet connection, or API key is needed. Your image is read only by the page on your device. For hosted use, upload the whole folder to a static host, preserving the folder structure. The ZIP is already the built site.

## Edit it in Antigravity

Open the extracted `steel-surface-defects` folder as your project. Edit `index.html` for copy and structure, `styles.css` for appearance, `script.js` for page animations and the results lightbox, `classifier.js` for the demo's interface, and `pipeline.js` for the feature extraction. `images/` holds the charts and the favicon. Keep `runtime/` next to `index.html`.

## Model notes

- The model is `output/best_model_bundle.joblib` from `main_defect_recognition.py`: KNN with K = 1 and distance weighting, on 10 PCA components fitted over 32 features, trained on 1,080 images (180 per class) from the NEU-DET training split.
- `pipeline.js` repeats the Python pre-processing in the browser: greyscale, resize to 128 × 128 (OpenCV's bilinear filter), a 3 × 3 Gaussian blur, CLAHE with clip limit 2 and 8 × 8 tiles, Otsu thresholding, Canny at 50 / 150, then the same 32 features in the same order. It is a reimplementation, not a call into OpenCV, so values can differ from Python by a rounding step.
- `runtime/model.js` holds the standardiser, the PCA components and the 1,080 training vectors in PCA space, exported from the joblib bundle. It is generated, not hand-edited.
- K = 1 has no probability to report, so the demo shows the distance to the nearest training image of each class instead of a confidence. The nearest class is the prediction.
- The demo is a closed-set classifier. It always gives one of the six known defect types. It cannot tell you whether steel is defect-free or find multiple flaws.
- The page's 95.28% result and the other metrics are from the Python evaluation on the 360-image test split, not a separate browser benchmark.
