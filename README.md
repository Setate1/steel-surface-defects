# Surface Defects

A standalone Pattern Recognition project page. The live demo runs the trained ResNet18 model on a steel image and shows the predicted defect, scores for all six classes, and a Grad-CAM heatmap.

## Open it offline

1. Extract the entire ZIP. Do not open the page from inside the archive viewer.
2. Double-click `index.html` in the extracted folder. Use a current Chrome or Edge browser.
3. Click **Try the live demo** and pick a JPG, PNG, WebP, or BMP photo. You can also drag it onto the upload area. Use a cropped close-up with a single visible defect. The model starts on the first image, so that run can take a moment.

No server, Python installation, internet connection, or API key is needed. Your image is read only by the page on your device. For hosted use, upload the whole folder to a static host, preserving the folder structure. The ZIP is already the built site.

## Edit it in Antigravity

Open the extracted `steel-surface-defects` folder as your project. Edit `index.html` for copy and structure, `styles.css` for appearance, `script.js` for page animations and the results lightbox, and `classifier.js` for the live demo. `images/` contains the original matrix and favicon. Keep `runtime/` next to `index.html`.

## Model notes

- Model inputs are grayscale, resized to 224 × 224 with bilinear filtering, repeated over three channels and normalized with the project's ImageNet mean and standard deviation. Browser image decoding can differ from Python's on some files. For transparent images, the browser composites onto white.
- `runtime/model.js` contains the trained model exported to ONNX with INT8 weight storage and float computation. `runtime/wasm.js` and `runtime/loader.js` contain the ONNX Runtime Web binary and loader. These generated JavaScript wrappers carry gzip-compressed binary data so the page can open via `file://` without making cross-origin fetches. `runtime/` also contains the license and notices for ONNX Runtime Web 1.22.0.
- The heatmap uses the layer4 feature maps and the predicted class's linear weights. This is the Grad-CAM formula for a network with global average pooling followed by a linear classifier; it does not require a second network pass. The overlay is coarse and is not a bounding box or a measurement of the defect area.
- The demo is a closed-set classifier. It always gives scores for the six known defect types. Its confidence is a model score, not a guarantee, and it cannot tell you whether steel is defect-free or detect multiple flaws.
- The page's 99.63% result and other published test metrics are from the original PyTorch evaluation, not a separate browser accuracy benchmark.
