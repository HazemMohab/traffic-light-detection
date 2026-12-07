# Traffic Light Detection — YOLO11n + Streamlit

An image-based traffic-light object detection web app using a **COCO-pretrained YOLO11n model** and **Streamlit**.

## Features

- Upload a JPG, PNG, or WEBP image.
- Take a still photo through your device camera.
- Detect traffic-light objects and draw bounding boxes.
- See confidence scores and number of detected traffic lights.
- Adjust minimum confidence from the sidebar.
- Download an annotated PNG result.

> **Scope:** This project detects traffic-light objects. It does **not** classify the signal color (red/yellow/green). It uses pretrained weights and does **not** train a new model.

## Model and technical details

| Component | Choice |
| --- | --- |
| Framework | Streamlit (Python) |
| Model | Ultralytics YOLO11n, `yolo11n.pt` |
| Task | Object detection |
| Training dataset | COCO (80 classes; class ID 9 = traffic light) |
| Input | Images (file upload or camera photo) |
| Output | Bounding boxes, confidence scores, count, annotated image |
| Inference | CPU; no GPU needed |

The pretrained weights automatically download when the app loads the model for the first time.

## 1. Run locally (Windows / VS Code)

1. Install **Python 3.11 or 3.12**.
2. Open this folder in **VS Code**, then open **Terminal > New Terminal**.
3. Create an isolated environment (PowerShell):

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   If your Python version is 3.11 rather than 3.12, replace `-3.12` with `-3.11`.

4. Start the web app:

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

5. Open the address shown in the terminal, usually `http://localhost:8501`.
6. Upload a clear photo containing a traffic light, click and adjust the confidence slider if needed.

**Quick verification:** Confirm (a) uploaded image displays, (b) green bounding box or a bounding box appears on a visible light, (c) count is correct for detected lights, (d) output PNG can be downloaded. If detection count is 0 on a particular photo, test another clear photo and try a lower confidence threshold.

## 2. Deploy to Streamlit Community Cloud

1. Sign in to [GitHub](https://github.com) and create a public repository such as `traffic-light-detection`.
2. Upload `app.py`, `requirements.txt`, `README.md` and the optional `.streamlit/config.toml` file/folder to the repository **root**. Do **not** upload `.venv`.
3. Open [Streamlit Community Cloud](https://share.streamlit.io/), sign in, and connect GitHub.
4. Click **Create app** / **Deploy an app** and choose the repository and branch `main`.
5. Enter `app.py` as the main file path. In **Advanced settings**, choose **Python 3.12**.
6. Deploy, open the new `*.streamlit.app` URL, and test image detection.

The free Community Cloud plan is suitable for lightweight demonstrations but may have resource limits or suspend inactive apps.

## Explanation for your demonstration

**Workflow:** image → YOLO11n inference → class-9 filtering → bounding boxes/confidences → Streamlit visualization.

- **Pretrained:** the YOLO11n weights were trained on COCO previously; this project uses them for inference only.
- **Class 9:** traffic light in the COCO detection label list.
- **Confidence:** model-estimated score for each detected bounding box. It is not a measured overall accuracy.
- **Threshold:** hide predictions with low confidence, trading recall against false positives.
- **Limitations:** may miss very small, distant, obscured, or low-light traffic lights; does not identify signal state or work as a safety-critical driving system.

## Relevant official documentation

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics COCO dataset and classes](https://docs.ultralytics.com/datasets/detect/coco/)
- [Ultralytics headless installation](https://docs.ultralytics.com/quickstart/)
- [Streamlit Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
