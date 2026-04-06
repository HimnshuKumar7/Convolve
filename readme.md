# IDP Invoice Extraction System

## 🏗️ Architecture & Pipeline
This solution utilizes a **Hybrid AI Pipeline** to extract structured data from  Invoices.

**The Pipeline:**
1.  **Input:** PDF Invoice or image .
2.  **Preprocessing:** PyMuPDF converts PDF pages to high-res images.
3.  **Vision Layer (utils/vision.py):**
    * **Model:** Custom YOLOv8.
    * **Task:** Detects visual entities like **Stamps** and **Signatures**.
4.  **Intelligence Layer (utils/vlm_engine.py):**
    * **Model:** **Qwen2.5-VL-3B-Instruct** (4-bit Quantized).
    * **Task:** Performs OCR and Entity Extraction (Dealer Name, Model, HP, Cost) in a single pass.
5.  **Output:** JSON structure merged from both layers.

## 💰 Cost Analysis
* **Processing Time:** ~2-4 seconds per page (on RTX 3050).
* **Compute Cost:** Estimated at **$0.50/hour** (Standard GPU instance).
* **Cost Per Page:** ~$0.0005 (at 1000 pages/hour).

## 🚀 How to Run (executable.py)
1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Run Extraction:**
    ```bash
    python executable.py
    ```
3.  **Check Results:**
    Output is saved to `sample_output/result.json`.

## 📂 Directory Structure
* `executable.py`: Main entry point.
* `utils/`: Contains `vision.py` (YOLO) and `vlm_engine.py` (Qwen).
* `models/`: Contains trained model weights.
* `sample_output/`: Contains sample `result.json`.