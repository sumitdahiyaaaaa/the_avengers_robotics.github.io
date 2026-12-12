# Thermal Search and Rescue Drone

A computer vision project designed to detect potential human targets in thermal imagery for drone-assisted search and rescue operations.

Developed as part of the Fall 2026 Robotics course at Georgia State University.

## Project Overview

This project explores thermal image processing and automated pedestrian detection to support search and rescue operations in environments with limited visibility.

The system processes thermal imagery, identifies potential human targets, generates bounding boxes, and evaluates detection accuracy against ground-truth annotations.

## Key Features

- Thermal image processing using OpenCV.
- Automated warm-region detection.
- Threshold-based image segmentation.
- Contour detection and bounding box generation.
- Ground-truth evaluation using Intersection over Union (IoU).
- Batch processing of thermal images.
- Precision, recall, and F1-score analysis.
- Automated CSV evaluation reports.
- Visual detection demonstrations.

## Technologies Used

- Python
- OpenCV
- NumPy
- Computer Vision
- Image Processing
- Git and GitHub

## System Architecture

Thermal Image → Image Preprocessing → Thresholding → Contour Detection → Bounding Box Generation → Ground-Truth Evaluation → Performance Analysis

## Experimental Results

The improved detection approach was evaluated on held-out thermal imagery.

| Evaluation Metric | Result |
|---|---:|
| True Positives | 47 |
| False Positives | 25 |
| False Negatives | 15 |
| Precision | 65.28% |
| Recall | 75.81% |
| F1-Score | 70.15% |

These results demonstrate the potential of classical computer vision techniques for thermal pedestrian detection while highlighting opportunities to reduce false positives.

## Repository Structure

| File | Description |
|---|---|
| `detect_warm_regions.py` | Thermal region detection |
| `improve_detection.py` | Improved detection pipeline |
| `batch_evaluation.py` | Batch image evaluation |
| `rescue_demo.py` | Search and rescue demonstration |
| `groundTruth.txt` | Ground-truth annotations |
| `requirements.txt` | Project dependencies |

## Installation

Clone the repository:

```bash
git clone https://github.com/sumitdahiyaaaaa/the_avengers_robotics.github.io.git
cd the_avengers_robotics.github.io
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Individual Contributions — Sumit Dahiya

- Thermal image processing and pedestrian detection.
- Ground-truth
