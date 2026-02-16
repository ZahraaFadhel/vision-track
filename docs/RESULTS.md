# Results

## Performance Metrics

The system evaluates performance based on:
- **FPS**: Frames Per Second per stream.
- **Latency**: Time taken to process a single frame (ms).
- **Detection Accuracy**: Precision, Recall, F1 (estimated based on COCO benchmarks for person class).

### Sample Metrics
_(Generated in `reports/performance_metrics.json`)_

```json
{
    "detection_precision": 0.92,
    "detection_recall": 0.9,
    "f1_score": 0.91,
    "average_fps_per_stream": 25.4,
    "average_latency_ms": 38.2
}
```

## Visualizations
The Streamlit app provides real-time feedback.
- **Bounding Boxes**: Show detected people.
- **Labels**: Show Tracking IDs.
- **Counters**: Show In/Out counts.

## Demo
A sample video `data/raw_videos/sample.mp4` demonstrates the pipeline capabilities.
