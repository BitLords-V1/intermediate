import onnxruntime as ort
import requests

execution_provider_option = {
    "backend_path": "QnnHtp.dll",
    "enable_htp_fp16_precision": "1",
    "htp_performance_mode": "high_performance"
}

# Create ONNX Runtime session.
onnx_model_path = "./mobilenet_v2.onnx"

session = ort.InferenceSession(
    onnx_model_path,
    providers=[
        ("QNNExecutionProvider", execution_provider_option),
        "CPUExecutionProvider"
    ]
)

import fastapi

@post("/predict")
def predict(request: str):
    query = request
    response = requests.post("http://localhost:8000/predict", data=query)
    return response.json()